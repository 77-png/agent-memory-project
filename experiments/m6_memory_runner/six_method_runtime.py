"""Authorized six-method controller. Importing performs no I/O or credential access."""
from dataclasses import asdict
import json,os,uuid
from pathlib import Path

from baselines.reasoningbank.adapter import RBConfig,ReasoningBankAdapter
from baselines.reasoningbank.local_embedding import TransformersBGEBackend
from baselines.reasoningbank.providers import MemoryProviderMeter,bind_production_clients
from baselines.reasoningbank.store import AppendOnlyBank
from csem.schema import canonical,require
from .clocking import call_with_monotonic_latency,monotonic_seconds
from .metering import BudgetLedger,Usage
from .production_glue import ProductionMemoryHook, TRAJECTORY_MEMORY
from .production_runtime import _write, claim_output_directory
from .reasoningbank_glue import ReasoningBankProductionHook
from .runtime_config import ALL_METHODS
from baselines.reasoningbank.providers import InvalidMemoryModelOutput
from .token_counting import bind_token_counters


RB_METHOD="ReasoningBank-Adapted"


def run_authorized_six_method_pilot(manifest,bundle,output,authorization_id,runtime_configs,methods=None,
                                     *, chat_policy=None, strong_baseline_pilot=False):
    methods=tuple(methods or ALL_METHODS)
    allowed_four=("No Memory","Basic Strategy Memory","ReasoningBank-Adapted","CSEM Full")
    strong_pairs = (("No Memory", TRAJECTORY_MEMORY), ("No Memory", RB_METHOD))
    matrix_allowed = methods in strong_pairs if strong_baseline_pilot else methods in (ALL_METHODS, allowed_four)
    require(matrix_allowed
            and manifest.get("real_execution_authorized") is True
            and tuple(manifest["methods"])==methods,"Method execution not authorized")
    output=Path(output);require(not output.exists(),"Output already exists; no overwrite/retry")
    from experiments.memory_benchmark_v11.metering import Ledger,LLM
    claim_output_directory(output);shared=BudgetLedger(manifest["per_task_usd"],manifest["per_method_usd"],
                                                  manifest["experiment_total_usd"])
    _write(output/"run_authorization.json",{"authorization_id":authorization_id,
      "manifest_version":manifest["manifest_version"],"task_ids":manifest["task_ids"],
      "methods":manifest["methods"],"status":"SINGLE_ATTEMPT_STARTED"})
    raw_transport=bundle.provider_factory()
    counters=bind_token_counters(bundle.tokenizer_factory(manifest["model_id"]));all_rows=[]
    for method in methods:
        folder=output/method.replace(" ","_");folder.mkdir();owner="m6:"+method+":"+authorization_id
        cfg=runtime_configs[method];events=[];ledger=Ledger(cfg,sink=lambda row:events.append(dict(row)))
        holder={"task":None};csem_hook=None;rb_bank=None;rb_embedding_backend=None
        if method!=RB_METHOD:
            csem_hook=ProductionMemoryHook(owner,method,counters.count_text,shared,manifest["memory_injection_tokens"])
        else:
            rb_embedding_backend=TransformersBGEBackend(
                manifest["reasoningbank"]["embedding_snapshot_path"])
        def actor_transport(**kwargs):
            if chat_policy is not None:
                return chat_policy.actor(raw_transport, shared, counters, holder["task"], method, **kwargs)
            task_id=holder["task"];estimated=counters.count_messages(kwargs["messages"])
            reserved_input=max(estimated,len(json.dumps(kwargs["messages"],ensure_ascii=False).encode())+512)
            maximum=float((reserved_input*manifest["input_usd_per_million"]+
                           manifest["model_max_output_tokens"]*manifest["output_usd_per_million"])/1e6)
            shared.reserve(task_id,method,maximum)
            provider_started=monotonic_seconds()
            try:response,elapsed=call_with_monotonic_latency(raw_transport,**kwargs)
            except Exception:
                shared.record(Usage("actor",task_id,method,input_tokens=estimated,api_calls=1,usd=0.0,
                    latency_seconds=float(monotonic_seconds()-provider_started),provider="DeepSeek Official API",model=manifest["model_id"],
                    reserved_usd=maximum,status="provider_failure"))
                raise
            usage=response.get("usage") or {};p,o=usage.get("prompt_tokens"),usage.get("completion_tokens")
            details=usage.get("prompt_tokens_details") or {};cached=usage.get("prompt_cache_hit_tokens",details.get("cached_tokens",0))
            completion_details=usage.get("completion_tokens_details") or {};reasoning=completion_details.get("reasoning_tokens",0)
            require(all(type(x) is int and x>=0 for x in (p,o,cached,reasoning)) and cached<=p,"Provider usage missing")
            usd=float(((p-cached)*manifest["input_usd_per_million"]+cached*manifest["cached_input_usd_per_million"]+
                       o*manifest["output_usd_per_million"])/1e6)
            shared.record(Usage("actor",task_id,method,p,o,1,usd,elapsed,provider="DeepSeek Official API",
                                model=manifest["model_id"],reserved_usd=maximum,status="success",
                                cached_input_tokens=cached,reasoning_tokens=reasoning))
            return response
        def journal(name,item):
            path=folder/(name+".jsonl")
            with path.open("a",encoding="utf-8") as f:f.write(canonical(item)+"\n")
            try:os.chmod(path,0o600)
            except OSError:pass
        llm=LLM(cfg,ledger,actor_transport,counters.count_messages,journal);method_rows=[]
        if chat_policy is not None:
            chat_policy.event("initial_memory", method=method,
                              snapshot=csem_hook.adapter.snapshot() if csem_hook else "[]")
        for position,task_id in enumerate(manifest["task_ids"],1):
            if chat_policy is not None:
                chat_policy.event("task_started", method=method, task_id=task_id, position=position)
            holder["task"]=task_id;before_shared=len(shared.rows);started=monotonic_seconds()
            if method==RB_METHOD:
                memory_meter=MemoryProviderMeter(shared,task_id,method,manifest["memory_operation_max_calls"],
                                                 manifest["memory_usd"],clock=monotonic_seconds)
                judge,extractor,embedder=bind_production_clients(manifest=manifest,chat_transport=raw_transport,
                    count_messages=counters.count_messages,count_text=counters.count_text,meter=memory_meter,
                    local_embedding_backend=rb_embedding_backend)
                if chat_policy is not None:
                    chat_policy.bind_memory(raw_transport, judge, extractor)
                adapter=ReasoningBankAdapter(owner,judge,extractor,embedder,counters.count_text,
                    RBConfig(memory_tokens=manifest["memory_injection_tokens"],
                             storage_bytes=(262144 if chat_policy is None else
                                            manifest["reasoningbank"]["storage_budget_bytes"]),
                             embedding_model=manifest["reasoningbank"]["embedding_model"]),rb_bank)
                hook=ReasoningBankProductionHook(adapter);before=adapter.snapshot()
            else:
                hook=csem_hook;before=hook.adapter.snapshot()
            before_trusted=tuple(hook._trusted);before_events=len(ledger.events)
            ledger.task_id=task_id;ledger.phase="execution";llm.actor_messages=[]
            try:
                experiment="m6_"+uuid.uuid4().hex
                with bundle.world_factory(task_id,experiment) as world:
                    episode,_=bundle.standard_react(world,hook,llm,cfg)
                    if chat_policy is not None:
                        chat_policy.check_running()
                view,audit=bundle.learning_view(episode,llm.actor_messages,owner)
                try:
                    formation,_=hook.update_actor_view({"episode":asdict(view),"audit":audit},owner+":"+task_id,task_id)
                except InvalidMemoryModelOutput:
                    if not (strong_baseline_pilot and method == RB_METHOD):
                        raise
                    formation = {"stored": False, "status": "invalid_model_output",
                                 "role": memory_meter.events[-1].role}
                if method == TRAJECTORY_MEMORY:
                    retrieval = episode.memory_audit or {}
                    shared.record(Usage("retrieval", task_id, method,
                        latency_seconds=retrieval.get("search_seconds", 0.0)))
                    if retrieval.get("embedding_operations"):
                        shared.record(Usage("embedding", task_id, method,
                            latency_seconds=retrieval["embedding_seconds"], model=retrieval["embedding_model"]))
                if chat_policy is not None:
                    chat_policy.check_running()
                tracker,report=bundle.official_evaluator(task_id,experiment)
                shared.record(Usage("official_evaluation",task_id,method))
                snapshot=hook.adapter.snapshot();task_usage=shared.summary()[before_shared:]
                row={"method":method,"task_id":task_id,"position":position,"formation":formation,
                  "rounds":len(episode.trajectory),"termination":episode.termination,
                  "retrieval_adaptation":episode.memory_audit,"snapshot_changed":before!=snapshot,
                  "memory_storage_bytes":len(snapshot.encode()),"official_success_report_only":bool(tracker.success),
                  "official_checks":{"passed":tracker.pass_count,"failed":tracker.fail_count,"total":tracker.num_tests},
                  "usage":task_usage,"memory_provider_events":memory_meter.summary() if method==RB_METHOD else [],
                  "task_usd":sum(x["usd"] for x in task_usage),"wall_seconds":monotonic_seconds()-started}
                method_rows.append(row);_write(folder/f"task_{position:02d}.json",row)
                _write(folder/"snapshot.json",json.loads(snapshot));_write(output/"results.json",all_rows+method_rows)
                if method==RB_METHOD:rb_bank=adapter.bank
                if chat_policy is not None:
                    chat_policy.event("task_completed", method=method, task_id=task_id, position=position)
            except (Exception if chat_policy is None and not strong_baseline_pilot else BaseException) as exc:
                if method==RB_METHOD:rb_bank=AppendOnlyBank.restore(before,owner)
                elif method == TRAJECTORY_MEMORY:
                    hook.adapter.restore(before)
                else:
                    hook.adapter=hook.adapter.restore(before,owner,hook.adapter.config,counters.count_text,before_trusted)
                    hook._trusted=list(before_trusted)
                ledger.events=ledger.events[:before_events]
                stopped={"method":method,"task_id":task_id,"rolled_back":True,"reason_type":type(exc).__name__,
                         "reason":str(exc),"completed_tasks":len(all_rows)+len(method_rows),
                         "usage":shared.summary()[before_shared:],
                         "memory_provider_events":memory_meter.summary() if method==RB_METHOD else []}
                _write(folder/"stopped.json",stopped);_write(output/"stopped.json",stopped)
                if rb_embedding_backend is not None:
                    rb_embedding_backend.close()
                raise
        all_rows.extend(method_rows);_write(folder/"method_summary.json",{"method":method,"tasks":len(method_rows),
          "usd":sum(x["task_usd"] for x in method_rows),"storage_bytes":method_rows[-1]["memory_storage_bytes"]})
        if rb_embedding_backend is not None:
            rb_embedding_backend.close()
    _write(output/"run_summary.json",{"status":"COMPLETED","tasks":len(all_rows),
      "usd":sum(x.usd for x in shared.rows),"authorization_id":authorization_id})
    return all_rows
