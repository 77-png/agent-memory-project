"""Authorized two-arm T2 controller with immutable per-arm parser bindings."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import uuid

from csem.schema import canonical, require
from .clocking import call_with_monotonic_latency, monotonic_seconds
from .metering import BudgetLedger, Usage
from .parser_pair import PAIR_METHODS, fixture_trajectory
from .production_glue import ProductionMemoryHook
from .production_runtime import _write
from .token_counting import bind_token_counters


def run_authorized_parser_pair(manifest,bundle,output,authorization_id,runtime_configs,bindings,repo_root):
    require(manifest.get("real_execution_authorized") is True and manifest.get("production_binding_ready") is True,
            "Parser-pair real execution not authorized")
    output=Path(output);require(not output.exists(),"Output already exists")
    from experiments.memory_benchmark_v11.metering import Ledger,LLM
    output.mkdir(parents=True)
    shared=BudgetLedger(manifest["per_task_usd"],manifest["per_method_usd"],manifest["experiment_total_usd"])
    _write(output/"run_authorization.json",{"authorization_id":authorization_id,
      "manifest_version":manifest["manifest_version"],"task_ids":manifest["task_ids"],
      "methods":manifest["methods"],"status":"SINGLE_ATTEMPT_STARTED"})
    raw_transport=bundle.provider_factory()
    counters=bind_token_counters(bundle.tokenizer_factory(manifest["model_id"]));rows=[]
    controlled=fixture_trajectory(repo_root,manifest)
    for method in PAIR_METHODS:
        folder=output/method.replace(" ","_").replace("+","plus");folder.mkdir()
        owner="m6-parser-pair:"+method+":"+authorization_id
        cfg=runtime_configs[method];events=[];ledger=Ledger(cfg,sink=lambda row:events.append(dict(row)))
        holder={"task":None}
        def transport(**kwargs):
            task_id=holder["task"];estimated=counters.count_messages(kwargs["messages"])
            reserved_input=max(estimated,len(json.dumps(kwargs["messages"],ensure_ascii=False).encode())+512)
            maximum=float((reserved_input*manifest["input_usd_per_million"]+
                manifest["model_max_output_tokens"]*manifest["output_usd_per_million"])/1e6)
            shared.reserve(task_id,method,maximum)
            response,elapsed=call_with_monotonic_latency(raw_transport,**kwargs)
            usage=response.get("usage") or {};p,o=usage.get("prompt_tokens"),usage.get("completion_tokens")
            details=usage.get("prompt_tokens_details") or {}
            cached=usage.get("prompt_cache_hit_tokens",details.get("cached_tokens",0))
            require(all(type(x) is int and x>=0 for x in (p,o,cached)) and cached<=p,"Provider usage missing")
            usd=float(((p-cached)*manifest["input_usd_per_million"]+
                cached*manifest["cached_input_usd_per_million"]+o*manifest["output_usd_per_million"])/1e6)
            shared.record(Usage("actor",task_id,method,p,o,1,usd,elapsed,provider="DeepSeek Official API",
                                model=manifest["model_id"],reserved_usd=maximum,status="success"))
            return response
        def journal(name,item):
            path=folder/(name+".jsonl")
            with path.open("a",encoding="utf-8") as stream:stream.write(canonical(item)+"\n")
            try:os.chmod(path,0o600)
            except OSError:pass
        llm=LLM(cfg,ledger,transport,counters.count_messages,journal)
        hook=ProductionMemoryHook(owner,"CSEM Full",counters.count_text,shared,
                                  manifest["memory_injection_tokens"],bindings[method])
        initial=hook.adapter.snapshot();preload=hook.adapter.update(controlled);hook._trusted.append(controlled)
        t1_snapshot=hook.adapter.snapshot();task_id=manifest["task_ids"][0]
        before_trusted=tuple(hook._trusted);before_shared=len(shared.rows);started=monotonic_seconds()
        holder["task"]=task_id;ledger.task_id=task_id;ledger.phase="execution";llm.actor_messages=[]
        experiment="m6_parser_pair_"+uuid.uuid4().hex
        try:
            with bundle.world_factory(task_id,experiment) as world:
                episode,_=bundle.standard_react(world,hook,llm,cfg)
            view,audit=bundle.learning_view(episode,llm.actor_messages,owner)
            formation,_=hook.update_actor_view({"episode":asdict(view),"audit":audit},owner+":"+task_id,task_id)
            tracker,report=bundle.official_evaluator(task_id,experiment)
            shared.record(Usage("official_evaluation",task_id,method))
            task_usage=shared.summary()[before_shared:];memory_audit=episode.memory_audit
            rejected={x["strategy_id"] for x in memory_audit.get("rejected",[])}
            injected=[x["strategy_id"] for x in memory_audit.get("decisions",[])
                      if x.get("accepted") and x["strategy_id"] not in rejected]
            decisions=memory_audit.get("decisions",[]);snapshot=hook.adapter.snapshot()
            row={"method":method,"parser_id":bindings[method].parser_id,"task_id":task_id,"seed":manifest["seeds"][0],
              "termination":episode.termination,"official_success":bool(tracker.success),
              "official_checks_passed":tracker.pass_count,"official_checks_total":tracker.num_tests,
              "input_tokens":sum(x["input_tokens"] for x in task_usage),
              "output_tokens":sum(x["output_tokens"] for x in task_usage),
              "api_calls":sum(x["api_calls"] for x in task_usage),"actual_usd":sum(x["usd"] for x in task_usage),
              "provider_latency_seconds":sum(x["latency_seconds"] for x in task_usage),
              "task_wall_seconds":monotonic_seconds()-started,"memory_count":len(json.loads(t1_snapshot)["strategies"]),
              "memory_storage_bytes":len(t1_snapshot.encode()),
              "parse_accepted":not any("current_contract_unparsed" in x.get("reasons",[]) for x in decisions),
              "compatible":sum(x.get("status")=="Compatible" for x in decisions),
              "conflict":sum(x.get("status")=="Conflict" for x in decisions),
              "unknown":sum(x.get("status")=="Unknown" for x in decisions),
              "injected_units":len(injected),"injected_ids":injected,
              "injected_tokens":memory_audit.get("context_tokens",0),"controlled_t1_formation":preload,
              "t2_formation":formation,"initial_snapshot_semantically_empty":not json.loads(initial)["strategies"],
              "usage":task_usage}
            rows.append(row);_write(folder/"task_01.json",row);_write(folder/"snapshot.json",json.loads(snapshot))
            _write(output/"results.json",rows)
        except Exception as exc:
            hook.adapter=hook.adapter.restore(t1_snapshot,owner,hook.adapter.config,counters.count_text,
                before_trusted,bindings[method]);hook._trusted=list(before_trusted)
            stopped={"method":method,"task_id":task_id,"rolled_back_to_controlled_t1":True,
                     "reason_type":type(exc).__name__,"reason":str(exc),"completed_tasks":len(rows)}
            _write(folder/"stopped.json",stopped);_write(output/"stopped.json",stopped);raise
    _write(output/"run_summary.json",{"status":"COMPLETED","tasks":len(rows),
      "usd":sum(x.usd for x in shared.rows),"api_calls":sum(x.api_calls for x in shared.rows),
      "authorization_id":authorization_id})
    return rows
