"""Independent Standard50 baseline contracts and one-attempt entry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from importlib.metadata import version
from contextlib import nullcontext
from unittest.mock import patch
import socket

from csem.schema import require
from .alfworld_authorization import consume
from .alfworld_execution_cli import _append, _exclusive_directory, openai_transport_factory
from .alfworld_formal_evaluation import FormalTaskSpec
from .alfworld_standard50 import StandardPolicy
from .alfworld_standard50_native import Standard50NativeFactory
from .alfworld_deepseek import DeepSeekActorProvider
from .alfworld_native_binding import NativeALFWorldFactory
from .alfworld_production_runner import ALFWorldEvaluationBinding, ALFWorldProductionRunner, HardBudget, RunnerLimits, TaskSpec, prompt_sha256
from .m10_e_logging import production_task, production_bank, production_event
from .metering import BudgetLedger
from .reasoningbank_glue import RB_METHOD, bind_embodied_reasoningbank_factory
from tools.m11_e3_native_acceptance import native_bindings

ANCHOR = Path("reports/m11_e4/standard50_manifest.json")
ANCHOR_SHA = "279bbd31db695b8227b5fcc3bfd7158126645edf83239e2ffb3764e0b178da9a"
DEV = Path("configs/m11_b_alfworld_reasoningbank_pilot.json")
METHODS = {"Trajectory Memory":"trajectory", RB_METHOD:"reasoningbank"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else checksum(stream)


def checksum(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def validate(path, expected, mode):
    require(sha(path)==expected and sha(ANCHOR)==ANCHOR_SHA, "Contract hash drift")
    plan, anchor = read(path), read(ANCHOR)
    arm = plan["method"]
    require(plan["schema"]=="m14-a2-standard50-v1" and plan["authorization"] is None
            and plan["real_execution_authorized"] is False and arm in METHODS, "Invalid baseline contract")
    for key in ("tasks","selection","selection_sha256","seed","prompt_sha256","model_id","model_version",
                "api_base_url","automatic_retries","cache_revision","memory_initialization","memory_injection_tokens","limits"):
        require(plan[key]==anchor[key], "Historical protocol drift: "+key)
    require(prompt_sha256()==plan["prompt_sha256"], "Actor prompt drift")
    require(plan["result_directory"]=="artifacts/m14_a2_alfworld_"+METHODS[arm]+"50_attempt", "Output drift")
    require((plan["memory_usd"],plan["memory_method_usd"],plan["total_usd"]) ==
            ((.02,1.,3.5) if arm==RB_METHOD else (0.,0.,2.5)), "Role or aggregate budget drift")
    if arm==RB_METHOD:
        require(plan["reasoningbank"]==read(DEV)["reasoningbank"], "ReasoningBank configuration drift")
    for name, digest in plan["source_hashes"].items():
        require(sha(name)==digest, "Source drift: "+name)
    for name, digest in anchor["source_hashes"].items():
        require(sha(name)==digest, "Historical runtime drift: "+name)
    require(sys.executable==plan["python"] and native_bindings()==read(anchor["boundary_evidence"])["native_bindings"],
            "Target environment drift")
    require(all(version(k)==v for k,v in plan["packages"].items()), "Installed package drift")
    tasks = tuple(FormalTaskSpec(**t) for t in plan["tasks"])
    require(len(set(tasks))==50 and [t.task_id for t in tasks]==read(plan["selection"])["task_order"],
            "Ordered task binding drift")
    worlds=Standard50NativeFactory(plan["cache"],64,plan["cache_revision"],tasks)
    for task in tasks:
        worlds.resolve_task_files(task)
    if mode!="recorded":
        require(not Path(plan["result_directory"]).exists(), "Attempt already exists")
    return plan,tasks,worlds


def backend_for(plan):
    if plan["method"]!=RB_METHOD:
        return nullcontext(None)
    from contextlib import contextmanager
    from baselines.reasoningbank.local_embedding import TransformersBGEBackend

    @contextmanager
    def load():
        path=Path(plan["reasoningbank"]["embedding_snapshot_path"])
        for name,digest in plan["embedding_sha256"].items():
            require(sha(path/name)==digest, "Embedding file drift: "+name)
        backend=TransformersBGEBackend(path)
        try:
            yield backend
        finally:
            backend.close()
    return load()


def run(plan,tasks,worlds,output,transport,count,backend):
    method=plan["method"]
    limits=RunnerLimits(**plan["limits"])
    budget=HardBudget(limits)
    ledger=BudgetLedger(.05+plan["memory_usd"],plan["total_usd"],plan["total_usd"])
    budget.bind_shared_ledger(ledger)
    budget.settlement_sink=lambda row:_append(output/"usage_settlement.jsonl",row)
    budget.usage_observation_sink=lambda row:_append(output/"usage_observation.jsonl",row)
    factory=None
    if method==RB_METHOD:
        require(backend is not None, "CUDA embedding backend required")
        factory=bind_embodied_reasoningbank_factory(plan,chat_transport=transport,
            count_messages=lambda messages:len(json.dumps(messages,ensure_ascii=False).encode())+512,
            count_text=count,ledger=ledger,local_embedding_backend=backend)
    runner=ALFWorldProductionRunner(method=method,seed=0,world_factory=worlds,
        provider=DeepSeekActorProvider(transport),evaluator_binding=ALFWorldEvaluationBinding(simulated=False),
        task_policy=StandardPolicy(tasks),budget=budget,count_tokens=count,model_id=plan["model_id"],
        max_steps=limits.max_steps,max_output_tokens=limits.max_output_tokens,
        memory_tokens=plan["memory_injection_tokens"],reasoningbank_factory=factory)
    for category,partition in runner.partitions.items():
        _append(output/"execution_audit.jsonl",{"event":"initial_bank","partition":category,
                                               "snapshot":partition.adapter.snapshot()})
    rows=[]
    for position,task in enumerate(tasks,1):
        with production_task(output/"telemetry.jsonl",dict(run_id=plan["run_id"],benchmark="ALFWorld",
             method=method,task_ids=[t.task_id for t in tasks]),task_id=task.task_id,
             order_index=position,requested_seed=0) as terminal:
            before=runner.partitions[task.category].adapter.snapshot()
            result=runner.run_task(task).to_dict()
            after=runner.partitions[task.category].adapter.snapshot()
            production_bank(before,after,partitions=[task.category],outcome=result["status"])
            terminal["terminal_status"]=result["status"]
            result["provenance"]["standard50_selection_sha256"]=plan["selection_sha256"]
            result["provenance"]["provider_network"]=not plan.get("recorded",False)
            _append(output/"results.jsonl",result)
            require(len(worlds.sessions)==position, "Native session creation mismatch")
            session=worlds.sessions[-1]
            _append(output/"world_lifecycle.jsonl",session.lifecycle)
            provenance=result["provenance"]
            require(session.closed and not ledger.usage_unknown and not provenance.get("cost_state_may_be_incomplete")
                    and not provenance.get("memory_rollback_failure")
                    and provenance.get("failure_class")!="system_integrity_failure"
                    and result["status"] not in {"budget_stopped","evaluation_blocked"},
                    "Stop without retry after integrity or budget failure")
            rows.append(result)
    _append(output/"execution_audit.jsonl",{"event":"completed","worlds":len(rows),
                                           "aggregate_ledger":ledger.summary()})
    return rows


def attempt(plan,tasks,worlds,output,record,identity,transport,count,backend):
    require(read(record)==identity, "Approval record mismatch")
    require(not output.exists(), "Attempt already exists")
    marker=consume(record,identity["authorization_id"],identity["manifest_sha256"])
    out=_exclusive_directory(output)
    _append(out/"execution_audit.jsonl",{"event":"authorization_consumed","marker":str(marker)})
    try:
        return run(plan,tasks,worlds,out,transport,count,backend)
    except BaseException as exc:
        _append(out/"execution_audit.jsonl",{"event":"failed_no_retry","error_type":type(exc).__name__})
        raise


def recorded(plan, expected, output, count, backend):
    fixture=read(DEV)
    tasks=tuple(TaskSpec(**t) for t in fixture["tasks"])
    class DevelopmentCompiledFactory(Standard50NativeFactory):
        def resolve_task_files(self,task):
            require(task in self.allowed_tasks and task.split=="train", "Unapproved recorded task")
            return NativeALFWorldFactory.resolve_task_files(self,task)

    worlds=DevelopmentCompiledFactory(plan["cache"],2,plan["cache_revision"],tasks)
    captures=[]

    def response(**request):
        if "extra_body" in request:
            captures.append(request["messages"])
            content="Thought: Inspect.\nAction: look"
        elif request["temperature"]==0:
            content='{"status":"success","rationale":"Recorded public feedback"}'
        else:
            content='[{"title":"Inspect","description":"Public goal","content":"Inspect the room."}]'
        return {"choices":[{"finish_reason":"stop","message":{"content":content,"tool_calls":None,
                  "reasoning_content":None}}],"usage":{"prompt_tokens":20,"completion_tokens":5,
                  "total_tokens":25,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":20,
                  "completion_tokens_details":{"reasoning_tokens":0}}}

    fixture_plan={**plan,"recorded":True,"limits":{**plan["limits"],"max_steps":2}}
    output=Path(output)
    require(not output.exists(), "Recorded output already exists")
    output.parent.mkdir(parents=True,exist_ok=True)
    record=output.with_suffix(".recorded-approval.json")
    identity=dict(authorization_id="recorded-"+expected,manifest_sha256=expected)
    with record.open("x",encoding="utf8") as f:
        json.dump(identity,f)
    rows=attempt(fixture_plan,tasks,worlds,output,record,identity,response,count,backend)
    require(len(rows)==2 and all(r["status"]=="completed" for r in rows), "Recorded lifecycle failed")
    require(rows[0]["memory_operations"]["formation_added"]>0
            and rows[1]["memory_operations"]["injection_count"]>0, "Formation or injection missing")
    require(len(captures)==4 and all("(empty)" not in x["content"].split(
        "Retrieved long-term memory",1)[1].split("Available actions",1)[0]
        for msg in captures[2:] for x in msg), "No recorded transport memory on target")
    if plan["method"]==RB_METHOD:
        roles={e["role"] for r in rows for e in r["provenance"]["memory_provider_events"]}
        require({"Embedding","Judge","Extractor"}<=roles, "Memory roles missing")
    try:
        attempt(fixture_plan,tasks,worlds,output,record,identity,response,count,backend)
    except ValueError:
        pass
    else:
        raise AssertionError("Recorded replay accepted")
    failed=output.with_name(output.name+"_fault")
    record=failed.with_suffix(".recorded-approval.json")
    with record.open("x",encoding="utf8") as f:
        json.dump(identity,f)
    fault_worlds=DevelopmentCompiledFactory(plan["cache"],2,plan["cache_revision"],tasks)

    def fail(**_request):
        raise TimeoutError("Recorded uncertain transport")

    try:
        attempt(fixture_plan,tasks,fault_worlds,failed,record,identity,fail,count,backend)
    except ValueError:
        require(len(fault_worlds.sessions)==1 and fault_worlds.sessions[0].closed,
                "Fault path did not close Native World")
        failed_rows=(failed/"results.jsonl").read_text(encoding="utf8").splitlines()
        require(len(failed_rows)==1 and json.loads(failed_rows[0])["provenance"]["cost_state_may_be_incomplete"],
                "Fault path lost unknown usage or continued")
    else:
        raise AssertionError("Recorded uncertain transport did not stop")
    print("RECORDED_CLI_PASS",plan["method"],len(rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("preflight","recorded","authorize","real"))
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--record",type=Path)
    parser.add_argument("--recorded-output",type=Path)
    args=parser.parse_args()
    plan,tasks,worlds=validate(args.manifest,args.sha256,args.mode)
    from litellm import token_counter
    count=lambda text:token_counter(model=plan["model_id"],messages=[{"role":"user","content":text}])
    if args.mode=="recorded":
        require(args.recorded_output is not None,"Recorded output required")
        require(args.recorded_output.resolve()!=Path(plan["result_directory"]).resolve(),"Recorded output must differ")
        def deny(*_a,**_k):
            raise AssertionError("External network prohibited in recorded mode")
        with patch.object(socket.socket,"connect",deny), patch.object(socket.socket,"connect_ex",deny), backend_for(plan) as backend:
            recorded(plan,args.sha256,args.recorded_output,count,backend)
        return
    if args.mode=="preflight":
        with backend_for(plan) as backend:
            if backend:
                probe=backend(["Public room observation."])
                require(len(probe["vectors"][0])==1024 and probe["peak_device_memory_bytes"]>0,"CUDA BGE probe failed")
        print("PREFLIGHT_PASS")
        return
    require(plan["status"]=="READY_TO_REQUEST_AUTHORIZATION" and args.record is not None,
            "Acceptance or approval record incomplete")
    identity=dict(authorization_id="m14-a2-"+args.sha256,manifest_sha256=args.sha256,
                  budget_usd=plan["total_usd"],output=plan["result_directory"])
    require(not Path(str(args.record)+".consumed.json").exists(),"Approval already consumed")
    if args.mode=="authorize":
        phrase=f"APPROVE ALFWORLD {METHODS[plan['method']].upper()}50 {args.sha256} USD {plan['total_usd']:.2f} ONE ATTEMPT"
        require(sys.stdin.isatty() and input(phrase+"\nApproval> ")==phrase,"Approval phrase mismatch")
        with args.record.open("x",encoding="utf8") as stream:
            json.dump(identity,stream)
            stream.flush()
            os.fsync(stream.fileno())
        return
    require(read(args.record)==identity,"Approval record mismatch")
    with backend_for(plan) as backend:
        attempt(plan,tasks,worlds,Path(plan["result_directory"]),args.record,identity,
                openai_transport_factory(plan),count,backend)


if __name__=="__main__":
    main()
