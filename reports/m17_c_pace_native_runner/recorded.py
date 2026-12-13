"""Network-disabled Native and archived-trajectory tests through the shared production loop."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import socket
from unittest.mock import patch

from reports.m16_a5_safe_length_termination.controller import (
    cli,run,length_proof,run_arm,actor_diagnostics,frozen,replay,read_jsonl,
)
from reports.m17_c_pace_native_runner.runner import PaceRunner,PaceBank
from m6_memory_runner.alfworld_production_runner import ActorWorldSession,TaskAccessPolicy
from baselines.trajectory_memory import METHOD as TRAJECTORY

DIR=Path(__file__).parent
ROOT=Path("artifacts/m14_c4_hybrid_dev_attempt_v1")

def qualify(plan):
    old=cli.read("reports/m14_c4/pilot_manifest.json")
    dev=cli.read(cli.DEV)
    guard=TaskAccessPolicy(dev["held_out_guard"],dev["exposure_ledger"])
    formal={x["task_id"] for x in cli.read(cli.ANCHOR)["tasks"]}
    tasks=[]
    for row in old["tasks"]:
        x=cli.TaskSpec(**row["spec"])
        if x.split!="train":continue
        guard.validate(x)
        assert x.task_id not in formal
        tasks.append(x)
    tasks=tuple(tasks[:8])
    assert len(tasks)==8
    worlds=frozen.DevelopmentWorlds(plan["cache"],2,plan["cache_revision"],tasks)
    for x in tasks:worlds.resolve_task_files(x)
    return tasks

def archive():
    d=ROOT/"basic"
    rows=read_jsonl(d/"results.jsonl")
    traces=defaultdict(list)
    for x in read_jsonl(d/"world_trace.jsonl"):traces[x["task_id"]].append(x)
    avail=defaultdict(list)
    for x in read_jsonl(d/"prompt_requests.jsonl"):
        wire=x["request"]["messages"][0]["content"].split("\n\nAvailable actions:",1)[1]
        avail[x["task_id"]].append([line[2:] for line in wire.splitlines() if line.startswith("- ")])
    return rows,traces,avail

class ReplayWorld:
    def __init__(self,trace,available):
        self.trace=trace;self.available=available;self.at=0
    def state(self):
        return {"admissible_commands":self.available[self.at] if self.at<len(self.available) else [],
                "won":False}
    def reset(self):return self.trace[0]["observation"],self.state()
    def step(self,action):
        assert action==self.trace[self.at+1]["action"]
        self.at+=1
        return self.trace[self.at]["observation"],0,self.at+1==len(self.trace),self.state()
    def close(self):pass

def with_runner(dynamic,output):
    def factory(**kwargs):
        return PaceRunner(dynamic=dynamic,emit=lambda **row:cli._append(output/"routing.jsonl",row),**kwargs)
    return patch.object(cli,"ALFWorldProductionRunner",factory)

def counterfactual(plan,output,count):
    rows,trace,available=archive()
    manifest=cli.read("reports/m14_c4/pilot_manifest.json")
    specs={x["spec"]["task_id"]:cli.TaskSpec(**x["spec"]) for x in manifest["tasks"]}
    selected=[rows[i-1]["task_id"] for i in (2,3,6,7,12)]
    assert all(rows[i-1]["status"]=="completed" for i in (2,3,6,7,12))
    tasks=tuple(specs[t] for t in selected)
    actual={}
    for label,method,dynamic in (("original","CSEM Full",None),("trajectory",TRAJECTORY,None),
                                  ("static","CSEM Full",False),("lite","CSEM Full",True)):
        folder=cli._exclusive_directory(output/label)
        class Worlds:
            def __init__(self):self.sessions=[]
            def __call__(self,task):
                world=ActorWorldSession(ReplayWorld(trace[task.task_id],available[task.task_id]))
                world.task_id=task.task_id
                self.sessions.append(world);return world
        worlds=Worlds(); sent=[]
        def transport(**request):
            prompt=request["messages"][0]["content"]
            memory=prompt.split("entities):\n",1)[1].split("\n\nAvailable actions:",1)[0]
            world=worlds.sessions[-1]
            tokens=count(memory) if memory!="(empty)" else 0
            assert tokens<=4000
            if memory!="(empty)":assert prompt.count(memory)==1
            from csem.schema import digest
            event=dict(task_id=world.task_id,step=world.native.at+1,memory=memory,actual_memory_tokens=tokens,
                       overall_input_tokens=count(prompt),prompt_hash=digest(prompt))
            sent.append(event);cli._append(folder/"sent.jsonl",event)
            result=frozen.recorded_transport(**request)
            result["choices"][0]["message"]["content"]="Thought: Recorded.\nAction: "+world.native.trace[world.native.at+1]["action"]
            return result
        from contextlib import nullcontext
        with with_runner(dynamic,folder) if dynamic is not None else nullcontext(),actor_diagnostics(folder):
            run_arm(plan,method,tasks,worlds,folder,transport,count,None,recorded=True,length_policy=length_proof)
        assert all(w.closed for w in worlds.sessions)
        actual[label]=sent
    assert len({tuple((x["task_id"],x["step"]) for x in v) for v in actual.values()})==1
    def bank_states(label):
        return [x["snapshot"] for x in read_jsonl(output/label/"audit.jsonl") if x["event"]=="initial_bank"]
    assert bank_states("static")==bank_states("lite")
    assert [r["provenance"]["episode_envelope_sha256"] for r in read_jsonl(output/"static/results.jsonl")]==[
        r["provenance"]["episode_envelope_sha256"] for r in read_jsonl(output/"lite/results.jsonl")]
    def snapshots(label):
        return [x["snapshot"] for x in read_jsonl(output/label/"routing.jsonl") if x["event"]=="post_task_bank"]
    assert snapshots("static")==snapshots("lite")
    changes=[dict(static=s,lite=l) for s,l in zip(actual["static"],actual["lite"]) if s["memory"]!=l["memory"]]
    route=[x for x in read_jsonl(output/"lite/routing.jsonl") if x["event"]=="retrieval"]
    assert changes and {"Compatible","Conflict","Unknown"}<={d["status"] for x in route for d in x["decisions"]}
    assert {"Full Trajectory","Local Segment","Strategy"}<={d["granularity"] for x in route for d in x["decisions"] if d["accepted"]}
    cross=[d for x in route for d in x["decisions"] if d["accepted"] and
            d["granularity"]=="Local Segment" and "pick_clean_" in x["task_id"] and "pick_cool_" in d["source_task_id"]]
    bank=PaceBank("oversize",count,4000)
    bank.rows=[{"task_id":"archived-unit-padding-probe","goal":"test","contract":None,
        "units":[{"id":"oversized","kind":"Local Segment","container":"cabinet","span":[0,1],"text":" verify"*5000}]}]
    context,decisions=bank.route("test",dict(closed=["cabinet 1"],effects=[],started=True))
    assert not context and decisions[0]["over_budget"] and not decisions[0]["accepted"]
    return dict(cross_operation_local=cross,oversize_probe=decisions[0],task_ids=selected,same_public_replayed_inputs=True,changes=changes,
                sent_counts={k:len(v) for k,v in actual.items()})

def native(plan,tasks,output,count):
    checks={}
    for label in ("normal","length","unknown","capacity","task_budget"):
        folder=cli._exclusive_directory(output/label)
        worlds=frozen.DevelopmentWorlds(plan["cache"],2,plan["cache_revision"],tasks)
        sent=0
        def transport(**req):
            nonlocal sent
            sent+=1
            if sent==1 and label=="length":
                return read_jsonl(replay.RUN/"actor_diagnostics.jsonl")[-1]["raw_response"]
            if sent==1 and label=="unknown":raise TimeoutError("Recorded unknown")
            return frozen.recorded_transport(**req)
        try:
            with with_runner(True,folder),actor_diagnostics(folder):
                result=run_arm(plan,"CSEM Full",tasks,worlds,folder,transport,(lambda x:max(700,count(x))) if label=="length" else count,None,
                    recorded=True,limit_overrides={"max_steps":2,**({"usd_per_task":0.0001} if label=="task_budget" else {})},
                    capacity=1 if label=="capacity" else 262144,length_policy=length_proof)
        except ValueError:
            assert label in ("unknown","capacity")
            result=read_jsonl(folder/"results.jsonl")
            assert len(result)==1 and result[0]["provenance"].get("memory_rollback_verified")
        else:
            assert label not in ("unknown","capacity") and len(result)==len(tasks)
            if label=="length":assert result[0]["failure_reason"]=="actor_output_length"
            if label=="task_budget":assert not sent and all(r["failure_reason"]=="actor_task_usd_pre_send" for r in result)
        assert all(w.closed for w in worlds.sessions)
        checks[label]=dict(worlds=len(worlds.sessions),requests=sent,first_result=result[0]["failure_reason"])
    return checks

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    a=p.parse_args()
    out=cli._exclusive_directory(a.output)
    plan=cli.read("reports/m15_d/manifest.json")
    from litellm import token_counter
    count=lambda text:token_counter(model=plan["model_id"],messages=[{"role":"user","content":text}])
    def deny(*_,**kw):raise AssertionError("No networking")
    with patch.object(socket.socket,"connect",deny),patch.object(socket.socket,"connect_ex",deny):
        cohort=qualify(plan)
        (out/"qualified_tasks.json").write_text(json.dumps([vars(x) for x in cohort],indent=2),encoding="utf8")
        cf=counterfactual(plan,out,count)
        (out/"counterfactual.json").write_text(json.dumps(cf,indent=2),encoding="utf8")
        checks=native(plan,cohort[:2],out,count)
        (out/"native_acceptance.json").write_text(json.dumps(checks,indent=2),encoding="utf8")
        print("PACE_RECORDED",len(cf["changes"]),checks)
if __name__=="__main__":main()

