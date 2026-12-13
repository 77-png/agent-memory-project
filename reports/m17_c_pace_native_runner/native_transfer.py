"""Repeat only the fixed public Cool-to-Clean fixture on Native Worlds offline."""
import json
from pathlib import Path
import socket
from unittest.mock import patch

from reports.m17_c_pace_native_runner.recorded import (
    archive,cli,frozen,with_runner,actor_diagnostics,run_arm,length_proof,read_jsonl,
)

def main():
    out=cli._exclusive_directory(Path("reports/m17_c_pace_native_runner/native_transfer_v2"))
    plan=cli.read("reports/m15_d/manifest.json")
    rows,traces,_=archive()
    source,target=[rows[i-1]["provenance"]["task_spec"] for i in (3,6)]
    tasks=tuple(cli.TaskSpec(**r) for r in (source,target))
    worlds=frozen.DevelopmentWorlds(plan["cache"],40,plan["cache_revision"],tasks)
    from litellm import token_counter
    count=lambda s:token_counter(model=plan["model_id"],messages=[{"role":"user","content":s}])
    seen={}
    def transport(**req):
        i=len(worlds.sessions)-1
        task=tasks[i].task_id
        step=seen.get(task,0)+1;seen[task]=step
        expected=traces[task][step]
        prompt=req["messages"][0]["content"]
        assert expected["action"] in worlds.sessions[-1].actor_actions
        mem=prompt.split("entities):\n",1)[1].split("\n\nAvailable actions:",1)[0]
        cli._append(out/"sent.jsonl",dict(task_id=task,step=step,memory=mem,
            memory_tokens=count(mem) if mem!="(empty)" else 0,overall_tokens=count(prompt)))
        response=frozen.recorded_transport(**req)
        response["choices"][0]["message"]["content"]="Thought: Recorded historical action.\nAction: "+expected["action"]
        return response
    def deny(*a,**kw):raise AssertionError("Network forbidden")
    with patch.object(socket.socket,"connect",deny),patch.object(socket.socket,"connect_ex",deny),with_runner(True,out),actor_diagnostics(out):
        result=run_arm(plan,"CSEM Full",tasks,worlds,out,transport,count,None,recorded=True,limit_overrides={"max_steps":40},length_policy=length_proof)
    assert len(result)==2 and all(w.closed for w in worlds.sessions)
    target_sent=[e for e in read_jsonl(out/"sent.jsonl") if e["task_id"]==tasks[1].task_id and e["memory"]!="(empty)"]
    assert any(any(u["kind"]=="Local Segment" and u["source_task_id"]==tasks[0].task_id for u in json.loads(e["memory"])) for e in target_sent)
    cli._append(out/"audit.jsonl",dict(event="native_cross_operation_transport_verified",target_memory_requests=len(target_sent),
                worlds_closed=2,recorded_model_responses=True))
    print("NATIVE_CROSS_OPERATION_TRANSPORT_PASS")
if __name__=="__main__":main()

