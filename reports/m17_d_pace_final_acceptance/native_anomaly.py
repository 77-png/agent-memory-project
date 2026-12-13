"""Replay real Native public anomaly feedback through the production prompt path."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import socket

from reports.m17_d_pace_final_acceptance import recorded
from reports.m17_d_pace_final_acceptance.runner import PaceBank,PaceRunner,public_state
from m6_memory_runner.alfworld_deepseek import DeepSeekActorProvider


def main():
    from litellm import token_counter
    plan=recorded.cli.read("reports/m15_d/manifest.json")
    count=lambda text:token_counter(model=plan["model_id"],messages=[{"role":"user","content":text}])
    out=Path(__file__).with_name("native_anomaly.json")
    def deny(*args,**kwargs):raise AssertionError("No networking")
    with patch.object(socket.socket,"connect",deny),patch.object(socket.socket,"connect_ex",deny):
        task=recorded.qualify(plan)[0]
        worlds=recorded.frozen.DevelopmentWorlds(plan["cache"],64,plan["cache_revision"],(task,))
        world=worlds(task)
        try:
            initial=world.reset()
            # Direct Native negative probe. The production Actor itself still
            # cannot submit an inadmissible command.
            failure=world.step("pace invalid command probe")[0]
            actions=list(world.actor_actions)
            assert public_state(failure,actions,[])["anomaly"],repr(failure)
        finally:
            world.close()
        assert world.closed
        actor=object.__new__(PaceRunner)
        actor.partitions={task.category:SimpleNamespace(adapter=PaceBank("fixture",count,4000))}
        actor.task=task; actor.last=None; actor.dynamic=True
        actor.effects_seen=set(); actor.anomaly_seen=set();actor.count_tokens=count
        audit=[];sent=[]
        actor.emit=lambda **row:audit.append(row)
        def transport(**request):
            sent.append(request["messages"][0]["content"])
            return recorded.frozen.recorded_transport(**request)
        provider=DeepSeekActorProvider(transport)
        for observation in (initial,failure,failure,failure):
            prompt=actor._prompt("put a cool mug in coffeemachine.",observation,[],actions,"","")
            provider.complete(prompt=prompt,model=plan["model_id"],temperature=0,max_output_tokens=512,
                              task_id=task.task_id,method="Recorded",available_actions=actions)
        triggers=[r["trigger"] for r in audit if r["event"]=="retrieval"]
        assert triggers==["task_start","explicit_anomaly"],triggers
        out.write_text(json.dumps(dict(task_id=task.task_id,public_failure=failure,world_closed=True,
                         triggers=triggers,sent=sent),indent=2)+"\n")
        print("NATIVE_ANOMALY_PASS")


if __name__=="__main__":
    main()
