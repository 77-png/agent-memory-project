"""Focused cold-path checks with the frozen Actor provider transport."""
import json
from pathlib import Path
from types import SimpleNamespace

from csem.schema import digest
from m6_memory_runner.alfworld_deepseek import DeepSeekActorProvider
from reports.m17_c_pace_native_runner.recorded import frozen
from reports.m17_d_pace_final_acceptance.runner import PaceBank, PaceRunner

GOAL = "put a clean cup in cabinet."
LOCAL = dict(id="local",kind="Local Segment",container="fridge",span=[1,2],
             text="If the currently reachable fridge is confirmed closed, open it and inspect the returned contents.")
FULL = dict(id="full",kind="Full Trajectory",span=[0,4],text="REJECTED CONCRETE HISTORICAL ACTION",
            full_proof={"actions":[digest("look")]})
OUT = Path(__file__).parent


def main():
    from litellm import token_counter
    count = lambda text: token_counter(model="deepseek-flash",messages=[{"role":"user","content":text}])
    bank = PaceBank("counterexamples",count,4000)
    bank.rows = [dict(task_id="source",goal=GOAL,units=[FULL,LOCAL])]
    sent, audit = [], []
    def transport(**request):
        prompt = request["messages"][0]["content"]
        memory = prompt.split("entities):\n",1)[1].split("\n\nAvailable actions:",1)[0]
        sent.append(memory)
        return frozen.recorded_transport(**request)
    provider = DeepSeekActorProvider(transport)
    protocol = "ALFWorld public action protocol: cleaning_appliance supports clean."
    cases = [
        ("A","put a clean cup in shelf.","","Conflict",False),
        ("B","put a clean cup on cabinet.","","Conflict",False),
        ("C","put two cups in cabinet.","","Conflict",False),
        ("D","put a cool cup in shelf.","The fridge 1 is closed.","Conflict",True),
        ("E","put a cool cup in shelf.","You open the fridge 1. The fridge 1 is open.","Conflict",False),
        ("F",GOAL,"","Unknown",False),
    ]
    for label,goal,obs,status,local in cases:
        actor = object.__new__(PaceRunner)
        actor.partitions = {"p":SimpleNamespace(adapter=bank)}
        actor.task = SimpleNamespace(category="p",task_id=label)
        actor.last = None; actor.dynamic = True
        actor.effects_seen = set(); actor.anomaly_seen = set()
        actor.emit = lambda **row: audit.append(row)
        actor.count_tokens = count
        actions = ["look","open fridge 1"]
        prompt = actor._prompt(goal,obs,[],actions,"",protocol if label!="F" else "")
        provider.complete(prompt=prompt,model="deepseek-flash",temperature=0,max_output_tokens=512,
                          task_id=label,method="fixture",available_actions=actions)
        assert actor.decisions[0]["status"] == status
        assert "REJECTED CONCRETE" not in sent[-1]
        assert sent[-1] == "(empty)" if not local else json.loads(sent[-1])[0]["id"] == "local"
    initial = bank.snapshot()
    bank.capacity = len(initial.encode())
    def source(step,text):
        return SimpleNamespace(kind="public_observation",step=step,content=text,id=str(step),digest=lambda:digest(text))
    sources = [source(0,"The fridge 1 is closed."), source(1,"You open the fridge 1. The fridge 1 is open.")]
    spec = SimpleNamespace(content="look",task_id="new")
    view = SimpleNamespace(sources=sources,get=lambda _:spec,is_public_visible=lambda _:True)
    episode = SimpleNamespace(view=view,task_source_id="goal",record_hash="probe",actions=[
         dict(historical_step=1,executed=True,action_sha256=digest("open fridge 1"))])
    try:
        bank.update(episode)
    except ValueError as exc:
        assert "capacity" in str(exc)
    else:
        raise AssertionError("Capacity rejection missing")
    assert bank.snapshot() == initial and len(bank.rows)==1
    output = dict(cases=[dict(case=c[0],actual_sent=m) for c,m in zip(cases,sent)], routing=audit,
                  capacity=dict(nonempty=True,bytes=len(initial.encode()),before=digest(initial),after=bank.snapshot_hash()))
    (OUT/"focused_acceptance.json").write_text(json.dumps(output,indent=2)+"\n")
    print("FOCUSED_TRANSPORT_AND_NONEMPTY_ROLLBACK_PASS")


if __name__=="__main__":
    main()
