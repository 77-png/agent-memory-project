"""Isolated deterministic PACE routing inside the frozen ALFWorld Actor loop."""
import json
import re

from baselines.trajectory_memory import embed
from csem.alfworld_state_contract import parse_state_transformation_public
from csem.schema import canonical,digest,require
from m6_memory_runner.alfworld_production_runner import ALFWorldProductionRunner


def contract(goal):
    parsed=parse_state_transformation_public(goal)
    fields={f.path:f.value for f in parsed.facts}
    op=fields.get("transformation.operation")
    obj=fields.get("selection.entities")
    return (op,obj) if not parsed.issues and op and obj else None


def public_state(observation,actions,history):
    closed=sorted({m.lower() for m in re.findall(r"The ([a-z]+ \d+) is closed\.",observation,re.I)
                   if "open "+m.lower() in actions})
    effects=[]
    for line in observation.splitlines():
        m=re.match(r"^You (open|close|pick up|clean|cool|heat|move) the ([a-z]+ \d+)",line,re.I)
        if m:effects.append(tuple(s.lower() for s in m.groups()))
    anomaly=bool(re.search(r"nothing happens|you (?:cannot|can't)|not possible",observation,re.I))
    return dict(closed=closed,effects=effects,anomaly=anomaly,started=bool(history))


class PaceBank:
    def __init__(self,owner,count,limit,capacity=262144):
        self.owner,self.count,self.limit,self.capacity=owner,count,limit,capacity
        self.rows=[]

    def snapshot(self):
        return canonical(dict(owner=self.owner,rows=self.rows))

    def snapshot_hash(self):
        return digest(self.snapshot())

    def restore(self,wire):
        state=json.loads(wire)
        require(state["owner"]==self.owner and len(wire.encode())<=self.capacity,"PACE snapshot drift")
        self.rows=state["rows"]

    def retrieve_audited(self,*args,**kwargs):
        return "",dict(accepted=0,context_tokens=0,decisions=[])

    def update(self,t):
        task=t.view.get(t.task_source_id)
        c=contract(task.content)
        evidence=[dict(step=s.step,text=s.content,source_id=s.id,hash=s.digest()) for s in t.view.sources
                  if s.kind=="public_observation" and t.view.is_public_visible(s)]
        acts={a["historical_step"]:a for a in t.actions if a["executed"]}
        units=[]
        if c and evidence:
            # Whole/strategy candidates require witnessed pickup, transformation and placement
            # of the same instance, in order. Task identity is checked separately on reuse.
            effects=[]
            for row in evidence:
                m=re.match(r"^You (pick up|clean|cool|heat|move) the ([a-z]+ \d+)",row["text"],re.I)
                if m and "apis.alfworld."+{"pick up":"get_object","move":"place"}.get(m[1],m[1]+"_object") in acts.get(row["step"],{}).get("endpoints",[]): effects.append((row["step"],*m.groups()))
            chain=next(((a,b,d) for a in effects for b in effects for d in effects
                        if a[1]=="pick up" and b[1]==c[0] and d[1]=="move"
                        and a[2]==b[2]==d[2] and a[0]<b[0]<d[0]),None)
            if chain:
                first,last=chain[0][0],chain[-1][0]
                units += [
                    dict(kind="Full Trajectory",span=[0,evidence[-1]["step"]],text=[dict(row, action_endpoints=acts.get(row["step"],{}).get("endpoints",[])) for row in evidence]),
                    dict(kind="Strategy",span=[first,last],text=f"Acquire the current object, confirm public {c[0]} feedback before final placement, and use the current destination."),
                ]
        for row in evidence:
            m=re.match(r"^You open the ([a-z]+ \d+)\. The \1 is open\.",row["text"],re.I)
            action=acts.get(row["step"],{})
            if not m or action.get("action_sha256")!=digest("open "+m[1].lower()):continue
            before=next((x for x in evidence if x["step"]==row["step"]-1),None)
            entity=m[1].lower(); kind=entity.split()[0]
            if before and f"The {entity} is closed." in before["text"]:
                units.append(dict(kind="Local Segment",container=kind,span=[before["step"],row["step"]],
                     text=f"If the currently reachable {kind} is confirmed closed, open it and inspect the returned contents.",
                     witnesses=[before,row]))
        added=0
        if units and not any(r["task_id"]==task.task_id for r in self.rows):
            for u in units:u["id"]=digest([t.record_hash,u])
            self.rows.append(dict(task_id=task.task_id,goal=task.content,contract=c,units=units))
            require(len(self.snapshot().encode())<=self.capacity,"PACE capacity exceeded")
            added=len(units)
        return dict(added=added,formed=len(units),stored_ids=[u["id"] for u in units] if added else [])

    def route(self,goal,state):
        target=json.loads(canonical(contract(goal)))
        query=embed(goal)
        ranked=sorted(self.rows,key=lambda r:-sum(v*query.get(k,0) for k,v in embed(r["goal"]).items()))
        decisions=[]
        context=""
        for source in ranked:
            for u in source["units"]:
                kind=u["kind"]; status="Unknown"
                if kind=="Local Segment":
                    if any(x.split()[0]==u["container"] for x in state["closed"]):status="Compatible"
                    elif any(v.startswith(u["container"]+" ") and e=="open" for e,v in state["effects"]):status="Conflict"
                elif target is not None and source["contract"] is not None:
                    if canonical(source["contract"])!=canonical(target):status="Conflict"
                    elif kind=="Full Trajectory" and ((state["effects"] or state.get("has_effect"))):status="Conflict"
                    elif state.get("confirmed_transformation_or_placement"):status="Conflict"
                    else:status="Compatible"
                wire=canonical([dict(id=u["id"],kind=kind,source_task_id=source["task_id"],
                                     source_span=u["span"],experience=u["text"])])
                tokens=self.count(wire)
                accepted=not context and status=="Compatible" and tokens<=self.limit
                if accepted:context=wire
                decisions.append(dict(id=u["id"],granularity=kind,status=status,accepted=accepted,
                     actual_tokens=tokens,source_task_id=source["task_id"],span=u["span"],
                     over_budget=tokens>self.limit))
        return context,decisions


class PaceRunner(ALFWorldProductionRunner):
    def __init__(self,*,dynamic=True,emit=lambda **_:None,**kwargs):
        super().__init__(**kwargs)
        self.dynamic,self.emit=dynamic,emit
        for part in self.partitions.values():
            part.adapter=PaceBank(part.owner,self.count_tokens,4000)
            def rollback(checkpoint,part=part):
                wire,trusted=checkpoint
                part.adapter.restore(wire);part.trusted=list(trusted)
            part.rollback=rollback

    def run_task(self,task):
        self.task=task
        self.effects_seen=set()
        self.context=""; self.decisions=[];self.last=None;self.trigger=None;self.repeated=False
        result=super().run_task(task)
        self.emit(event="post_task_bank",task_id=task.task_id,
                  snapshot=self.partitions[task.category].adapter.snapshot())
        return result

    def _prompt(self,goal,observation,history,actions,memory,public_protocol):
        bank=self.partitions[self.task.category].adapter
        state=public_state(observation,actions,history)
        new=set(state["effects"])-self.effects_seen
        self.effects_seen.update(state["effects"])
        state["has_effect"]=bool(self.effects_seen)
        state["confirmed_transformation_or_placement"]=any(e in ("clean","cool","heat","move") for e,_ in self.effects_seen)
        # Free text and turn count are not progress.
        key=digest([state["closed"],sorted(self.effects_seen),state["anomaly"]])
        trigger=None
        if self.last is None:trigger="task_start"
        elif self.dynamic and (key!=self.last or new):
            trigger="explicit_anomaly" if state["anomaly"] else "verified_effect_or_affordance_change"
            self.repeated=False
        elif self.dynamic and not self.repeated:
            trigger="repeated_or_no_new_evidence";self.repeated=True
        if trigger:
            self.context,self.decisions=bank.route(goal,state)
            self.trigger=trigger
            self.emit(event="retrieval",task_id=self.task.task_id,trigger=trigger,public_state=state,
                      decisions=self.decisions,memory=self.context)
        self.last=key
        prompt=super()._prompt(goal,observation,history,actions,self.context,public_protocol)
        self.emit(event="actor_prompt_prepared",task_id=self.task.task_id,prompt_hash=digest(prompt),
                  trigger=self.trigger,selected=[d for d in self.decisions if d["accepted"]],
                  input_tokens=self.count_tokens(prompt),memory_tokens=self.count_tokens(self.context) if self.context else 0)
        return prompt

