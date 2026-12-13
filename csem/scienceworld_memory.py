"""ScienceWorld bindings for Basic Strategy and CSEM using Actor-visible evidence."""
from dataclasses import asdict, dataclass
import json

from experiments.m6_memory_runner.m10_e_logging import remember_memory

from .benchmark import EpisodeEnvelope
from .schema import canonical, digest, require
from .scienceworld_contract import parse_scienceworld_contract
from .scienceworld_evidence_verifier import verify_public_conductivity_procedure

@dataclass(frozen=True)
class ScienceStrategy:
    id:str; family:str; operation:str; endpoints:tuple[str,...]; source_task_id:str
    source_record_hash:str; evidence_hashes:tuple[str,...]; text:str; evidence_status:str
    applicability_goal:str = ''

    def __post_init__(self):
        require(self.evidence_status == "source_supported", "Unverified ScienceWorld strategy")
        require(bool(self.endpoints) and bool(self.evidence_hashes), "Missing ScienceWorld evidence")
        parts=[self.family,self.operation,self.endpoints,self.evidence_hashes]
        if self.applicability_goal: parts.extend((self.applicability_goal,self.text))
        expected = "sws_" + digest(parts)[:24]
        require(self.id == expected, "ScienceWorld strategy hash mismatch")

_NON_PROGRESS_ENDPOINTS = frozenset(("apis.scienceworld.look", "apis.scienceworld.inventory",
                                     "apis.scienceworld.task"))

def _form(task,envelope):
    require(isinstance(envelope,EpisodeEnvelope),"Invalid ScienceWorld envelope")
    if task.get('task_id')!=envelope.task_id or task.get('public_goal')!=envelope.instruction:
        return None,{'reason':'task_envelope_mismatch'}
    contract=parse_scienceworld_contract(task["task_name"],task["public_goal"])
    if contract.issues or not envelope.actions or not envelope.feedback:
        return None,{"reason":"insufficient_public_evidence"}
    endpoints=tuple(x.endpoints[0] for x in envelope.actions)
    productive=tuple(x for x in endpoints if x not in _NON_PROGRESS_ENDPOINTS)
    if len(productive) < 2:
        return None,{"reason":"insufficient_task_progress_evidence"}
    if task['task_name']=='test-conductivity':
        verified=verify_public_conductivity_procedure(envelope)
        if verified['status']=='Supported':
            hashes=verified['evidence_hashes']; material=verified['material']; bulb=verified['apparatus']
            text=(f'For the same public goal and available {bulb} and battery: first verify the lamp lights '
                  f'with battery anode connected to lamp cathode and battery cathode to lamp anode; '
                  f'then disconnect, insert {material} between battery anode and lamp cathode, '
                  'restore the other connection, and inspect the lamp. Record the observation; '
                  'do not assume a material property from unverified conditions.')
            strategy_id='sws_'+digest([contract.family,contract.operation,endpoints,hashes,verified['applicability_goal'],text])[:24]
            return ScienceStrategy(strategy_id,contract.family,contract.operation,endpoints,envelope.task_id,
                envelope.record_hash,hashes,text,'source_supported',verified['applicability_goal']),{}
        return None,{'reason':verified['reason']}
    # The current Envelope contains only hashed actions and verb endpoints.
    # It cannot bind the acted-on object, tool and observed state transition to
    # the public goal.  Keep Unknown until a domain verifier can prove this.
    return None,{"reason":"actor_visible_action_arguments_unverifiable"}

class _Base:
    def __init__(self,method,count_tokens=lambda x:len(x),memory_tokens=4000):
        self.method=method;self.count_tokens=count_tokens;self.memory_tokens=memory_tokens;self.units=[]
    def snapshot(self):return canonical([asdict(x) for x in self.units])
    def restore(self,wire):
        rows=json.loads(wire) if isinstance(wire,str) else wire
        self.units=[ScienceStrategy(**{**x,"endpoints":tuple(x["endpoints"]),"evidence_hashes":tuple(x["evidence_hashes"])}) for x in rows]
    def update(self,task,envelope,success=None):
        unit,audit=_form(task,envelope)
        if unit is None:return {"formation":0,"storage_added":0,"unknown":1,"reason":audit["reason"]}
        if any(x.id==unit.id for x in self.units):return {"formation":1,"storage_added":0}
        self.units.append(unit);return {"formation":1,"storage_added":1}

class ScienceWorldNoMemory(_Base):
    def __init__(self):super().__init__("No Memory")
    def retrieve(self,task):return "",{"retrieval":0,"compatible":0,"conflict":0,"unknown":0,"injection":0,"injection_tokens":0}
    def update(self,task,envelope,success=None):return {"formation":0,"storage_added":0}

class ScienceWorldBasicStrategyMemory(_Base):
    def __init__(self,count_tokens=lambda x:len(x),memory_tokens=4000):super().__init__("Basic Strategy Memory",count_tokens,memory_tokens)
    def retrieve(self,task):
        if not self.units:return "",{"retrieval":0,"compatible":0,"conflict":0,"unknown":0,"injection":0,"injection_tokens":0}
        unit=self.units[-1];tokens=self.count_tokens(unit.text)
        remember_memory(unit.text if tokens <= self.memory_tokens else "",
                        [unit.id] if tokens <= self.memory_tokens else [], [unit.id])
        if tokens>self.memory_tokens:return "",{"retrieval":1,"compatible":0,"conflict":0,"unknown":1,"injection":0,"injection_tokens":0}
        return unit.text,{"retrieval":1,"compatible":0,"conflict":0,"unknown":0,"injection":1,"injection_tokens":tokens}

class ScienceWorldCSEMMemory(_Base):
    def __init__(self,count_tokens=lambda x:len(x),memory_tokens=4000):super().__init__("CSEM Full",count_tokens,memory_tokens)
    def retrieve(self,task):
        current=parse_scienceworld_contract(task["task_name"],task["public_goal"])
        selected=[];audit={"retrieval":len(self.units),"compatible":0,"conflict":0,"unknown":0,"injection":0,"injection_tokens":0}
        for unit in self.units:
            if current.issues or unit.evidence_status!="source_supported":status="Unknown"
            elif unit.family!=current.family or unit.operation!=current.operation:status="Conflict"
            elif unit.applicability_goal and task.get('public_goal') != unit.applicability_goal:status="Unknown"
            else:status="Compatible"
            audit[status.lower()]+=1
            if status=="Compatible":selected.append(unit)
        used=0;render=[];packed_ids=[]
        for unit in selected:
            tokens=self.count_tokens(unit.text)
            if used + tokens <= self.memory_tokens:
                render.append(unit.text)
                packed_ids.append(unit.id)
                used += tokens
        audit["injection"]=len(render);audit["injection_tokens"]=used
        context = "\n".join(render)
        remember_memory(context, packed_ids, [unit.id for unit in self.units])
        return context,audit
