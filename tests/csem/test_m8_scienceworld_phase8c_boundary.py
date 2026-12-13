from dataclasses import replace
import pytest
from csem.benchmark import EnvelopeAction,EnvelopeEvidence,EpisodeEnvelope
from csem.evidence import Source
from csem.schema import SchemaError,digest
from csem.scienceworld_memory import ScienceWorldBasicStrategyMemory,ScienceWorldCSEMMemory

def fixture():
 goal=Source('goal','boil:15','public_task','Boil water.',0)
 obs=[Source('o1','boil:15','public_observation','The water is heating.',1),
      Source('o2','boil:15','public_observation','The water is boiling.',2)]
 evidence=tuple(EnvelopeEvidence.from_source(x,'actor-visible') for x in [goal]+obs)
 actions=tuple(EnvelopeAction(i,('apis.scienceworld.'+v,),'actor-action',digest(v),'attempt_only',True)
               for i,v in enumerate(('focus','activate'),1))
 return EpisodeEnvelope('csem-episode-envelope-v1','scienceworld','1.2.3','boil:15',goal.content,'goal',evidence,actions,(),evidence[1:],digest('r'),{})

@pytest.mark.parametrize('cls',[ScienceWorldBasicStrategyMemory,ScienceWorldCSEMMemory])
def test_official_success_variation_cannot_change_formation(cls):
 task={'task_id':'boil:15','task_name':'boil','public_goal':'Boil water.'};env=fixture()
 first=cls();second=cls()
 assert first.update(task,env,True)==second.update(task,env,False)
 assert first.snapshot()==second.snapshot()=='[]'
 assert first.update(task,env,True)['reason']=='actor_visible_action_arguments_unverifiable'

@pytest.mark.parametrize('cls',[ScienceWorldBasicStrategyMemory,ScienceWorldCSEMMemory])
def test_metadata_score_and_self_report_cannot_force_memory(cls):
 task={'task_id':'boil:15','task_name':'boil','public_goal':'Boil water.'};env=fixture()
 a=cls();b=cls();a.update(task,replace(env,metadata={'official_score':100,'self_report':'success'}),True)
 b.update(task,replace(env,metadata={'official_score':-100}),False)
 assert a.snapshot()==b.snapshot()=='[]'

def test_evidence_hash_integrity_is_still_enforced():
 ev=fixture().feedback[0]
 with pytest.raises(SchemaError,match='hash mismatch'):
  replace(ev,content='tampered')
