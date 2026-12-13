import copy
import json
from pathlib import Path
import pytest
from csem.benchmark import EnvelopeAction,EnvelopeEvidence,EpisodeEnvelope
from csem.evidence import Source
from csem.schema import digest
from csem.scienceworld_evidence_verifier import verify_public_conductivity_procedure
from csem.scienceworld_memory import ScienceWorldBasicStrategyMemory,ScienceWorldCSEMMemory

ROOT=Path(__file__).resolve().parents[2]


def native_envelope(name):
    rows=[json.loads(x) for x in (ROOT/'artifacts'/name/'conductivity_457_public.jsonl').read_text(encoding='utf8').splitlines()]
    task_id=rows[0]['task_id'];goal=rows[0]['goal'];src=Source('goal',task_id,'public_task',goal,0)
    evidence=[EnvelopeEvidence.from_source(src,'reset')];actions=[];public=[]
    for row in rows:
        if row['event']!='step':continue
        step=row['step'];act=row['action'];source=Source('obs'+str(step),task_id,'public_observation',row['observation'],step)
        ev=EnvelopeEvidence.from_source(source,'step');evidence.append(ev)
        actions.append(EnvelopeAction(step,('apis.scienceworld.'+act.split()[0],),'step',digest(act),'attempt_only',True))
        public.append({'step':step,'action':act,'action_sha256':digest(act),'observation_source_id':ev.source_id,
                       'observation_sha256':ev.source_hash,'admissible_before_execution':row['admissible']})
    env=EpisodeEnvelope('csem-episode-envelope-v1','scienceworld','1.2.3',task_id,goal,'goal',tuple(evidence),
         tuple(actions),(),tuple(evidence[1:]),digest('native-public-fixture'),{'executed_public_actions':public})
    return {'task_id':task_id,'task_name':'test-conductivity','public_goal':goal},env


@pytest.mark.parametrize('name,state',[('m8_scienceworld_phase8i_native_reverse','on'),('m8_scienceworld_phase8i_native_plastic','off')])
def test_native_evidence_forms_in_both_methods(name,state):
    task,env=native_envelope(name); result=verify_public_conductivity_procedure(env)
    assert result['status']=='Supported' and result['observed_state']==state and result['property_claim']=='not_inferred'
    for cls in (ScienceWorldBasicStrategyMemory,ScienceWorldCSEMMemory):
        mem=cls(); assert mem.update(task,env,False)=={'formation':1,'storage_added':1}
        restored=cls();restored.restore(mem.snapshot())
        context,audit=restored.retrieve(task)
        assert audit['injection']==1 and 'do not assume a material property' in context
        if cls is ScienceWorldCSEMMemory:
            other={**task,'public_goal':task['public_goal'].replace(result['material'],'different object')}
            assert restored.retrieve(other)[1]['unknown']==1


def test_tampering_and_missing_action_fail_closed():
    task,env=native_envelope('m8_scienceworld_phase8i_native_reverse')
    public=env.metadata['executed_public_actions']; old=copy.deepcopy(public)
    public[-1]['action']='look at orange light bulb'
    assert verify_public_conductivity_procedure(env)['status']=='Unknown'
    public[:]=old
    public[:]=[x for x in public if x['action']!='disconnect battery']
    assert verify_public_conductivity_procedure(env)['status']=='Unknown'


def test_snapshot_text_and_applicability_cannot_be_tampered():
    task,env=native_envelope('m8_scienceworld_phase8i_native_reverse')
    mem=ScienceWorldCSEMMemory();mem.update(task,env)
    rows=json.loads(mem.snapshot());rows[0]['text']='Claim every object conducts.'
    with pytest.raises(Exception):mem.restore(json.dumps(rows))
