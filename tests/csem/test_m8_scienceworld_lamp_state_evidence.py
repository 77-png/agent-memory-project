import copy
import hashlib
import json
from pathlib import Path
from csem.evidence import Source
from csem.scienceworld_evidence_verifier import verify_observed_lamp_state

ROOT=Path(__file__).resolve().parents[2]


def fixture():
    path=ROOT/'artifacts/m8_scienceworld_phase8g_native_v2/test-conductivity_457.jsonl'
    rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    return rows[0]['task_id'],rows[0]['goal'],rows


def rehash(row, task):
    row['action_sha256']=hashlib.sha256(row['action'].encode()).hexdigest()
    row['observation_sha256']=hashlib.sha256(row['observation'].encode()).hexdigest()
    row['source_hash']=Source(row['source_id'],task,'public_observation',row['observation'],row['step']).digest()


def test_real_lamp_observation_is_not_property_or_strategy():
    result=verify_observed_lamp_state(*fixture())
    assert result['status']=='Supported' and result['lamp_state']=='off'
    assert result['material']=='paper clip' and result['apparatus']=='green light bulb'
    assert result['conductivity']==result['strategy']=='Unknown'
    assert result['official_success']=='not_inferred' and len(result['evidence'])==5


def test_missing_response_wrong_material_and_apparatus_are_unknown():
    task,goal,rows=fixture()
    for mutation in ('missing','material','apparatus'):
        changed=copy.deepcopy(rows)
        row=next(r for r in changed if r.get('action')=='look at green light bulb')
        if mutation=='missing': row['observation']='You see a bulb.'
        if mutation=='material': goal2=goal.replace('paper clip','plastic fork')
        else: goal2=goal
        if mutation=='apparatus': row['action']='look at orange light bulb'
        rehash(row,task)
        assert verify_observed_lamp_state(task,goal2,changed)['status']=='Unknown'


def test_missing_operation_tampering_and_order_fail_closed():
    task,goal,rows=fixture()
    changed=[x for x in copy.deepcopy(rows) if x.get('action')!='connect battery cathode to paper clip']
    assert verify_observed_lamp_state(task,goal,changed)['status']=='Unknown'
    changed=copy.deepcopy(rows); row=next(x for x in changed if x.get('action')=='look at green light bulb');row['source_hash']='0'*64
    assert verify_observed_lamp_state(task,goal,changed)['status']=='Unknown'
    changed=copy.deepcopy(rows);row=next(x for x in changed if x.get('action')=='connect battery cathode to paper clip');row['step']=1;rehash(row,task)
    assert verify_observed_lamp_state(task,goal,changed)['status']=='Contradicted'


def test_evaluator_fields_do_not_change_decision():
    task,goal,rows=fixture(); before=verify_observed_lamp_state(task,goal,rows)
    for row in rows: row.update({'official_success':True,'score':100,'reward':100})
    assert verify_observed_lamp_state(task,goal,rows)==before
