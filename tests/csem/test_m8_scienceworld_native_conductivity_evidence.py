import copy,hashlib,json
from pathlib import Path
from csem.evidence import Source
from csem.scienceworld_evidence_verifier import verify_observed_battery_connections

ROOT=Path(__file__).resolve().parents[2]
def load(task):
 path=ROOT/'artifacts/m8_scienceworld_phase8f_native'/('test-conductivity_'+str(task)+'.jsonl')
 rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
 return rows[0]['task_id'],rows[0]['goal'],rows
def verify(data):return verify_observed_battery_connections(*data)
def rehash(row,task):
 row['action_sha256']=hashlib.sha256(row['action'].encode()).hexdigest()
 row['observation_sha256']=hashlib.sha256(row['observation'].encode()).hexdigest()
 row['source_hash']=Source(row['source_id'],task,'public_observation',row['observation'],row['step']).digest()

def test_real_public_connection_observations_support_wiring_only():
 result=verify(load(457));assert result['status']=='Supported' and result['conductivity']=='Unknown'
 assert result['official_success']=='not_inferred' and set(result['evidence'])=={'anode','cathode'}

def test_missing_connection_remains_unknown():
 task,goal,rows=load(574);assert verify((task,goal,rows))['status']=='Unknown'

def test_tampered_evidence_is_unknown():
 task,goal,rows=load(457);rows=copy.deepcopy(rows);next(x for x in rows if x.get('step')==5)['source_hash']='0'*64
 assert verify((task,goal,rows))['status']=='Unknown'

def test_wrong_material_or_tool_is_contradicted():
 task,goal,original=load(457)
 for before,after in [('paper clip','plastic fork'),('battery','lamp')]:
  rows=copy.deepcopy(original);row=next(x for x in rows if x.get('event')=='step' and x['step']==5)
  row['action']=row['action'].replace(before,after);rehash(row,task)
  assert verify((task,goal,rows))['status']=='Contradicted'

def test_unrelated_observation_does_not_prove_connection():
 task,goal,rows=load(457);rows=copy.deepcopy(rows);row=next(x for x in rows if x.get('event')=='step' and x['step']==5)
 row['observation']='You see a lamp.';rehash(row,task)
 assert verify((task,goal,rows))['status']=='Unknown'

def test_order_and_missing_argument_rejected():
 task,goal,rows=load(457);rows=copy.deepcopy(rows);row=next(x for x in rows if x.get('event')=='step' and x['step']==5)
 row['step']=1;rehash(row,task)
 assert verify((task,goal,rows))['status']=='Contradicted'
 task,goal,rows=load(457);rows=copy.deepcopy(rows);row=next(x for x in rows if x.get('event')=='step' and x['step']==5)
 row['action']='connect';rehash(row,task)
 assert verify((task,goal,rows))['status'] in {'Contradicted','Unknown'}
