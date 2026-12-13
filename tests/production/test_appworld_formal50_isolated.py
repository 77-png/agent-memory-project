import hashlib, json
import pytest
from appworld_formal50.contract import METHODS, validate_contract
from appworld_formal50.transport import AuditedTransport, UnknownSettlement
from appworld_formal50.development import run_development

def test_50_contract_order_budget_and_identity(tmp_path):
    tasks=[{'task_id':str(i),'semantic_category':'information_oriented'} for i in range(50)]
    path=tmp_path/'tasks.json';path.write_text(json.dumps({'tasks':tasks}))
    plan={'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'task_ids':[str(i) for i in range(50)],
          'methods':METHODS,'seed':0,'task_executions':200,'initial_memory_policy':'independent_empty_per_method',
          'automatic_retry':False,'per_task_usd':.05,'per_method_usd':2.5,'experiment_total_usd':10.0}
    assert len(validate_contract(plan,path))==50
    plan['task_ids']=plan['task_ids'][::-1]
    with pytest.raises(ValueError,match='order'):validate_contract(plan,path)

@pytest.mark.parametrize('role',['actor','judge','extractor'])
def test_unknown_cost_is_durable_and_no_retry(tmp_path,role):
    calls=[]
    def broken(**kwargs):calls.append(1);raise TimeoutError('do not persist secret')
    path=tmp_path/'usage.jsonl';wrapped=AuditedTransport(broken,path,lambda:{'role':role,'task_id':'fixture'})
    with pytest.raises(UnknownSettlement):wrapped(messages=[])
    with pytest.raises(UnknownSettlement):wrapped(messages=[])
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    assert len(calls)==1 and rows[-1]['cost_usd'] is None and rows[-1]['event']=='unknown_settlement'
    assert 'secret' not in path.read_text()

def test_missing_usage_stops_and_success_preserves_usage(tmp_path):
    p=tmp_path/'usage.jsonl';t=AuditedTransport(lambda **k:{'id':'fixture','usage':{'prompt_tokens':3,'completion_tokens':1}},p,lambda:{'role':'actor'})
    assert t()['id']=='fixture'
    bad=AuditedTransport(lambda **k:{'id':'x'},p,lambda:{'role':'judge'})
    with pytest.raises(UnknownSettlement):bad()

def test_synthetic_200_runs_order_empty_stores_and_duplicate_denial(tmp_path):
    ids=[f'fixture-{i:02}' for i in range(50)]
    path=tmp_path/'tasks.json';path.write_text(json.dumps({'tasks':[{'task_id':i,'semantic_category':'information_oriented'} for i in ids]}))
    plan={'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'task_ids':ids,'methods':METHODS,'seed':0,
          'task_executions':200,'initial_memory_policy':'independent_empty_per_method','automatic_retry':False,
          'per_task_usd':.05,'per_method_usd':2.5,'experiment_total_usd':10.0}
    class Runner:
        def memory_snapshot(self):return '[]'
        def run_task(self,task):return {'official_success':None}
    class Factory:
        network=False
        def __call__(self,method):return Runner()
    output=tmp_path/'output';journal=run_development(plan=plan,dataset_path=path,output=output,runner_factory=Factory())
    rows=[json.loads(x) for x in journal.read_text().splitlines()]
    starts=[(x['method'],x['task_id']) for x in rows if x['event']=='task_started']
    assert starts==[(m,i) for m in METHODS for i in ids]
    assert len([x for x in rows if x['event']=='initial_memory'])==4 and rows[-1]['executions']==200
    with pytest.raises(FileExistsError):run_development(plan=plan,dataset_path=path,output=output,runner_factory=Factory())
