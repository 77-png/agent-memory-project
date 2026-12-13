import copy
import hashlib
import json
import pytest
from csem.schema import SchemaError
from experiments.m6_memory_runner.alfworld_independent50_contract import (METHODS, OrderedExecutionGuard, validate_contract, verify_approval_bytes)


@pytest.fixture
def contract(tmp_path):
    src=tmp_path/'source.py'; src.write_text('pass\n')
    tasks=[{'task_id':f'task-{i}', 'category':'alf_state_transform','split':'valid_seen',
            'gamefile_sha256':f'{i:064x}','trajectory_sha256':'a'*64,'initial_state_sha256':'b'*64} for i in range(50)]
    plan={'contract_version':'alfworld-independent50-v1','dataset_sha256':'c'*64,
          'task_order':[x['task_id'] for x in tasks], 'task_count':50, 'methods':list(METHODS),
          'planned_executions':150,'seed':0,'execution_order':'method_major',
          'memory_initialization':'independent_empty_store_per_method','protocol':'sequential_online_prequential',
          'actor_visible_formation_only':True,'no_future_task_access':True,'no_cross_method_sharing':True,
          'no_historical_memory_import':True,'automatic_retries':False,
          'limits':{'max_steps':64,'max_output_tokens':512,'calls_per_task':64,'calls_per_method':3200,'calls_experiment':9600,
                    'usd_per_task':'0.05','usd_per_method':'2.50','usd_experiment':'7.50'},
          'source_hashes':{'source.py':hashlib.sha256(src.read_bytes()).hexdigest()},
          'real_execution_authorized':False,'authorization':None}
    plan['limits'].update(input_usd_per_million='0.3',cached_input_usd_per_million='0.006',output_usd_per_million='1.2')
    return plan,{'tasks':tasks},tmp_path


def check(c):
    plan,data,root=c
    dataset=root/'dataset.json'
    dataset.write_text(json.dumps(data), encoding='utf-8')
    actual=hashlib.sha256(dataset.read_bytes()).hexdigest()
    if plan['dataset_sha256']=='c'*64:
        plan['dataset_sha256']=actual
    return validate_contract(plan,dataset,dataset_sha256=actual,repo_root=root,required_sources={'source.py'})


def test_valid_contract(contract):
    assert len(check(contract)) == 50


@pytest.mark.parametrize('mutation', ['count','identity','order','method','source','budget','memory','retry','dataset','alias'])
def test_invalid_contract_fails_closed(contract, mutation):
    plan,data,root=copy.deepcopy(contract)
    if mutation=='count': data['tasks'].pop()
    if mutation=='identity': data['tasks'][0]['task_id']='different'
    if mutation=='order': plan['task_order'].reverse()
    if mutation=='method': plan['methods'].reverse()
    if mutation=='source': plan['source_hashes']['source.py']='0'*64
    if mutation=='budget': plan['limits']['usd_experiment']='15.00'
    if mutation=='memory': plan['no_cross_method_sharing']=False
    if mutation=='retry': plan['automatic_retries']=True
    if mutation=='dataset': plan['dataset_sha256']='d'*64
    if mutation=='alias': data['tasks'][0]['gamefile_sha256']=data['tasks'][1]['gamefile_sha256']
    with pytest.raises(SchemaError): check((plan,data,root))


def test_order_and_duplicate_guard(contract):
    guard=OrderedExecutionGuard(check(contract))
    guard.claim_next(METHODS[0], 'task-0')
    with pytest.raises(SchemaError): guard.claim_next(METHODS[0], 'task-0')
    with pytest.raises(SchemaError): guard.claim_next(METHODS[1], 'task-1')
    guard.claim_next(METHODS[0], 'task-1')


def test_approval_requires_exact_bytes_and_scope():
    raw=('中文 `批准` '+'f'*64+' $0.05 $2.50 $7.50').encode()
    sha=hashlib.sha256(raw).hexdigest()
    assert verify_approval_bytes(raw,expected_approval_sha256=sha,candidate_sha256='f'*64)
    with pytest.raises(SchemaError): verify_approval_bytes(raw+b' ',expected_approval_sha256=sha,candidate_sha256='f'*64)
    with pytest.raises(SchemaError): verify_approval_bytes(raw,expected_approval_sha256=sha,candidate_sha256='e'*64)
