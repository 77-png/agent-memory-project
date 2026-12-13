import hashlib
import json
from pathlib import Path
import pytest
from csem.schema import SchemaError
from experiments.m6_memory_runner.alfworld_independent50_contract import METHODS
from experiments.m6_memory_runner.alfworld_independent50_execution import run_recorded
from experiments.m6_memory_runner.alfworld_formal_evaluation import FormalTaskSpec
from experiments.m6_memory_runner.alfworld_production_runner import TaskAccessPolicy
from experiments.m6_memory_runner.alfworld_dry_run import RecordedProvider,RecordedWorldFactory,offline_count_tokens


class FixturePolicy(TaskAccessPolicy):
    development_only=True
    def __init__(self): pass
    def validate(self, task):
        assert '/trial_synthetic/' in task.task_id
        return {'fixture':True}


def setup_fixture(tmp_path):
    tasks=[FormalTaskSpec(f'valid_seen/pick_clean_then_place_in_recep-Apple-None-Shelf-{i}/trial_synthetic/game.tw-pddl',
           'valid_seen','pick_clean_then_place_in_recep','alf_state_transform',f'{i:064x}','a'*64,'b'*64,0) for i in range(50)]
    rows=[dict(task_id=t.task_id,split=t.split,task_family=t.task_family,category=t.category,
               gamefile_sha256=t.gamefile_sha256,trajectory_sha256=t.trajectory_sha256,initial_state_sha256=t.initial_state_sha256) for t in tasks]
    data=tmp_path/'synthetic_tasks.json';data.write_text(json.dumps({'tasks':rows}),encoding='utf8')
    source=tmp_path/'fixture_source.py';source.write_text('pass\n')
    plan={'contract_version':'alfworld-independent50-v1','dataset_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
          'task_order':[t.task_id for t in tasks],'task_count':50,'methods':list(METHODS),'planned_executions':150,
          'seed':0,'execution_order':'method_major','memory_initialization':'independent_empty_store_per_method',
          'protocol':'sequential_online_prequential','actor_visible_formation_only':True,'no_future_task_access':True,
          'no_cross_method_sharing':True,'no_historical_memory_import':True,'automatic_retries':False,
          'limits':{'max_steps':64,'max_output_tokens':512,'calls_per_task':64,'calls_per_method':3200,'calls_experiment':9600,
                    'usd_per_task':0.05,'usd_per_method':2.5,'usd_experiment':7.5,
                    'input_usd_per_million':0.3,'cached_input_usd_per_million':0.006,'output_usd_per_million':1.2},
          'source_hashes':{'fixture_source.py':hashlib.sha256(source.read_bytes()).hexdigest()},
          'real_execution_authorized':False,'authorization':None,'model_id':'recorded-fixture','memory_injection_tokens':4000}
    worlds=RecordedWorldFactory();worlds.development_only=True
    return dict(plan=plan,dataset_path=data,dataset_sha256=plan['dataset_sha256'],repo_root=tmp_path,
                required_sources={'fixture_source.py'},tasks=tasks,policy=FixturePolicy(),provider=RecordedProvider(),
                worlds=worlds,count_tokens=offline_count_tokens,output=tmp_path/'output')


def test_full_recorded_chain_and_persistent_duplicate_refusal(tmp_path):
    args=setup_fixture(tmp_path);output=run_recorded(**args)
    rows=[json.loads(x) for x in (output/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
    events=[x['event'] for x in rows]
    assert events.count('task_finished')==events.count('world_lifecycle')==150
    assert events.count('empty_memory_bank')==3 and events.count('usage_settlement')>0
    assert events.count('memory_retrieval')==events.count('memory_formation')==150
    assert all(world.closed for _,world in args['worlds'].created)
    with pytest.raises(FileExistsError):run_recorded(**args)


def test_failure_persisted_world_closed_no_restart(tmp_path):
    args=setup_fixture(tmp_path);args['provider'].fail_at_call=1
    with pytest.raises(RuntimeError,match='integrity failure'):run_recorded(**args)
    rows=[json.loads(x) for x in (args['output']/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
    assert any(x['event']=='world_lifecycle' and x['payload']['closed'] for x in rows)
    assert rows[-1]['event']=='failure' and not rows[-1]['payload']['automatic_retry']
    with pytest.raises(FileExistsError):run_recorded(**args)


def test_rejects_network_provider_before_output_claim(tmp_path):
    args=setup_fixture(tmp_path);args['provider'].network=True
    with pytest.raises(SchemaError):run_recorded(**args)
    assert not args['output'].exists()
