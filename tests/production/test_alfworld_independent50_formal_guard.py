import json
import runpy
import threading
from pathlib import Path
import pytest
from csem.schema import SchemaError
from experiments.m6_memory_runner.alfworld_independent50_execution import run_formal
from experiments.m6_memory_runner import alfworld_independent50_execution as module
from experiments.m6_memory_runner.alfworld_production_runner import prompt_sha256


fixture=runpy.run_path(str(Path(__file__).with_name('test_alfworld_independent50_execution.py')))['setup_fixture']

@pytest.fixture(autouse=True)
def fixture_terminal(monkeypatch):
    monkeypatch.setattr(module.sys.stdin,'isatty',lambda:True)
    monkeypatch.setattr(module.sys.stdout,'isatty',lambda:True)


def args_for(tmp_path):
    a=fixture(tmp_path);plan=a['plan'];plan.update(status='READY_TO_REQUEST_AUTHORIZATION',
        prompt_sha256=prompt_sha256(),model_id='deepseek-flash',result_directory=str(tmp_path/'formal_output'))
    environment=Path(__file__).resolve().parents[2]/'artifacts/m8_independent50_production_integration/native_formal_runtime_evidence_v2.json'
    import hashlib
    plan['runtime_evidence']={'path':str(environment),'sha256':hashlib.sha256(environment.read_bytes()).hexdigest()}
    plan['cache_revision']='2.1.1'
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan),encoding='utf8')
    class Worlds:
        def __call__(self,*a):raise AssertionError('Native World must not start')
        def resolve_task_files(self,t):return None
    return dict(plan_path=path,expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),dataset_path=a['dataset_path'],
        repo_root=tmp_path,required_sources=a['required_sources'],worlds=Worlds(),count_tokens=lambda _:1,
        provider_factory=lambda _:(_ for _ in ()).throw(RuntimeError('synthetic provider failure')),
        manual_confirmation=lambda _:False)


def test_paid_path_can_be_locked(tmp_path,monkeypatch):
    monkeypatch.setattr(module,'FORMAL_PAID_EXECUTION_ENABLED',False)
    args=args_for(tmp_path)
    with pytest.raises(SchemaError,match='not ready'):run_formal(**args)
    assert not Path(str(args['plan_path'])+'.single_attempt').exists()


def test_declined_and_manifest_mismatch_do_not_consume(tmp_path,monkeypatch):
    monkeypatch.setattr(module,'FORMAL_PAID_EXECUTION_ENABLED',True)
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-fixture-not-a-real-key')
    args=args_for(tmp_path)
    with pytest.raises(SchemaError,match='approval'):run_formal(**args)
    assert not Path(str(args['plan_path'])+'.single_attempt').exists()
    args['expected_sha256']='0'*64
    with pytest.raises(SchemaError,match='hash'):run_formal(**args)
    assert not Path(str(args['plan_path'])+'.single_attempt').exists()


def test_concurrent_attempt_and_failure_cannot_retry(tmp_path,monkeypatch):
    monkeypatch.setattr(module,'FORMAL_PAID_EXECUTION_ENABLED',True)
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-fixture-not-a-real-key')
    args=args_for(tmp_path);barrier=threading.Barrier(2);results=[]
    def confirm(_):barrier.wait();return True
    args['manual_confirmation']=confirm
    def call():
        try:run_formal(**args)
        except BaseException as e:results.append(type(e).__name__)
    threads=[threading.Thread(target=call) for _ in range(2)]
    for t in threads:t.start()
    for t in threads:t.join(10)
    assert not any(t.is_alive() for t in threads)
    assert sorted(results)==['FileExistsError','RuntimeError']
    assert Path(str(args['plan_path'])+'.single_attempt').is_file()
    assert (tmp_path/'formal_output'/'evidence.jsonl').is_file()
    args['manual_confirmation']=lambda _:True
    with pytest.raises(SchemaError,match='occupied'):run_formal(**args)


def test_native_development_world_cleanup_on_transport_failure(tmp_path,monkeypatch):
    """No formal task is initialized; all synthetic identities map to one dev task."""
    import os
    monkeypatch.setattr(module,'FORMAL_PAID_EXECUTION_ENABLED',True)
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-fixture-not-a-real-key')
    if os.name=='nt':pytest.skip('requires target WSL native development environment')
    from experiments.m6_memory_runner.alfworld_native_binding import NativeALFWorldFactory
    from experiments.m6_memory_runner.alfworld_production_runner import TaskAccessPolicy,TaskSpec
    root=Path(__file__).resolve().parents[2]
    development=json.loads((root/'configs/alfworld_paid_smoke_pre_authorization_v5.json').read_text())
    task=TaskSpec(**development['tasks'][0])
    policy=TaskAccessPolicy(root/'configs/alfworld_held_out_freeze_v1.json',root/'artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json')
    policy.validate(task)
    native=NativeALFWorldFactory(Path.home()/'.cache/alfworld/json_2.1.1',64,'2.1.1')
    class DevelopmentOnlyWorld:
        @property
        def sessions(self):return native.sessions
        def resolve_task_files(self,synthetic):return native.resolve_task_files(task)
        def __call__(self,synthetic):return native(task)
    args=args_for(tmp_path);args['worlds']=DevelopmentOnlyWorld()
    args['manual_confirmation']=lambda _:True
    args['provider_factory']=lambda _:lambda **kwargs:(_ for _ in ()).throw(RuntimeError('recorded offline failure'))
    with pytest.raises(SchemaError,match='integrity failure'):run_formal(**args)
    assert len(native.sessions)==1 and native.sessions[0].closed
    rows=[json.loads(x) for x in (tmp_path/'formal_output'/'evidence.jsonl').read_text().splitlines()]
    assert any(x['event']=='world_lifecycle' and x['payload']['closed'] for x in rows)
    assert rows[-1]['event']=='failure'


def test_full_formal_entry_150_synthetic_tasks(tmp_path,monkeypatch):
    """Full contract and entry, synthetic Worlds and transport only."""
    monkeypatch.setattr(module,'FORMAL_PAID_EXECUTION_ENABLED',True)
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-fixture-not-a-real-key')
    from experiments.m6_memory_runner.alfworld_dry_run import RecordedNativeWorld
    from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession
    class Worlds:
        def __init__(self):self.sessions=[]
        def resolve_task_files(self,task):return None
        def __call__(self,task):
            assert '/trial_synthetic/' in task.task_id
            s=ActorWorldSession(RecordedNativeWorld('clean some apple and put it in shelf.',('look',)))
            self.sessions.append(s);return s
    def factory(_):
        def transport(**request):
            return {'id':'offline','choices':[{'finish_reason':'stop','message':{'content':'Thought: fixture\nAction: look'}}],
             'usage':{'prompt_tokens':10,'completion_tokens':3,'prompt_cache_hit_tokens':0,'prompt_cache_miss_tokens':10,'total_tokens':13}}
        return transport
    args=args_for(tmp_path);args.update(worlds=Worlds(),provider_factory=factory,manual_confirmation=lambda _:True)
    output=run_formal(**args)
    rows=[json.loads(x) for x in (output/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
    from collections import Counter
    c=Counter(x['event'] for x in rows)
    assert c['task_finished']==c['official_evaluation']==c['world_lifecycle']==150
    assert c['usage_settlement']==150 and c['memory_retrieval']==c['memory_formation']==150
    assert all('held_out_manifest_sha256' not in x['payload']['provenance'] and
        x['payload']['provenance']['independent_dataset_sha256']==json.loads(args['plan_path'].read_text())['dataset_sha256']
        for x in rows if x['event']=='task_finished')
    assert rows[-1]['event']=='execution_complete' and rows[-1]['payload']['scope']=='full_formal'
    assert all(x.closed for x in args['worlds'].sessions)
    with pytest.raises(SchemaError,match='occupied'):run_formal(**args)


def test_formal_entry_native_recorded_success_subset(tmp_path,monkeypatch):
    import os
    if os.name=='nt':pytest.skip('requires target WSL native development environment')
    monkeypatch.setattr(module,'FORMAL_PAID_EXECUTION_ENABLED',True)
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-fixture-not-a-real-key')
    from experiments.m6_memory_runner.alfworld_native_binding import NativeALFWorldFactory
    from experiments.m6_memory_runner.alfworld_production_runner import TaskAccessPolicy,TaskSpec
    root=Path(__file__).resolve().parents[2]
    plan=json.loads((root/'configs/alfworld_paid_smoke_pre_authorization_v5.json').read_text())
    task=TaskSpec(**plan['tasks'][0]);TaskAccessPolicy(root/'configs/alfworld_held_out_freeze_v1.json',
        root/'artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json').validate(task)
    native=NativeALFWorldFactory(Path.home()/'.cache/alfworld/json_2.1.1',64,'2.1.1')
    class DevWorld:
        development_only=True
        @property
        def sessions(self):return native.sessions
        def resolve_task_files(self,synthetic):return native.resolve_task_files(task)
        def __call__(self,synthetic):return native(task)
    requests=[]
    def factory(_):
        def transport(**kwargs):
            prompt=kwargs['messages'][0]['content'];block=prompt.split('Available actions:\n',1)[1].split('\n\nChoose exactly',1)[0]
            action=next(line[2:] for line in block.splitlines() if line.startswith('- '))
            requests.append(action)
            return {'id':'offline-fixture','choices':[{'finish_reason':'stop','message':{'content':'Thought: recorded\nAction: '+action}}],
                'usage':{'prompt_tokens':10,'completion_tokens':3,'prompt_cache_hit_tokens':0,'prompt_cache_miss_tokens':10,'total_tokens':13}}
        return transport
    factory.network=False
    args=args_for(tmp_path);args.update(worlds=DevWorld(),manual_confirmation=lambda _:True,
                                        provider_factory=factory,development_fixture_limit=1)
    output=run_formal(**args)
    rows=[json.loads(x) for x in (output/'evidence.jsonl').read_text(encoding='utf8').splitlines()]
    events=[x['event'] for x in rows]
    assert events.count('task_finished')==events.count('world_lifecycle')==events.count('official_evaluation')==3
    assert events.count('usage_settlement')==len(requests)>0
    assert events.count('memory_formation')==events.count('memory_retrieval')==3
    assert rows[-1]['event']=='execution_complete' and rows[-1]['payload']['scope']=='development_fixture'
    assert all(session.closed for session in native.sessions)
    with pytest.raises(SchemaError,match='occupied'):run_formal(**args)
