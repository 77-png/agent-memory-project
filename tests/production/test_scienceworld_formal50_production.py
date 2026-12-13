import hashlib,json
import pytest
from pathlib import Path
from experiments.m6_memory_runner.alfworld_production_runner import ProviderUsage
from experiments.m6_memory_runner.scienceworld_deepseek import prompt_sha256
from scienceworld_formal50.production import METHODS,run

def fixture(tmp_path):
    tasks=[{'task_id':f'synthetic:{i}','task_name':'synthetic','split':'synthetic_development'} for i in range(50)]
    def put(name,value):
        p=tmp_path/name;p.write_text(json.dumps(value),encoding='utf8');return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    candidate=put('candidate.json',{'task_ids':[t['task_id'] for t in tasks]})
    bindings={x:put(x+'.json',{}) for x in ('exposure_ledger','bounded_runtime_inventory','environment_identity','environment_lock')}
    plan={'schema_version':'scienceworld-formal50-v1','status':'READY_TO_REQUEST_AUTHORIZATION','real_execution_authorized':False,'authorization':None,
          'methods':list(METHODS),'seed':0,'task_executions':150,'tasks':tasks,'candidate_manifest':candidate,**bindings,
          'memory_initialization':'independent_empty','automatic_retries':False,'result_directory':str(tmp_path/'output'),
          'prompt_sha256':prompt_sha256(),'source_hashes':{str(Path(__file__).resolve()):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
          'limits':{'max_steps':40,'max_output_tokens':512,'calls_per_task':40,'calls_per_method':2000,'calls_experiment':6000,
             'usd_per_task':.5,'usd_per_method':25.,'usd_experiment':75.,'input_usd_per_million':.3,
             'cached_input_usd_per_million':.006,'output_usd_per_million':1.2},'model_id':'recorded','context_tokens':1000000,'memory_injection_tokens':4000}
    p=tmp_path/'manifest.json';p.write_text(json.dumps(plan));return p,hashlib.sha256(p.read_bytes()).hexdigest()

class World:
    def __init__(self):self.closed=False
    def reset(self):return 'lab',{'taskDesc':'fixture goal','score':0}
    def taskdescription(self):return 'fixture goal'
    def get_valid_action_object_combinations(self):return ['look around']
    def step(self,action):return 'observed',0,True,{'score':100,'moves':1}
    def close(self):self.closed=True
class Factory:
    development_only=True
    def __init__(self):self.worlds=[]
    def __call__(self,*args):w=World();self.worlds.append(w);return w
class ProviderFactory:
    network=False
    def __init__(self,fail=False):self.fail=fail;self.created=0
    def __call__(self,plan):
        self.created+=1;owner=self
        class Provider:
            def complete(self,**kwargs):
                if owner.fail:raise TimeoutError('fixture')
                return {'action':'look around','usage':ProviderUsage(20,2,0,0,.01)}
        return Provider()

def test_entry_150_runs_and_atomic_replay_denial(tmp_path):
    p,h=fixture(tmp_path);factory=Factory();provider=ProviderFactory()
    kwargs=dict(confirm=lambda p:True,provider_factory=provider,world_factory=factory,token_counter=lambda s:len(s),environment_check=lambda p:None,development=True)
    out=run(str(p),h,**kwargs);results=[json.loads(x) for x in (out/'results.jsonl').read_text().splitlines()]
    assert len(results)==150 and len(factory.worlds)==150 and all(w.closed for w in factory.worlds)
    assert [x['method'] for x in results]==[m for m in METHODS for _ in range(50)]
    with pytest.raises(Exception):run(str(p),h,**kwargs)
    assert provider.created==1

def test_precheck_failures_do_not_consume_and_unknown_stops(tmp_path):
    p,h=fixture(tmp_path);factory=Factory();provider=ProviderFactory(True)
    kwargs=dict(confirm=lambda p:False,provider_factory=provider,world_factory=factory,token_counter=lambda s:len(s),environment_check=lambda p:None,development=True)
    with pytest.raises(Exception):run(str(p),h,**kwargs)
    assert not Path(str(p)+'.single_attempt').exists() and provider.created==0
    kwargs['environment_check']=lambda p:(_ for _ in ()).throw(ValueError('environment mismatch'))
    with pytest.raises(ValueError):run(str(p),h,**kwargs)
    assert not Path(str(p)+'.single_attempt').exists() and provider.created==0
    kwargs.update(confirm=lambda p:True,environment_check=lambda p:None)
    with pytest.raises(Exception):run(str(p),h,**kwargs)
    result=json.loads((tmp_path/'output/results.jsonl').read_text().splitlines()[0])
    assert result['usage_uncertain'] and result['api_cost_usd'] is None and result['world_close']
    assert len(factory.worlds)==1 and factory.worlds[0].closed

def test_same_entry_native_three_method_development_fixture(tmp_path):
    from experiments.m6_memory_runner.scienceworld_native_binding import NativeScienceWorldFactory
    p,h=fixture(tmp_path)
    class NativeFactory:
        development_only=True
        def __init__(self):self.native=NativeScienceWorldFactory(40)
        def __call__(self,*args):return self.native(*args)
    factory=NativeFactory()
    class InvalidRecorded:
        network=False
        def __call__(self,plan):
            class Provider:
                def complete(self,**kwargs):return {'action':'not an admissible action','usage':ProviderUsage(20,2,0,0,.01)}
            return Provider()
    provider=InvalidRecorded()
    out=run(str(p),h,confirm=lambda phrase:True,provider_factory=provider,world_factory=factory,
        token_counter=lambda s:len(s),environment_check=lambda p:None,development=True,
        development_task={'task_id':'test-conductivity:457','task_name':'test-conductivity','split':'dev'})
    rows=[json.loads(x) for x in (out/'results.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(rows)==3 and [x['method'] for x in rows]==list(METHODS)
    assert all(x['world_close'] for x in rows)

def test_parallel_start_at_most_one_attempt(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    p,h=fixture(tmp_path);barrier=Barrier(2);provider=ProviderFactory();factory=Factory()
    def attempt():
        try:
            return run(str(p),h,confirm=lambda phrase:(barrier.wait(timeout=10) is not None),
                provider_factory=provider,world_factory=factory,token_counter=lambda s:len(s),environment_check=lambda p:None,development=True)
        except Exception:return None
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(lambda _:attempt(),range(2)))
    assert sum(x is not None for x in results)==1 and provider.created==1
