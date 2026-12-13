"""Focused synthetic scale and one-attempt checks; no benchmark outcomes."""
import json
import pytest
from experiments.m6_memory_runner.alfworld_production_runner import ProviderUsage, RunnerLimits
from scienceworld_formal50.development_scheduler import run_development, METHODS

class World:
    def __init__(self): self.closed=False
    def reset(self): return 'lab', {'taskDesc':'public fixture goal','score':0}
    def taskdescription(self): return 'public fixture goal'
    def get_valid_action_object_combinations(self): return ['look around']
    def step(self, action): return 'visible result', 0, True, {'score':100,'valid':True,'moves':1}
    def close(self): self.closed=True

class Factory:
    development_only=True
    def __init__(self):self.worlds=[]
    def __call__(self,*args):
        w=World();self.worlds.append(w);return w

class Provider:
    network=False
    def __init__(self):self.calls=0
    def complete(self, **kwargs):
        self.calls+=1
        return {'action':'look around','usage':ProviderUsage(20,2,0,0,.01)}

def test_150_synthetic_order_isolation_usage_close_and_no_replay(tmp_path):
    tasks=[{'task_id':f'synthetic:{i}','task_name':'synthetic','split':'synthetic_development'} for i in range(50)]
    limits=RunnerLimits(2,512,2,100,300,.05,2.5,7.5,.3,.006,1.2)
    worlds=Factory(); provider=Provider(); output=tmp_path/'claim'
    path=run_development(tasks=tasks,output=output,world_factory=worlds,provider=provider,limits=limits)
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    starts=[x for x in rows if x['event']=='start']
    assert [(x['method'],x['task_id']) for x in starts]==[(m,t['task_id']) for m in METHODS for t in tasks]
    assert len([x for x in rows if x['event']=='settlement']) == 150
    assert len(worlds.worlds)==150 and all(x.closed for x in worlds.worlds)
    assert len([x for x in rows if x['event']=='initial_memory' and x['snapshot']=='[]'])==3
    assert rows[-1]=={'event':'complete','runs':150}
    with pytest.raises(FileExistsError): run_development(tasks=tasks,output=output,world_factory=worlds,provider=provider,limits=limits)
    assert provider.calls==150
