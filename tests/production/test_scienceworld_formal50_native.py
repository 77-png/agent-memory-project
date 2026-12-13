"""Native development-only smoke: no provider/network, no test variations."""
import json
from experiments.m6_memory_runner.alfworld_production_runner import ProviderUsage, RunnerLimits
from experiments.m6_memory_runner.scienceworld_native_binding import NativeScienceWorldFactory
from scienceworld_formal50.development_scheduler import run_native_development_subset

class Recorded:
    network=False
    def complete(self, **kwargs):
        assert 'look around' in kwargs['actions']
        return {'action':'look around','usage':ProviderUsage(20,2,0,0,.01)}

def test_three_methods_native_development_fixture(tmp_path):
    task={'task_id':'test-conductivity:457','task_name':'test-conductivity','split':'dev'}
    limits=RunnerLimits(1,512,1,3,3,.05,.30,.90,.3,.006,1.2)
    path=run_native_development_subset(task=task,output=tmp_path/'native',world_factory=NativeScienceWorldFactory(1),provider=Recorded(),limits=limits)
    rows=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]
    results=[x['result'] for x in rows if x['event']=='result']
    assert len(results)==3 and all(x['world_close'] for x in results)
    assert all(x['official_success'] is None for x in results)
    assert rows[-1]=={'event':'complete','runs':3}
