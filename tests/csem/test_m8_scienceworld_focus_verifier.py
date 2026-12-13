from dataclasses import replace
import pytest
from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
from csem.scienceworld_evidence_verifier import verify_public_focus

class World:
 def reset(self):return 'room',{'taskDesc':'Focus on the copper wire.'}
 def get_valid_action_object_combinations(self):return ['focus on copper wire','focus on plastic fork']
 def step(self,action):return 'You focus on copper wire.',0,False,{'score':0}
 def close(self):pass

def make():
 adapter=ScienceWorldBenchmarkAdapter(lambda *_:World(),seed=0);handle=adapter.open_task('test-conductivity:1',0,'test')
 adapter.reset(handle);adapter.step(handle,'focus on copper wire');env=adapter.to_episode_envelope(handle);adapter.close(handle);return env

def test_supported_focus_is_local_evidence_not_task_success():
 e=make();v=verify_public_focus(e,'copper wire');assert v['status']=='Supported' and v['reason']=='public_focus_confirmed'
 assert e.metadata['executed_public_actions'][0]['action']=='focus on copper wire'

def test_wrong_target_and_missing_goal_are_not_supported():
 e=make();assert verify_public_focus(e,'plastic fork')['status']=='Unknown'
 row={**e.metadata['executed_public_actions'][0],'action':'focus on plastic fork'}
 assert verify_public_focus(replace(e,metadata={'executed_public_actions':[row]}),'copper wire')['status']=='Unknown'

def test_tampered_reference_and_self_report_do_not_validate():
 e=make();row={**e.metadata['executed_public_actions'][0],'observation_source_id':'forged'}
 assert verify_public_focus(replace(e,metadata={'executed_public_actions':[row],'official_success':True}),'copper wire')['status']=='Unknown'

def test_missing_actions_are_unknown():
 assert verify_public_focus(replace(make(),metadata={}),'copper wire')['status']=='Unknown'
