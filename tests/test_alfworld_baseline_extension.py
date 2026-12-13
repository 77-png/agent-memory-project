import pytest
from alfworld_baseline_extension.memory import TrajectoryMemory,ReasoningBankALFWorld
from baselines.reasoningbank.adapter import ReasoningBankAdapter
from baselines.reasoningbank.schema import ProxyJudgment,MemoryItem

class Judge:
 def judge(self,*a):return ProxyJudgment('success','visible progress')
class Extractor:
 def extract(self,*a):return (MemoryItem('title','when','content'),)
class Embed:
 model_id='fixture'
 def embed(self,*a):return (1.0,0.0)

def test_trajectory_online_isolated_complete_and_rejects_hidden():
 m=TrajectoryMemory(len,1000);assert m.retrieve('clean bowl')[0]==''
 m.update('a','clean bowl',({'action':'look','observation':'bowl'},))
 assert m.retrieve('clean bowl')[1]['source_task_id']=='a'
 with pytest.raises(ValueError):m.update('a','clean bowl',({'action':'look'},))
 with pytest.raises(ValueError):m.update('b','x',({'official_success':True},))
 assert TrajectoryMemory(len,1).retrieve('x')[1]['injection']==0

def test_reasoningbank_reuse_and_evaluator_exclusion():
 m=ReasoningBankALFWorld(ReasoningBankAdapter('test',Judge(),Extractor(),Embed(),len))
 with pytest.raises(ValueError):m.update('a','goal',({'score':1},))
 assert m.update('a','goal',({'action':'look','observation':'seen'},))['stored']
 assert m.retrieve('goal')[1]['injected_items']==1
 with pytest.raises(ValueError):m.update('a','goal',({'action':'look'},))
