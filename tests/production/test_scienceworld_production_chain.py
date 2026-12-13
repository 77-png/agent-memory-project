import copy
import json
import pytest
from csem.schema import SchemaError
from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
from experiments.m6_memory_runner.alfworld_production_runner import HardBudget,ProviderUsage,RunnerLimits
from experiments.m6_memory_runner.scienceworld_production_runner import ScienceWorldProductionRunner,METHODS,actor_actions
from csem.scienceworld_memory import ScienceWorldNoMemory,ScienceWorldBasicStrategyMemory,ScienceWorldCSEMMemory

TASKS=[{"task_id":x,"category":c,"task_name":x.rsplit(':',1)[0]} for x,c in [
 ("change-the-state-of-matter-of:14","phase"),("freeze:14","phase"),
 ("test-conductivity:570","electric"),("test-conductivity:576","electric"),
 ("measure-melting-point-known-substance:260","measure"),("measure-melting-point-known-substance:312","measure")]]

class World:
 def __init__(self,goal):self.closed=False;self.goal=goal;self.stage=0
 def reset(self):return "lab",{"taskDesc":self.goal,"score":0}
 def taskdescription(self):return self.goal
 def get_valid_action_object_combinations(self):return [["focus on sample"],["move sample to box"]][min(self.stage,1)]
 def step(self,a):
  self.stage+=1;done=self.stage>=2;return ("done" if done else "focused"),100 if done else 10,done,{"score":100 if done else 10,"valid":True,"moves":self.stage}
 def close(self):self.closed=True
class Provider:
 def __init__(self):self.calls=0
 def complete(self,**k):self.calls+=1;return {"action":k["actions"][0],"usage":ProviderUsage(20,2,0,0,0.01)}
def limits():return RunnerLimits(64,512,64,384,1152,.05,.30,.90,.3,.006,1.2)
def adapter():return ScienceWorldBenchmarkAdapter(lambda task,*_:World("Public goal for "+task.rsplit(':',1)[0]),seed=0)
def memory(method):return {"No Memory":ScienceWorldNoMemory,"Basic Strategy Memory":ScienceWorldBasicStrategyMemory,"CSEM Full":ScienceWorldCSEMMemory}[method]()
def native_fixture():
 import runpy
 from pathlib import Path
 return runpy.run_path(str(Path(__file__).resolve().parents[1]/'csem/test_m8_scienceworld_phase8i_formation.py'))['native_envelope']('m8_scienceworld_phase8i_native_reverse')

def test_eighteen_run_injected_chain_and_isolation():
 budget=HardBudget(limits()); provider=Provider(); all_rows=[]; stores=[]
 for method in METHODS:
  mem=memory(method);stores.append(mem)
  runner=ScienceWorldProductionRunner(method=method,adapter_factory=adapter,provider=provider,memory=mem,budget=budget)
  all_rows.extend(runner.run_task(task) for task in TASKS)
 assert len(all_rows)==18 and provider.calls==36
 assert all(r["status"]=="completed" and r["official_success"] is True and r["native_score"]==100 and r["world_close"] for r in all_rows)
 assert all(store.snapshot()=="[]" for store in stores)
 assert all(r['memory']['formation']==0 and r['memory']['injection']==0 for r in all_rows)

def test_invalid_action_shared_failure_and_rollback():
 class Bad(Provider):
  def complete(self,**k):self.calls+=1;return {"action":"not admissible","usage":ProviderUsage(20,2,0,0,0.01)}
 for method in METHODS:
  mem=memory(method); before=mem.snapshot();runner=ScienceWorldProductionRunner(method=method,adapter_factory=adapter,provider=Bad(),memory=mem,budget=HardBudget(limits()))
  row=runner.run_task(TASKS[0]);assert row["failure_reason"]=="invalid_action" and row["world_steps"]==0 and row["world_close"] and mem.snapshot()==before

def test_budget_refusal_occurs_before_provider():
 tiny=RunnerLimits(64,512,64,384,1152,0.0,0.0,0.0,.3,.006,1.2);p=Provider();m=ScienceWorldNoMemory()
 row=ScienceWorldProductionRunner(method="No Memory",adapter_factory=adapter,provider=p,memory=m,budget=HardBudget(tiny)).run_task(TASKS[0])
 assert p.calls==0 and row["failure_reason"]=="RuntimeError" and row["world_close"]

def test_real_memory_snapshot_rejects_tampering_and_gate_is_fail_closed():
 m=ScienceWorldCSEMMemory()
 r=ScienceWorldProductionRunner(method="CSEM Full",adapter_factory=adapter,
     provider=Provider(),memory=m,budget=HardBudget(limits())).run_task(TASKS[0])
 assert r["memory"]["formation"]==0
 task,envelope=native_fixture(); assert m.update(task,envelope)['formation']==1
 rows=json.loads(m.snapshot()); rows[0]["evidence_status"]="unknown"
 with pytest.raises(Exception): m.restore(json.dumps(rows))
 unknown=ScienceWorldCSEMMemory(); unknown.restore("[]")
 context,audit=unknown.retrieve({"task_id":"unknown:1","task_name":"unknown","public_goal":"x"})
 assert context=="" and audit["injection"]==0

def test_basic_and_csem_are_distinct_real_memory_bindings():
 task=TASKS[0]; p=Provider()
 basic=ScienceWorldBasicStrategyMemory(); csem=ScienceWorldCSEMMemory()
 for method,mem in (("Basic Strategy Memory",basic),("CSEM Full",csem)):
  ScienceWorldProductionRunner(method=method,adapter_factory=adapter,provider=p,
      memory=mem,budget=HardBudget(limits())).run_task(task)
 assert basic.snapshot()==csem.snapshot()=='[]'
 native_task,envelope=native_fixture()
 assert basic.update(native_task,envelope)['formation']==1 and csem.update(native_task,envelope)['formation']==1
 conflicting={"task_id":TASKS[0]["task_id"],"task_name":TASKS[0]["task_name"],
              "public_goal":"Public goal for change-the-state-of-matter-of"}
 basic_context,basic_audit=basic.retrieve(conflicting)
 csem_context,csem_audit=csem.retrieve(conflicting)
 assert basic_context and basic_audit["injection"]==1
 assert csem_context=="" and csem_audit["conflict"]==1 and csem_audit["injection"]==0

def test_episode_control_actions_are_filtered_for_every_method():
 actions=("look around","reset task","restart task","quit","exit")
 assert actor_actions(actions)==("look around",)

def test_look_only_or_unsuccessful_episode_cannot_form_verified_memory():
 from csem.benchmark import EpisodeEnvelope,EnvelopeAction,EnvelopeEvidence
 from csem.evidence import Source
 from csem.schema import digest
 task_source=Source("task","t","public_task","Public goal",0)
 task_evidence=EnvelopeEvidence("task","t","public_task","Public goal",0,"goal",task_source.digest())
 source=Source("e","t","public_observation","seen",1)
 evidence=EnvelopeEvidence("e","t","public_observation","seen",1,"steps[0]",source.digest())
 look=EnvelopeAction(1,("apis.scienceworld.look",),"steps[0]",digest("look around"),"attempt_only",True)
 envelope=EpisodeEnvelope("csem-episode-envelope-v1","scienceworld","1.2.3","t",
     "Public goal","task",(task_evidence,evidence),(look,),(),(evidence,),digest("record"),{})
 task={"task_id":"t","task_name":"freeze","public_goal":"Public goal"}
 for mem in (ScienceWorldBasicStrategyMemory(),ScienceWorldCSEMMemory()):
  rejected=mem.update(task,envelope,True)
  assert rejected["formation"]==0 and rejected["reason"]=="insufficient_task_progress_evidence"
  rejected=mem.update(task,envelope,False)
  assert rejected["formation"]==0 and rejected["reason"]=="insufficient_task_progress_evidence"

def test_success_probe_distinguishes_object_container_and_location_roles():
 from tools.scienceworld_final_native_audit import _find_plant_probe
 class ProbeWorld:
  def __init__(self):self.stage=0
  def reset(self):return ("This room is called the kitchen. A fern and a red box are here.",
      {"taskDesc":"Your task is to find a(n) plant. First, focus on the thing. Then, move it to the red box in the kitchen.","score":0,"moves":0})
  def get_valid_action_object_combinations(self):
   return (["focus on kitchen","focus on red box","focus on fern"] if self.stage==0 else
           ["move fern to red box"])
  def step(self,action):
   self.stage+=1;done=self.stage==2
   return ("Focused fern" if not done else "Fern is in red box",100 if done else 10,done,
           {"score":100 if done else 10,"moves":self.stage})
  def look(self):return "This room is called the kitchen. A fern and a red box are here."
  def inventory(self):return "Inventory is empty."
 result=_find_plant_probe(ProbeWorld())
 assert result["success"] and [x["action"] for x in result["trace"]]==["focus on fern","move fern to red box"]

def test_success_probe_refreshes_scene_after_action_feedback_and_backtracks():
 from tools.scienceworld_final_native_audit import _find_plant_probe
 class NavigatingWorld:
  def __init__(self):self.stage=0;self.moves=0
  def reset(self):return (self.look(),{"taskDesc":"Your task is to find a(n) plant. First, focus on the thing. Then, move it to the red box in the kitchen.","score":0,"moves":0})
  def get_valid_action_object_combinations(self):
   return {0:["open door to hallway"],1:["go to hallway"],2:["focus on fern"],
           3:["move fern to inventory"],4:["go to kitchen"],5:["move fern in inventory to red box"]}[self.stage]
  def look(self):
   return ({0:"This room is called the kitchen. A red box is here. A door to the hallway (that is closed)",
            1:"This room is called the kitchen. A red box is here. A door to the hallway (that is open)",
            2:"This room is called the hallway. A fern is here. A door to the kitchen (that is open)",
            3:"This room is called the hallway. A fern is here. A door to the kitchen (that is open)",
            4:"This room is called the hallway. A door to the kitchen (that is open)",
            5:"This room is called the kitchen. A red box is here. A door to the hallway (that is open)",
            6:"This room is called the kitchen. A red box containing a fern is here."})[self.stage]
  def inventory(self):return "Inventory contains fern" if 4<=self.stage<=5 else "Inventory is empty"
  def step(self,action):
   self.stage+=1;self.moves+=1;done=self.stage==6
   return "The action completed.",100 if done else 1,done,{"score":100 if done else self.stage,"moves":self.moves}
 result=_find_plant_probe(NavigatingWorld())
 assert result["success"]
 assert [x["action"] for x in result["trace"]]==["open door to hallway","go to hallway",
  "focus on fern","move fern to inventory","go to kitchen","move fern in inventory to red box"]
 assert result["navigation_path"]==[
  {"from":"kitchen","to":"hallway","action":"go to hallway"},
  {"from":"hallway","to":"kitchen","action":"go to kitchen"}]

def test_real_greenhouse_parser_rejects_empty_pots_soil_and_location():
 from tools.scienceworld_final_native_audit import _public_plant_referents
 observation="""This room is called the greenhouse. In it, you see:
 a flower pot 1 (containing nothing)
 a flower pot 6 (containing nothing)
 a flower pot 7 (containing a cherry tree in the adult stage, soil)
 a flower pot 8 (containing a apple tree in the adult stage, soil)
 a flower pot 9 (containing a pea plant in the adult stage with a tall height, soil)"""
 actions=["focus on flower pot 1","focus on flower pot 6","focus on soil","focus on kitchen",
  "focus on cherry tree in flower pot 7","focus on apple tree in flower pot 8",
  "focus on pea plant in flower pot 9"]
 matches=_public_plant_referents(observation,actions);selected={x[0] for x in matches}
 assert "focus on flower pot 1" not in selected and "focus on flower pot 6" not in selected
 assert "focus on soil" not in selected and "focus on kitchen" not in selected
 assert selected=={"focus on cherry tree in flower pot 7","focus on apple tree in flower pot 8",
                   "focus on pea plant in flower pot 9"}

def test_standard_envelope_evidence_factory_and_tamper_rejection():
 from csem.benchmark import EnvelopeEvidence
 from csem.evidence import Source
 goal=Source("goal","find-plant:150","public_task","Find a plant",0)
 observation=Source("obs","find-plant:150","public_observation","A fern is here",1)
 goal_ev=EnvelopeEvidence.from_source(goal,"reset.taskDesc")
 obs_ev=EnvelopeEvidence.from_source(observation,"steps[0].observation")
 assert goal_ev.source_hash==goal.digest() and obs_ev.source_hash==observation.digest()
 with pytest.raises(SchemaError,match="hash mismatch"):
  EnvelopeEvidence(goal_ev.source_id,goal_ev.task_id,goal_ev.kind,"changed",goal_ev.step,
                   goal_ev.location,goal_ev.source_hash)
