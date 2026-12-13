import hashlib,json
from pathlib import Path
from types import SimpleNamespace
import pytest

from experiments.m6_memory_runner.alfworld_production_runner import HardBudget,RunnerLimits
from experiments.m6_memory_runner.scienceworld_authorization import (
    generate_authorization,validate_and_consume,validate_pre_authorization)
from experiments.m6_memory_runner.scienceworld_deepseek import lossless_action_table,prompt_sha256,render_prompt
from experiments.m6_memory_runner.scienceworld_execution_cli import execute_authorized

def _write(path,value):path.write_text(json.dumps(value,sort_keys=True),encoding="utf-8");return hashlib.sha256(path.read_bytes()).hexdigest()
def _manifest(tmp_path):
 source=tmp_path/"bound.py";source.write_text("BOUND=True\n")
 task_ids=("change-the-state-of-matter-of:14","freeze:14","test-conductivity:570","test-conductivity:576",
     "measure-melting-point-known-substance:260","measure-melting-point-known-substance:312")
 candidate=tmp_path/"candidates.json";candidate_sha=_write(candidate,{"rows":[{"task_id":x} for x in task_ids]})
 ledger=tmp_path/"ledger.json";ledger_sha=_write(ledger,{"rows":[{"task_id":x,"classification":"development_exposed"} for x in task_ids]})
 return {"schema_version":"scienceworld-production-pilot-v1","manifest_version":"scienceworld-v1-preauthorization",
  "status":"READY_TO_REQUEST_AUTHORIZATION","real_execution_authorized":False,"authorization":None,
  "initial_state_protocol_confirmed":True,"methods":["No Memory","Basic Strategy Memory","CSEM Full"],
  "seed":0,"prompt_sha256":prompt_sha256(),"automatic_retries":False,"held_out_access":False,
  "provider":"DeepSeek Official API","api_base_url":"https://api.deepseek.com","model_id":"deepseek-flash",
  "thinking_mode":"disabled","tool_calling":"disabled",
  "memory_injection_tokens":4000,"tasks":[{"task_id":x,"task_name":x.split(':')[0]} for x in
    task_ids],"candidate_manifest":{"path":str(candidate),"sha256":candidate_sha},
  "exposure_ledger":{"path":str(ledger),"sha256":ledger_sha},
  "limits":{"max_steps":64,"max_output_tokens":512,"calls_per_task":64,"calls_per_method":384,
   "calls_experiment":1152,"usd_per_task":.05,"usd_per_method":.30,"usd_experiment":.90,
   "input_usd_per_million":.3,"cached_input_usd_per_million":.006,"output_usd_per_million":1.2},
  "source_hashes":{str(source):hashlib.sha256(source.read_bytes()).hexdigest()},
  "result_directory":str(tmp_path/"results")}

def test_lossless_action_ids_and_full_prompt_budget_reservation():
 actions=tuple(f"connect object {i} to container {i}" for i in range(939))
 table,mapping=lossless_action_table(actions);assert len(mapping)==939 and set(mapping.values())==set(actions)
 prompt,mapping2=render_prompt("goal","observation","memory",actions)
 assert mapping2==mapping and all(action in prompt for action in actions)
 limits=RunnerLimits(64,512,64,384,1152,.05,.30,.90,.3,.006,1.2)
 budget=HardBudget(limits);reservation=budget.reserve("task","No Memory",len(prompt.encode()))
 assert reservation["input_tokens"]==len(prompt.encode())

def test_temporary_authorization_is_single_use_and_provider_stays_unconstructed_on_failure(tmp_path):
 source_path=tmp_path/"pre.json";source_sha=_write(source_path,_manifest(tmp_path))
 validate_pre_authorization(source_path,source_sha)
 authorized=tmp_path/"authorized.json";record=tmp_path/"record.json"
 approval="批准 ScienceWorld，预算 $0.90，`UTF-8`。";approval_sha=hashlib.sha256(approval.encode()).hexdigest()
 authorization_id,manifest_sha=generate_authorization(source_path=source_path,expected_sha256=source_sha,
  manifest_path=authorized,record_path=record,approval=approval,approval_sha256=approval_sha)
 _,marker=validate_and_consume(authorized,record,manifest_sha,authorization_id);assert marker.exists()
 with pytest.raises(FileExistsError):validate_and_consume(authorized,record,manifest_sha,authorization_id)
 called=[];args=SimpleNamespace(manifest=authorized,authorization_record=record,
  manifest_sha256="0"*64,authorization_id=authorization_id)
 with pytest.raises(Exception):execute_authorized(args,provider_factory=lambda _:called.append(True))
 assert called==[]

def test_full_authorized_cli_chain_with_injected_transport_and_durable_journals(tmp_path,monkeypatch):
 monkeypatch.setenv('DEEPSEEK_API_KEY','synthetic-offline-only')
 source_path=tmp_path/"pre.json";source_sha=_write(source_path,_manifest(tmp_path))
 authorized=tmp_path/"authorized.json";record=tmp_path/"record.json";approval="批准 $0.90"
 authorization_id,manifest_sha=generate_authorization(source_path=source_path,expected_sha256=source_sha,
  manifest_path=authorized,record_path=record,approval=approval,
  approval_sha256=hashlib.sha256(approval.encode()).hexdigest())
 class World:
  def __init__(self):self.stage=0
  def reset(self):return "lab",{"taskDesc":"Public goal","score":0,"moves":0}
  def taskdescription(self):return "Public goal"
  def get_valid_action_object_combinations(self):return ["focus on sample"] if self.stage==0 else ["move sample to box"]
  def step(self,action):
   self.stage+=1;done=self.stage==2
   return "public observation",100 if done else 10,done,{"score":100 if done else 10,"moves":self.stage}
  def close(self):pass
 class Worlds:
  def __init__(self,_):pass
  def __call__(self,*_):return World()
 def transport(**kwargs):
  import re
  prompt=kwargs["messages"][0]["content"];action_id=next(line.split('\t',1)[0] for line in prompt.splitlines() if re.fullmatch(r"A\d+\t.*",line))
  return {"choices":[{"finish_reason":"stop","message":{"content":"Thought: recorded\nAction-ID: "+action_id}}],
   "usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_cache_hit_tokens":0,
    "prompt_cache_miss_tokens":100,"total_tokens":105,"completion_tokens_details":{"reasoning_tokens":0}}}
 args=SimpleNamespace(manifest=authorized,authorization_record=record,manifest_sha256=manifest_sha,
                      authorization_id=authorization_id)
 output=execute_authorized(args,provider_factory=lambda _:transport,native_factory=Worlds,
                            token_counter_factory=lambda _:lambda text:100)
 rows=(output/"results.jsonl").read_text().strip().splitlines()
 lifecycle=(output/"world_lifecycle.jsonl").read_text().strip().splitlines()
 step_journal=(output/"step_journal.jsonl").read_text().strip().splitlines()
 settlements=(output/"usage_settlements.jsonl").read_text().strip().splitlines()
 provider_usage=(output/"provider_usage.jsonl").read_text().strip().splitlines()
 assert len(rows)==18 and len(lifecycle)==18
 assert len(step_journal)>36 and len(settlements)==36
 assert len(provider_usage)==72
 usage_events=[json.loads(line)["event"] for line in provider_usage]
 assert all(usage_events[index:index+2]==["provider_usage_reported","usage_settlement_succeeded"]
            for index in range(0,len(usage_events),2))
 assert all(json.loads(row)["world_close"] for row in rows)
 assert json.loads((output/"execution_audit.jsonl").read_text().strip().splitlines()[-1])["event"]=="completed"
