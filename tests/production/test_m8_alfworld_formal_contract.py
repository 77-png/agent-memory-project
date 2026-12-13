import json
from pathlib import Path
import pytest
from csem.schema import SchemaError
from experiments.m6_memory_runner.alfworld_formal_evaluation import FormalTaskAccessPolicy, FormalTaskSpec, validate_formal_plan
from experiments.m6_memory_runner.alfworld_production_runner import (ALFWorldEvaluationBinding,
 ALFWorldProductionRunner,HardBudget,RunnerLimits,TaskAccessPolicy,TaskSpec)
from experiments.m6_memory_runner.alfworld_basic_strategy_runner import ALFWorldBasicStrategyRunner
from experiments.m6_memory_runner.alfworld_dry_run import RecordedProvider,RecordedWorldFactory,offline_count_tokens
from experiments.m6_memory_runner.alfworld_formal_authorization import generate_authorization
from experiments.m6_memory_runner.alfworld_authorization import consume, sha256

ROOT=Path(__file__).resolve().parents[2]; HELD=ROOT/'configs/alfworld_held_out_freeze_v1.json'
SHA='e163029268dc01cd19c6d54711327b52490a2f2109f979e8dacc2c03cdd8767d'
PLAN=ROOT/'artifacts/m8_alfworld_formal_freeze/formal_pre_authorization_candidate.json'

def policy():return FormalTaskAccessPolicy(HELD,SHA)

def current_test_plan(tmp_path):
 plan=json.loads(PLAN.read_text())
 plan['result_directory']=str(tmp_path/'fresh')
 plan['source_hashes']={path:sha256(ROOT/path) for path in plan['source_hashes']}
 return plan

def test_formal_policy_accepts_exactly_frozen_tasks():
 p=policy();tasks=p.tasks();assert isinstance(p,TaskAccessPolicy)
 assert len(tasks)==100 and all(p.validate(x) for x in tasks)

def test_actual_three_runner_constructors_accept_only_explicit_formal_policy():
 p=policy();plan=json.loads(PLAN.read_text());limits=RunnerLimits(**plan['limits'])
 provider=RecordedProvider();worlds=RecordedWorldFactory();budget=HardBudget(limits)
 for method in ('No Memory','Basic Strategy Memory','CSEM Full'):
  cls=ALFWorldBasicStrategyRunner if method=='Basic Strategy Memory' else ALFWorldProductionRunner
  runner=cls(method=method,seed=0,world_factory=worlds,provider=provider,
   evaluator_binding=ALFWorldEvaluationBinding(simulated=True),task_policy=p,budget=budget,
   count_tokens=offline_count_tokens,model_id='deepseek-flash',max_steps=64,max_output_tokens=512,memory_tokens=4000)
  assert runner.task_policy is p

def test_development_policy_still_rejects_formal_task():
 p=TaskAccessPolicy(HELD,ROOT/'artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json')
 t=policy().tasks()[0]
 with pytest.raises(SchemaError):p.validate(t)

def test_formal_policy_rejects_unlisted_and_tampered_identity():
 p=policy();t=p.tasks()[0]
 bad=FormalTaskSpec(**{**t.__dict__,'task_id':'valid_unseen/not-frozen/game.tw-pddl'})
 with pytest.raises(SchemaError):p.validate(bad)
 bad=FormalTaskSpec(**{**t.__dict__,'gamefile_sha256':'0'*64})
 with pytest.raises(SchemaError):p.validate(bad)

def test_formal_plan_rejects_order_method_retry_and_source_tamper(tmp_path):
 base=current_test_plan(tmp_path)
 assert len(validate_formal_plan(base,policy(),ROOT))==100
 for mutate in ('order','method','retry','source'):
  row=json.loads(json.dumps(base))
  if mutate=='order':row['task_order'][0],row['task_order'][1]=row['task_order'][1],row['task_order'][0]
  elif mutate=='method':row['methods'][0]='CSEM Full'
  elif mutate=='retry':row['automatic_retries']=True
  else:row['source_hashes']['csem/common_result.py']='0'*64
  with pytest.raises(SchemaError):validate_formal_plan(row,policy(),ROOT)

def test_formal_authorization_is_single_use_and_isolated(tmp_path):
 source=current_test_plan(tmp_path);source['status']='READY_TO_REQUEST_AUTHORIZATION';source['result_directory']=str(tmp_path/'fresh-output')
 source_path=tmp_path/'source.json';source_path.write_text(json.dumps(source),encoding='utf-8')
 kwargs=dict(source_path=source_path,expected_source_sha256=sha256(source_path),policy=policy(),
  manifest_path=tmp_path/'authorized.json',record_path=tmp_path/'record.json',diff_path=tmp_path/'diff.json',
  authorized_at='TEST',authorization_source='TEST ONLY $0.05 $5.00 $15.00',repo_root=ROOT)
 grant=generate_authorization(**kwargs)
 record=json.loads((tmp_path/'record.json').read_text());auth=record['authorization_id']
 consume(tmp_path/'record.json',auth,grant['manifest_sha256'])
 with pytest.raises(FileExistsError):consume(tmp_path/'record.json',auth,grant['manifest_sha256'])
 with pytest.raises(SchemaError):generate_authorization(**kwargs)
