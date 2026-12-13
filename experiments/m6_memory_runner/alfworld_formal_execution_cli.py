"""Authorization-gated 100-task x three-method ALFWorld formal evaluation."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from csem.schema import require
from .alfworld_authorization import consume
from .alfworld_basic_strategy_runner import ALFWorldBasicStrategyRunner
from .alfworld_deepseek import DeepSeekActorProvider
from .alfworld_execution_cli import _append,_exclusive_directory,openai_transport_factory
from .alfworld_formal_authorization import validate_authorization
from .alfworld_formal_evaluation import FORMAL_METHODS,FormalTaskAccessPolicy,validate_formal_plan
from .alfworld_native_binding import NativeALFWorldFactory
from .alfworld_production_runner import (ALFWorldEvaluationBinding,ALFWorldProductionRunner,
 HardBudget,RunnerLimits,TaskAccessPolicy)

class _BindingProbeProvider:
 def complete(self,**kwargs):
  raise RuntimeError('Binding probe must not call the Provider')

def _validate_runner_bindings(*,manifest,worlds,policy,budget,count_tokens,evaluators):
 require(callable(worlds),'Invalid formal World factory binding')
 require(isinstance(policy,TaskAccessPolicy),'Invalid formal task policy binding')
 require(isinstance(budget,HardBudget),'Invalid formal budget binding')
 require(len(evaluators)==len(FORMAL_METHODS),'Invalid formal evaluator bindings')
 for method,evaluator in zip(FORMAL_METHODS,evaluators):
  require(isinstance(evaluator,ALFWorldEvaluationBinding),'Invalid formal evaluator binding')
  cls=ALFWorldBasicStrategyRunner if method=='Basic Strategy Memory' else ALFWorldProductionRunner
  cls(method=method,seed=manifest['seed'],world_factory=worlds,
   provider=_BindingProbeProvider(),evaluator_binding=evaluator,task_policy=policy,
   budget=budget,count_tokens=count_tokens,model_id=manifest['model_id'],
   max_steps=manifest['limits']['max_steps'],
   max_output_tokens=manifest['limits']['max_output_tokens'],
   memory_tokens=manifest['memory_injection_tokens'])

def execute_authorized(args,provider_factory=openai_transport_factory,*,
                       world_factory_builder=None,evaluator_factory=None,task_limit=None):
 policy=FormalTaskAccessPolicy(args.held_out_manifest,args.held_out_manifest_sha256)
 manifest,_=validate_authorization(args.manifest,args.authorization_record,args.manifest_sha256,args.authorization_id,policy,args.repo_root)
 tasks=validate_formal_plan(manifest,policy,args.repo_root)
 limits=RunnerLimits(**manifest['limits']);budget=HardBudget(limits)
 budget.settlement_sink=lambda row:_append(output/'usage_settlements.jsonl',row)
 worlds=(world_factory_builder(args.cache_root,limits.max_steps,manifest['cache_revision'])
         if world_factory_builder else NativeALFWorldFactory(args.cache_root,limits.max_steps,manifest['cache_revision']))
 evaluator_factory=evaluator_factory or (lambda:ALFWorldEvaluationBinding(simulated=False))
 evaluators=[evaluator_factory() for _ in FORMAL_METHODS]
 output=None;consumed=False
 try:
  require(not Path(manifest['result_directory']).exists(),'Formal output already exists')
  output=_exclusive_directory(manifest['result_directory'])
  require(bool(os.environ.get('DEEPSEEK_API_KEY')),'DEEPSEEK_API_KEY missing')
  _validate_runner_bindings(manifest=manifest,worlds=worlds,policy=policy,budget=budget,
   count_tokens=args.count_tokens,evaluators=evaluators)
  provider=DeepSeekActorProvider(provider_factory(manifest))
  marker=consume(args.authorization_record,args.authorization_id,args.manifest_sha256)
  consumed=True
 except BaseException as error:
  if output is not None and not consumed:
   try:output.rmdir()
   except OSError as cleanup_error:
    raise RuntimeError('Pre-consumption output claim cleanup failed: '+str(cleanup_error)) from error
  raise
 try:
  _append(output/'execution_audit.jsonl',{'event':'authorization_consumed','marker':str(marker)})
  selected_tasks=tasks if task_limit is None else tasks[:task_limit]
  for method,evaluator in zip(FORMAL_METHODS,evaluators):
   cls=ALFWorldBasicStrategyRunner if method=='Basic Strategy Memory' else ALFWorldProductionRunner
   runner=cls(method=method,seed=manifest['seed'],world_factory=worlds,provider=provider,evaluator_binding=evaluator,
    task_policy=policy,budget=budget,count_tokens=args.count_tokens,model_id=manifest['model_id'],
    max_steps=limits.max_steps,max_output_tokens=limits.max_output_tokens,
    memory_tokens=manifest['memory_injection_tokens'])
   for task in selected_tasks:
    result=runner.run_task(task);payload=result.to_dict();_append(output/'results.jsonl',payload);_append(output/'world_lifecycle.jsonl',worlds.sessions[-1].lifecycle)
    if payload.get('provenance',{}).get('cost_state_may_be_incomplete'):
     raise RuntimeError('ALFWorld formal stopped after unknown Provider usage')
    if (payload.get('provenance',{}).get('failure_class')=='system_integrity_failure'
        or payload.get('provenance',{}).get('memory_rollback_failure')):
     raise RuntimeError('ALFWorld formal stopped after system integrity failure')
  _append(output/'execution_audit.jsonl',{'event':'completed','worlds':len(worlds.sessions),'all_worlds_closed':all(x.closed for x in worlds.sessions)})
 except BaseException as error:
  try:_append(output/'execution_audit.jsonl',{'event':'failed_no_retry','error_type':type(error).__name__,'error':str(error)})
  except BaseException:pass
  raise
 return output

def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=('validate-only','real'),required=True);p.add_argument('--manifest',required=True)
 p.add_argument('--manifest-sha256');p.add_argument('--authorization-record');p.add_argument('--authorization-id');p.add_argument('--repo-root',default='.')
 p.add_argument('--held-out-manifest',default='configs/alfworld_held_out_freeze_v1.json');p.add_argument('--held-out-manifest-sha256',required=True)
 p.add_argument('--cache-root',default='/home/angel/.cache/alfworld/json_2.1.1');a=p.parse_args(argv)
 policy=FormalTaskAccessPolicy(a.held_out_manifest,a.held_out_manifest_sha256)
 if a.mode=='validate-only':validate_formal_plan(json.loads(Path(a.manifest).read_text()),policy,a.repo_root);print(json.dumps({'status':'PASS','provider_constructed':False,'authorization_consumed':False}));return 0
 require(a.manifest_sha256 and a.authorization_record and a.authorization_id,'Real authorization incomplete')
 from litellm import token_counter;a.count_tokens=lambda text:token_counter(model='deepseek-flash',messages=[{'role':'user','content':text}])
 execute_authorized(a);return 0
if __name__=='__main__':raise SystemExit(main())
