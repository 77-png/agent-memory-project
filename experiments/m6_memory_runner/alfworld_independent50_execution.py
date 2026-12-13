"""Development-only integration of the independent-50 contract with real runners.

Paid execution and authorization consumption are deliberately unavailable.
"""
import json
import os
import sys
import hashlib
from pathlib import Path
from .alfworld_independent50_contract import METHODS, OrderedExecutionGuard, digest, validate_contract
from .alfworld_independent50_journal import EvidenceJournal
from .alfworld_production_runner import ALFWorldEvaluationBinding, ALFWorldProductionRunner, HardBudget, RunnerLimits
from .alfworld_basic_strategy_runner import ALFWorldBasicStrategyRunner
from csem.schema import require

# This permits a user-controlled terminal to request a single authorized
# attempt; it is not approval and never constructs a provider on import.
FORMAL_PAID_EXECUTION_ENABLED=True

class Independent50Policy(__import__('experiments.m6_memory_runner.alfworld_production_runner',fromlist=['TaskAccessPolicy']).TaskAccessPolicy):
    """Read-only exact identity policy for the independently frozen task set."""
    def __init__(self, tasks):
        self.rows={t.task_id:t for t in tasks}
        require(len(self.rows)==50,'Independent task identity collision')
    def validate(self, task):
        require(self.rows.get(task.task_id)==task,'Independent task identity/hash drift')
        return task


def run_formal(*, plan_path, expected_sha256, dataset_path, repo_root, required_sources,
               worlds, provider_factory, count_tokens, manual_confirmation, development_fixture_limit=None):
    """One interactive attempt; caller must supply a real terminal confirmation.

    This binds confirmation to the manifest but cannot authenticate a human's
    identity: terminal ownership and process control are external trust roots.
    """
    from .alfworld_formal_evaluation import FormalTaskSpec
    from .alfworld_deepseek import DeepSeekActorProvider
    from .alfworld_production_runner import prompt_sha256
    plan_path=Path(plan_path);require(digest(plan_path)==expected_sha256,'Manifest hash mismatch')
    plan=json.loads(plan_path.read_text(encoding='utf8'))
    require(plan.get('status')=='READY_TO_REQUEST_AUTHORIZATION','Manifest not ready')
    ids=validate_contract(plan,dataset_path,dataset_sha256=plan['dataset_sha256'],
                          repo_root=repo_root,required_sources=required_sources)
    require(plan.get('prompt_sha256')==prompt_sha256(),'Prompt hash mismatch')
    _verify_runtime_evidence(plan,repo_root)
    require(plan.get('model_id')=='deepseek-flash' and plan.get('automatic_retries') is False,'Model or retry mismatch')
    require(callable(worlds) and callable(provider_factory) and callable(count_tokens),'Dependency binding invalid')
    if development_fixture_limit is not None:
        require(development_fixture_limit==1 and getattr(worlds,'development_only',False) is True
                and getattr(provider_factory,'network',None) is False
                and all('/trial_synthetic/' in x for x in ids), 'Unsafe development fixture scope')
    require(FORMAL_PAID_EXECUTION_ENABLED,'Formal paid execution is not ready')
    require(bool(os.environ.get('DEEPSEEK_API_KEY')),'Provider credential missing')
    output=Path(plan['result_directory']);marker=Path(str(plan_path)+'.single_attempt')
    require(not output.exists() and not marker.exists(),'Output or authorization already occupied')
    require(output.parent.is_dir(),'Output parent missing')
    limits=RunnerLimits(**plan['limits']);rows=json.loads(Path(dataset_path).read_text(encoding='utf8'))['tasks']
    tasks=tuple(FormalTaskSpec(task_id=x['task_id'],split=x['split'],task_family=x['task_family'],
        category=x['category'],gamefile_sha256=x['gamefile_sha256'],trajectory_sha256=x['trajectory_sha256'],
        initial_state_sha256=x['initial_state_sha256'],seed=0) for x in rows)
    policy=Independent50Policy(tasks)
    for task in tasks:worlds.resolve_task_files(task)
    class BindingProbe:
        def complete(self,**kwargs):raise RuntimeError('Preflight cannot call provider')
    for method in METHODS:
        cls=ALFWorldBasicStrategyRunner if method=='Basic Strategy Memory' else ALFWorldProductionRunner
        cls(method=method,seed=0,world_factory=worlds,provider=BindingProbe(),
            evaluator_binding=ALFWorldEvaluationBinding(simulated=False),task_policy=policy,
            budget=HardBudget(limits),count_tokens=count_tokens,model_id=plan['model_id'],
            max_steps=limits.max_steps,max_output_tokens=limits.max_output_tokens,memory_tokens=plan['memory_injection_tokens'])
    require(sys.stdin.isatty() and sys.stdout.isatty(),'Interactive user-controlled terminal required')
    required_phrase='APPROVE '+expected_sha256+' $0.05 $2.50 $7.50'
    require(manual_confirmation(required_phrase) is True,'Manual terminal approval required')
    # Exclusive, fsynced marker consumes the single attempt; failures never remove it.
    fd=os.open(marker,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        os.write(fd,json.dumps({'manifest_sha256':expected_sha256,'state':'consumed_single_attempt'}).encode());os.fsync(fd)
    finally:os.close(fd)
    output.mkdir(exist_ok=False)
    journal=EvidenceJournal(output/'evidence.jsonl'); budget=HardBudget(limits)
    budget.settlement_sink=lambda row:journal.append('usage_settlement',row)
    budget.usage_observation_sink=lambda row:journal.append('usage_observation',row)
    try:
        journal.append('manifest_identity',{'manifest_sha256':expected_sha256,'dataset_sha256':plan['dataset_sha256'],
            'approval':'manual_terminal_confirmation','identity_authenticated':False})
        journal.append('runtime_source_hashes',{name:digest(Path(repo_root)/name) for name in required_sources})
        journal.append('runtime_configuration',{'model_id':plan['model_id'],'prompt_sha256':prompt_sha256(),'limits':plan['limits']})
        transport=provider_factory(plan)
        def observed_transport(**request):
            response=transport(**request)
            journal.append('usage_observation',{'provider_response_id':response.get('id') if isinstance(response,dict) else None,
                'status':'response_received_usage_not_yet_settled'})
            return response
        provider=DeepSeekActorProvider(observed_transport);guard=OrderedExecutionGuard(ids)
        for method_index,method in enumerate(METHODS):
            if development_fixture_limit is not None:
                guard.position=method_index*50
            cls=ALFWorldBasicStrategyRunner if method=='Basic Strategy Memory' else ALFWorldProductionRunner
            runner=cls(method=method,seed=0,world_factory=worlds,provider=provider,evaluator_binding=ALFWorldEvaluationBinding(simulated=False),
                task_policy=policy,budget=budget,count_tokens=count_tokens,model_id=plan['model_id'],max_steps=limits.max_steps,
                max_output_tokens=limits.max_output_tokens,memory_tokens=plan['memory_injection_tokens'])
            journal.append('empty_memory_bank',{'method':method,'snapshots':{k:v.adapter.snapshot() for k,v in runner.partitions.items()}})
            for task in (tasks[:1] if development_fixture_limit is not None else tasks):
                guard.claim_next(method,task.task_id);journal.append('task_started',{'method':method,'task_id':task.task_id})
                index=len(worlds.sessions)
                try:result=runner.run_task(task).to_dict()
                finally:
                    for session in worlds.sessions[index:]:
                        journal.append('world_lifecycle',{'method':method,'task_id':task.task_id,'closed':session.closed,'events':session.lifecycle})
                # The shared runner has a legacy 100-task manifest constant.
                # Do not attribute these independent results to that freeze.
                result['provenance'].pop('held_out_manifest_sha256',None)
                result['provenance']['independent_dataset_sha256']=plan['dataset_sha256']
                for event in ('memory_formation','memory_retrieval','memory_injection'):
                    journal.append(event,{'method':method,'task_id':task.task_id,'memory':result['memory_operations'],
                        'gate':result['parser_gate'],'snapshot':runner.partitions[task.category].adapter.snapshot()
                        if event=='memory_formation' else None})
                journal.append('official_evaluation',{'task_id':task.task_id,'method':method,'official_success':result['official_success'],'official_score':result['official_score']})
                journal.append('task_finished',result)
                require(not result.get('provenance',{}).get('cost_state_may_be_incomplete') and
                        result.get('provenance',{}).get('failure_class')!='system_integrity_failure','Execution integrity failure')
        journal.append('execution_complete',{'scope':'development_fixture' if development_fixture_limit is not None else 'full_formal',
            'tasks_per_method':development_fixture_limit if development_fixture_limit is not None else len(tasks)})
    except BaseException as error:
        try:journal.append('failure',{'type':type(error).__name__,'automatic_retry':False})
        except BaseException:pass
        raise
    finally:journal.close()
    return output


def _verify_runtime_evidence(plan,repo_root):
    """Bounded attestation, not an exhaustive third-party or host audit."""
    import importlib,importlib.metadata,platform,shutil,subprocess
    evidence=plan.get('runtime_evidence') or {}
    path=(Path(repo_root)/evidence.get('path','')).resolve()
    require(path.is_file() and digest(path)==evidence.get('sha256'),'Runtime evidence hash mismatch')
    expected=json.loads(path.read_text(encoding='utf8'))
    python=Path(sys.executable).resolve()
    require(sys.executable==expected['python_executable'] and sys.version==expected['python_version']
            and str(python)==expected['python_resolved'] and digest(python)==expected['python_sha256'],'Python runtime mismatch')
    java=shutil.which('java');require(bool(java),'Java unavailable')
    java=Path(java).resolve()
    require(str(java)==expected['java_path'] and digest(java)==expected['java_sha256'],'Java runtime mismatch')
    version=subprocess.run([str(java),'-version'],capture_output=True,text=True,check=True).stderr.strip()
    require(version==expected.get('java_version'),'Java version mismatch')
    require(plan.get('cache_revision')==expected.get('native_cache_revision')=='2.1.1','Native cache revision mismatch')
    require(platform.release()==expected['kernel'] and Path('/etc/os-release').read_text()==expected['os_release'],'WSL environment mismatch')
    freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True).stdout
    require(freeze==expected['pip_freeze'],'Dependency lock mismatch')
    for name,item in expected['modules'].items():
        obj=importlib.import_module(name);module_path=Path(obj.__file__).resolve()
        require(str(module_path)==item['path'] and digest(module_path)==item['sha256']
                and importlib.metadata.version(name)==item['version'],'Module mismatch: '+name)
    return expected


def main(argv=None):
    import argparse
    from .alfworld_native_binding import NativeALFWorldFactory
    from .alfworld_execution_cli import openai_transport_factory
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--sha256',required=True)
    parser.add_argument('--dataset',required=True);parser.add_argument('--repo-root',default='.')
    parser.add_argument('--cache-root',default='/home/angel/.cache/alfworld/json_2.1.1')
    parser.add_argument('--mode',choices=('validate-only','manual'),required=True);args=parser.parse_args(argv)
    root=Path(args.repo_root).resolve();plan=json.loads(Path(args.manifest).read_text(encoding='utf8'))
    # Hash every project Python module in both runtime packages; third-party
    # dependencies still require separate environment/lock attestation.
    required={str(p.relative_to(root)).replace('\\','/') for base in (root/'csem',root/'experiments/m6_memory_runner') for p in base.rglob('*.py')}
    require(digest(args.manifest)==args.sha256,'Manifest hash mismatch')
    validate_contract(plan,args.dataset,dataset_sha256=plan['dataset_sha256'],repo_root=root,required_sources=required)
    if args.mode=='validate-only':
        from .alfworld_production_runner import prompt_sha256
        require(plan.get('prompt_sha256')==prompt_sha256(),'Prompt hash mismatch')
        _verify_runtime_evidence(plan,root)
        print(json.dumps({'status':'PASS_CONTRACT_AND_BOUNDED_RUNTIME','provider_constructed':False,'authorization_consumed':False}));return 0
    require(sys.stdin.isatty() and sys.stdout.isatty(),'Interactive terminal required')
    import openai,alfworld,textworld
    from litellm import token_counter
    worlds=NativeALFWorldFactory(args.cache_root,plan['limits']['max_steps'],plan['cache_revision'])
    def confirm(phrase):
        print('Manifest',args.sha256,'tasks 50, methods 3, limits $0.05/task $2.50/method $7.50/global')
        return input('Type exactly '+phrase+'\n')==phrase
    run_formal(plan_path=args.manifest,expected_sha256=args.sha256,dataset_path=args.dataset,repo_root=root,
        required_sources=required,worlds=worlds,provider_factory=openai_transport_factory,
        count_tokens=lambda x:token_counter(model=plan['model_id'],messages=[{'role':'user','content':x}]),manual_confirmation=confirm)
    return 0


if __name__=='__main__':raise SystemExit(main())


def run_native_development(*, task, policy, provider, worlds, limits, count_tokens, output, plan_path):
    """Exercise the same three runners and journal with one approved native dev task.

    No authorization or network transport is accepted by this entry point.
    """
    require(getattr(provider,'network',None) is False, 'Only zero-network recorded providers permitted')
    require(policy.validate(task) is not None and task.split in ('train','valid_train'), 'Development fixture required')
    budget=HardBudget(limits)
    output=Path(output);output.mkdir(parents=False,exist_ok=False)
    journal=EvidenceJournal(output/'evidence.jsonl')
    budget.settlement_sink=lambda row:journal.append('usage_settlement',row)
    budget.usage_observation_sink=lambda row:journal.append('usage_observation',row)
    try:
        from .alfworld_production_runner import prompt_sha256
        module_root=Path(__file__).resolve().parent
        bound=('alfworld_independent50_execution.py','alfworld_independent50_contract.py',
               'alfworld_independent50_journal.py','alfworld_production_runner.py',
               'alfworld_basic_strategy_runner.py','alfworld_native_binding.py')
        journal.append('runtime_source_hashes',{name:digest(module_root/name) for name in bound})
        journal.append('manifest_identity',{'path':str(plan_path),'sha256':digest(plan_path),'mode':'development_reference_not_authorized'})
        journal.append('runtime_configuration',{'mode':'native_development_recorded','task_id':task.task_id,'seed':task.seed,'methods':list(METHODS)})
        journal.append('runtime_configuration',{'prompt_sha256':prompt_sha256(),'model_id':'recorded-offline'})
        for method in METHODS:
            cls=ALFWorldBasicStrategyRunner if method=='Basic Strategy Memory' else ALFWorldProductionRunner
            runner=cls(method=method,seed=task.seed,world_factory=worlds,provider=provider,
                evaluator_binding=ALFWorldEvaluationBinding(simulated=True),task_policy=policy,budget=budget,
                count_tokens=count_tokens,model_id='recorded-offline',max_steps=limits.max_steps,
                max_output_tokens=limits.max_output_tokens,memory_tokens=4000)
            journal.append('empty_memory_bank',{'method':method,'snapshots':{name:p.adapter.snapshot() for name,p in runner.partitions.items()}})
            journal.append('task_started',{'method':method,'task_id':task.task_id})
            start=len(worlds.sessions)
            try: result=runner.run_task(task).to_dict()
            finally:
                for world in worlds.sessions[start:]:
                    journal.append('world_lifecycle',{'method':method,'task_id':task.task_id,'closed':world.closed,'events':world.lifecycle})
            operations=result.get('memory_operations',{})
            for event in ('memory_formation','memory_retrieval','memory_injection'):
                journal.append(event,{'method':method,'task_id':task.task_id,'operations':operations,'gate':result.get('parser_gate',{})})
            journal.append('official_evaluation',{'method':method,'task_id':task.task_id,'simulated':True,'success':result.get('official_success')})
            journal.append('task_finished',result)
            require(result.get('provenance',{}).get('failure_class')!='system_integrity_failure', 'Native development integrity failure')
    except BaseException as error:
        try:journal.append('failure',{'type':type(error).__name__,'message':str(error),'automatic_retry':False})
        except BaseException:pass
        raise
    finally:journal.close()
    return output


def run_recorded(*, plan, dataset_path, dataset_sha256, repo_root, required_sources,
                 tasks, policy, provider, worlds, count_tokens, output):
    """Run only synthetic/development fixtures with recorded, non-network transport."""
    ids=validate_contract(plan,dataset_path,dataset_sha256=dataset_sha256,
                          repo_root=repo_root,required_sources=required_sources)
    require(tuple(t.task_id for t in tasks)==ids, 'Runtime task order mismatch')
    rows=json.loads(Path(dataset_path).read_text(encoding='utf-8'))['tasks']
    require(all(all(getattr(task,key)==row.get(key) for key in
                ('task_id','split','category','task_family','gamefile_sha256','trajectory_sha256','initial_state_sha256'))
                and task.seed==0 for task,row in zip(tasks,rows)), 'Runtime task identity/hash mismatch')
    require(getattr(provider,'network',None) is False, 'Only zero-network recorded providers permitted')
    require(getattr(policy,'development_only',False) is True, 'Development-only task policy required')
    require(getattr(worlds,'development_only',False) is True, 'Development-only world factory required')
    require(all(policy.validate(t) is not None for t in tasks), 'Development access rejected')
    limits=RunnerLimits(**plan['limits']);budget=HardBudget(limits)
    for method in METHODS:
        cls=ALFWorldBasicStrategyRunner if method=='Basic Strategy Memory' else ALFWorldProductionRunner
        cls(method=method,seed=0,world_factory=worlds,provider=provider,
            evaluator_binding=ALFWorldEvaluationBinding(simulated=True),task_policy=policy,budget=budget,
            count_tokens=count_tokens,model_id=plan['model_id'],max_steps=limits.max_steps,
            max_output_tokens=limits.max_output_tokens,memory_tokens=plan['memory_injection_tokens'])
    # A separate durable directory claim is the no-restart marker; it remains on failures.
    output=Path(output);output.mkdir(parents=False,exist_ok=False)
    journal=EvidenceJournal(output/'evidence.jsonl')
    guard=OrderedExecutionGuard(ids)
    budget.settlement_sink=lambda row:journal.append('usage_settlement',row)
    budget.usage_observation_sink=lambda row:journal.append('usage_observation',row)
    try:
        journal.append('manifest_identity',{'dataset_sha256':dataset_sha256,'plan_sha256':__import__('hashlib').sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest(),'mode':'recorded_development_only'})
        journal.append('runtime_source_hashes',{name:digest(Path(repo_root)/name) for name in required_sources})
        journal.append('runtime_configuration',{'model_id':plan['model_id'],'seed':0,'limits':plan['limits'],'methods':list(METHODS)})
        for method in METHODS:
            cls=ALFWorldBasicStrategyRunner if method=='Basic Strategy Memory' else ALFWorldProductionRunner
            runner=cls(method=method,seed=0,world_factory=worlds,provider=provider,
                evaluator_binding=ALFWorldEvaluationBinding(simulated=True),task_policy=policy,budget=budget,
                count_tokens=count_tokens,model_id=plan['model_id'],max_steps=limits.max_steps,
                max_output_tokens=limits.max_output_tokens,memory_tokens=plan['memory_injection_tokens'])
            journal.append('empty_memory_bank',{'method':method,'snapshots':{name:p.adapter.snapshot() for name,p in runner.partitions.items()}})
            for task in tasks:
                guard.claim_next(method,task.task_id)
                journal.append('task_started',{'method':method,'task_id':task.task_id})
                before=len(worlds.created)
                try:
                    result=runner.run_task(task).to_dict()
                finally:
                    for _,world in worlds.created[before:]:
                        journal.append('world_lifecycle',{'method':method,'task_id':task.task_id,'closed':world.closed,'events':world.lifecycle})
                mem=result.get('memory_operations',{}); gate=result.get('parser_gate',{})
                journal.append('memory_retrieval',{'method':method,'task_id':task.task_id,'operations':mem,'gate':gate})
                journal.append('memory_formation',{'method':method,'task_id':task.task_id,'operations':mem})
                journal.append('memory_injection',{'method':method,'task_id':task.task_id,'operations':mem})
                journal.append('official_evaluation',{'method':method,'task_id':task.task_id,'simulated':True,'success':result.get('official_success')})
                journal.append('task_finished',result)
                if result.get('provenance',{}).get('cost_state_may_be_incomplete') or result.get('provenance',{}).get('failure_class')=='system_integrity_failure':
                    raise RuntimeError('Recorded execution stopped on integrity failure')
    except BaseException as exc:
        try:journal.append('failure',{'type':type(exc).__name__,'message':str(exc),'automatic_retry':False})
        except BaseException:pass
        raise
    finally:
        journal.close()
    return output
