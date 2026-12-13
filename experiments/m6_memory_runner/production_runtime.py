"""Authorized real smoke controller. Importing this module performs no I/O."""
from dataclasses import asdict
import json,os,uuid
from pathlib import Path

from csem.appworld_adapter import METHODS
from csem.schema import canonical,require
from .metering import BudgetLedger,Usage
from .production_glue import ProductionMemoryHook, TRAJECTORY_MEMORY
from .token_counting import bind_token_counters
from .clocking import call_with_monotonic_latency, monotonic_seconds


def _write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def claim_output_directory(path):
    """Atomic single-attempt claim; an existing or racing run is never overwritten."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.mkdir(exist_ok=False)
    return path


def run_authorized_methods(manifest,bundle,output,authorization_id,runtime_configs,*,methods,protocol_id):
    """Shared five/three-method controller; Standard ReAct and evaluator stay injected."""
    require(manifest.get('real_execution_authorized') is True and type(authorization_id) is str and bool(authorization_id),
            'Real execution not authorized')
    require(tuple(manifest.get('methods',()))==tuple(methods),'Controller method matrix mismatch')
    output=Path(output);require(not output.exists(),'Output already exists; no overwrite/retry')
    from experiments.memory_benchmark_v11.metering import Ledger,LLM
    claim_output_directory(output);shared=BudgetLedger(float(manifest['per_task_usd']),
      float(manifest['per_method_usd']),float(manifest['experiment_total_usd']));all_rows=[]
    _write(output/'run_authorization.json',{'authorization_id':authorization_id,
      'manifest_version':manifest['manifest_version'],'task_ids':manifest['task_ids'],
      'methods':manifest['methods'],'status':'SINGLE_ATTEMPT_STARTED'})
    raw_transport=bundle.provider_factory()
    counters=bind_token_counters(bundle.tokenizer_factory(manifest['model_id']))
    count_messages,count_text=counters.count_messages,counters.count_text
    for method in methods:
        folder=output/method.replace(' ','_');folder.mkdir();owner='m6:'+method+':'+authorization_id
        cfg=runtime_configs[method];events=[]
        ledger=Ledger(cfg,sink=lambda row:events.append(dict(row)))
        task_holder={'id':None}
        def transport(**kwargs):
            task_id=task_holder['id'];n=count_messages(kwargs['messages'])
            reserved_input=max(n,len(json.dumps(kwargs['messages'],ensure_ascii=False).encode())+512)
            maximum=(reserved_input*manifest['input_usd_per_million']+manifest['model_max_output_tokens']*manifest['output_usd_per_million'])/1e6
            shared.reserve(task_id,method,float(maximum));response,elapsed=call_with_monotonic_latency(raw_transport,**kwargs)
            usage=response.get('usage') or {};p,o=usage.get('prompt_tokens'),usage.get('completion_tokens')
            details=usage.get('prompt_tokens_details') or {};cached=usage.get('prompt_cache_hit_tokens',details.get('cached_tokens',0))
            completion_details=usage.get('completion_tokens_details') or {};reasoning=completion_details.get('reasoning_tokens',0)
            require(all(type(x) is int and x>=0 for x in (p,o,cached,reasoning)) and cached<=p,'Provider usage missing')
            usd=((p-cached)*manifest['input_usd_per_million']+cached*manifest['cached_input_usd_per_million']+o*manifest['output_usd_per_million'])/1e6
            shared.record(Usage('generator',task_id,method,input_tokens=p,output_tokens=o,api_calls=1,usd=float(usd),
              latency_seconds=elapsed,provider='DeepSeek Official API',model=manifest['model_id'],
              reserved_usd=float(maximum),cached_input_tokens=cached,reasoning_tokens=reasoning))
            return response
        def journal(name,item):
            path=folder/(name+'.jsonl')
            with path.open('a',encoding='utf-8') as f:f.write(canonical(item)+'\n')
            try:os.chmod(path,0o600)
            except OSError:pass
        llm=LLM(cfg,ledger,transport,count_messages,journal)
        hook=ProductionMemoryHook(owner,method,count_text,shared,manifest['memory_injection_tokens'])
        method_rows=[]
        for position,task_id in enumerate(manifest['task_ids']):
            before=hook.adapter.snapshot();before_trusted=tuple(hook._trusted);before_event=len(ledger.events)
            before_shared=len(shared.rows);before_hash=hook.adapter.snapshot_hash();started=monotonic_seconds()
            before_data=json.loads(before);before_count=len(before_data.get('strategies',[]))+len(before_data.get('basic_strategies',[]))+len(before_data.get('trajectories',[]))
            experiment='m6_'+uuid.uuid4().hex;ledger.task_id=task_id;task_holder['id']=task_id;ledger.phase='execution';llm.actor_messages=[]
            try:
                with bundle.world_factory(task_id,experiment) as world:
                    episode,_=bundle.standard_react(world,hook,llm,cfg)
                if method == TRAJECTORY_MEMORY:
                    retrieval = episode.memory_audit or {}
                    shared.record(Usage('retrieval',task_id,method,
                        latency_seconds=retrieval.get('search_seconds', 0.0)))
                    if retrieval.get('embedding_operations'):
                        shared.record(Usage('embedding',task_id,method,
                            latency_seconds=retrieval['embedding_seconds'],
                            model=retrieval['embedding_model']))
                view,audit=bundle.learning_view(episode,llm.actor_messages,owner)
                envelope={'episode':asdict(view),'audit':audit}
                formation,_=hook.update_actor_view(envelope,f'{owner}:{task_id}',task_id)
                # Hidden evaluator output is report-only and occurs after formation.
                tracker,report=bundle.official_evaluator(task_id,experiment)
                shared.record(Usage('official_evaluation',task_id,method))
                snapshot=hook.adapter.snapshot();task_usage=shared.summary()[before_shared:]
                snapshot_data=json.loads(snapshot);after_count=len(snapshot_data.get('strategies',[]))+len(snapshot_data.get('basic_strategies',[]))+len(snapshot_data.get('trajectories',[]))
                audit=episode.memory_audit or {};decisions=audit.get('decisions') or [];rejected=audit.get('rejected') or []
                rejected_ids={x.get('strategy_id') for x in rejected};accepted=[x for x in decisions if x.get('accepted')]
                actor_calls=sum(x['api_calls'] for x in task_usage if x['role'] in ('generator','actor'))
                row={'schema_version':'m6-unified-result-v1','protocol_id':protocol_id,
                     'method':method,'task_id':task_id,'seed':manifest['seeds'][0],'position':position+1,'formation':formation,
                     'rounds':len(episode.trajectory),'termination':episode.termination,
                     'retrieval_adaptation':audit,
                     'snapshot_before_sha256':before_hash,'snapshot_after_sha256':hook.adapter.snapshot_hash(),
                     'snapshot_changed':before_hash!=hook.adapter.snapshot_hash(),
                     'memory_storage_bytes':len(snapshot.encode('utf-8')),
                     'official_success_report_only':bool(tracker.success),
                     'official_checks':{'passed':tracker.pass_count,'failed':tracker.fail_count,'total':tracker.num_tests},
                     'usage':task_usage,'task_usd':sum(x['usd'] for x in task_usage),
                     'task_input_tokens':sum(x['input_tokens'] for x in task_usage),
                     'task_output_tokens':sum(x['output_tokens'] for x in task_usage),
                     'task_api_calls':sum(x['api_calls'] for x in task_usage),
                     'task_latency_seconds':sum(x['latency_seconds'] for x in task_usage),
                     'wall_seconds':monotonic_seconds()-started,
                     'official_success':bool(tracker.success),'update_committed':True,
                     'status':'completed','failure_reason':None,
                     'metrics':{'actor_calls':actor_calls,'provider_requests':actor_calls,
                       'input_tokens':sum(x['input_tokens'] for x in task_usage),
                       'output_tokens':sum(x['output_tokens'] for x in task_usage),
                       'cached_input_tokens':sum(x.get('cached_input_tokens',0) for x in task_usage),
                       'reasoning_tokens':sum(x.get('reasoning_tokens',0) for x in task_usage),
                       'api_cost_usd':sum(x['usd'] for x in task_usage),
                       'provider_latency_seconds':sum(x['latency_seconds'] for x in task_usage if x['provider']!='local'),
                       'wall_seconds':monotonic_seconds()-started},
                     'memory':{'snapshot_source_task_ids':list(manifest['task_ids'][:position+1]),
                       'snapshot_before_sha256':before_hash,'snapshot_after_sha256':hook.adapter.snapshot_hash(),
                       'snapshot_before_count':before_count,'snapshot_after_count':after_count,
                       'snapshot_after_bytes':len(snapshot.encode('utf-8')),
                       'formation_added':int(formation.get('added',0)),
                       'retrieval_count':len(decisions),'compatible':sum(x.get('status')=='Compatible' for x in decisions),
                       'conflict':sum(x.get('status')=='Conflict' for x in decisions),
                       'unknown':sum(x.get('status')=='Unknown' for x in decisions),
                       'injection_count':sum(x.get('strategy_id') not in rejected_ids for x in accepted),
                       'injected_ids':[x.get('strategy_id') for x in accepted if x.get('strategy_id') not in rejected_ids],
                       'injection_tokens':int(audit.get('context_tokens',0))}}
                if protocol_id=='m6-unified-baseline-v1':
                    from .unified_baseline import validate_unified_result_row
                    validate_unified_result_row(row)
                method_rows.append(row);_write(folder/f'task_{position:02d}.json',row);_write(folder/'snapshot.json',snapshot_data)
                _write(output/'results.json',all_rows+method_rows)
            except Exception as exc:
                if method == TRAJECTORY_MEMORY:
                    hook.adapter.restore(before)
                else:
                    hook.adapter=hook.adapter.restore(before,owner,hook.adapter.config,count_text,before_trusted)
                hook._trusted=list(before_trusted);stopped={'method':method,'task_id':task_id,'rolled_back':True,
                  'reason_type':type(exc).__name__,'reason':str(exc),'completed_tasks':len(all_rows)+len(method_rows),
                  'not_run_task_ids':manifest['task_ids'][position+1:],'schema_version':'m6-unified-result-v1',
                  'protocol_id':protocol_id,'seed':manifest['seeds'][0],'position':position+1,
                  'status':'failed','update_committed':False,'official_success':False}
                _write(folder/'stopped.json',stopped);_write(output/'stopped.json',stopped)
                raise
        all_rows.extend(method_rows);_write(folder/'method_summary.json',{'method':method,'tasks':len(method_rows),
          'usd':sum(r['task_usd'] for r in method_rows),'input_tokens':sum(r['task_input_tokens'] for r in method_rows),
          'output_tokens':sum(r['task_output_tokens'] for r in method_rows),
          'api_calls':sum(r['task_api_calls'] for r in method_rows),'storage_bytes':method_rows[-1]['memory_storage_bytes']})
    _write(output/'results.json',all_rows);_write(output/'run_summary.json',{'status':'COMPLETED','tasks':len(all_rows),
      'usd':sum(x.usd for x in shared.rows),'input_tokens':sum(x.input_tokens for x in shared.rows),
      'output_tokens':sum(x.output_tokens for x in shared.rows),'api_calls':sum(x.api_calls for x in shared.rows),
      'authorization_id':authorization_id})
    return all_rows


def run_authorized_smoke(manifest,bundle,output,authorization_id,runtime_configs):
    """Backward-compatible frozen five-method entry."""
    return run_authorized_methods(manifest,bundle,output,authorization_id,runtime_configs,
                                  methods=METHODS,protocol_id=manifest.get('protocol_id','m6-five-method-smoke'))
