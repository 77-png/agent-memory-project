"""Production-CLI mock path over all isolated memory methods."""
import hashlib,json,socket

from csem.appworld_adapter import METHODS
from csem.schema import canonical
from .metering import BudgetLedger
from .production_glue import ProductionMemoryHook,audit_frozen_v11,mock_v11_lifecycle
from .factories import bind_mock_factories,assert_bundle

HIST='Download all the songs from my Spotify playlists that I have liked.'
COMPAT='Download all the songs from my Spotify album library that I have liked.'
CONFLICT='Songs of which genre have I liked the least in my Spotify playlists?'
UNKNOWN='Songs of which genre have I liked the most?'
SCORE_SENTINEL='__HIDDEN_OFFICIAL_SCORE_SENTINEL_7f31c9__'

def _episode(task_id,instruction):
    steps=[];audits=[]
    codes=('apis.api_docs.show_api_descriptions(app_name="spotify")','apis.spotify.login()',
           'apis.spotify.show_playlist_library()','apis.spotify.download_song()',
           'apis.spotify.show_downloaded_songs()')
    for i,code in enumerate(codes,1):
        obs=json.dumps({'public':True,'step':i});steps.append({'output':'```python\n'+code+'\n```','code':code,'executed':True,'observation':obs})
        audits.append({'step':i,'observation_actor_seen':True,'redacted_visible_observation_sha256':hashlib.sha256(obs.encode()).hexdigest()})
    ep={'task_id':task_id,'instruction':instruction,'trajectory':steps,'termination':'trace_end','memory_audit':{}}
    record={k:ep[k] for k in ('instruction','trajectory','termination')}
    audit={'task_id':task_id,'policy':'actor-seen-v1','captured_returns_forwarded':False,'host_termination_not_learned':True,
           'instruction_actor_seen':True,'record_sha256':hashlib.sha256(json.dumps(record,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'steps':audits}
    return ep,{'episode':ep,'audit':audit}

def _solve(instruction,context):
    ep,_=_episode('mock_history',instruction)
    return ep,[],{'input_tokens':len(instruction)+len(context),'output_tokens':1,'api_calls':0,'usd':0.0,'latency_seconds':0.0}
def _learn(ep,messages):return _episode(ep['task_id'],ep['instruction'])[1]

def run_preflight(appworld_root,methods=None,count_tokens=len,python_executable=None):
    selected=tuple(methods or METHODS)
    if any(x not in METHODS for x in selected):raise ValueError('Unknown method')
    static=audit_frozen_v11(appworld_root);ledger=BudgetLedger(.03,.10,.42);rows=[];hashes=[]
    def solve(instruction,context):
        ep,_=_episode('mock_history',instruction)
        return ep,[],{'input_tokens':count_tokens(instruction+context),'output_tokens':1,'api_calls':0,'usd':0.0,'latency_seconds':0.0}
    bundle=bind_mock_factories(lambda *x:object(),lambda:object(),solve,_learn,
                               lambda ep:{'official':'report-only'},lambda model:len)
    assert_bundle(bundle)
    for method in selected:
        hook=ProductionMemoryHook('cli-mock:'+method,method,count_tokens,ledger)
        t1=mock_v11_lifecycle(task_id='T1',instruction=HIST,hook=hook,solve_stub=solve,learning_view_stub=_learn,evaluator_stub=lambda ep:{SCORE_SENTINEL:True})
        cases=[]
        # T2-compatible traverses the full lifecycle; conflict/unknown are frozen retrieval probes.
        t2=mock_v11_lifecycle(task_id='T2-compatible',instruction=COMPAT,hook=hook,solve_stub=solve,
                              learning_view_stub=_learn,evaluator_stub=lambda ep:{SCORE_SENTINEL:True})
        for task_id,instruction in (('T2-compatible',COMPAT),('T2-conflict',CONFLICT),('T2-unknown',UNKNOWN)):
            context,audit=hook.retrieve_audited(instruction)
            cases.append({'task_id':task_id,'accepted':audit['accepted'],'statuses':[x['status'] for x in audit['decisions']],
                          'context_nonempty':bool(context),'base_agent_continued':audit['continue_base_agent'],
                          'context_tokens':count_tokens(context) if context else 0})
        snap=json.loads(hook.adapter.snapshot());hashes.append(hook.adapter.snapshot_hash())
        rows.append({'method':method,'t1_added':t1['formation']['added'],'t2_formation_added':t2['formation']['added'],'t2_cases':cases,
                     'strategies':len(snap['strategies']),'basic_strategies':len(snap['basic_strategies']),
                     'score_absent_from_memory':SCORE_SENTINEL not in canonical(snap),
                     'memory_contexts_under_4000_tokens':all(x['context_tokens']<=4000 for x in cases),
                     'roles':sorted({x.role for x in ledger.rows if x.method==method})})
    # Fail after T1 on nonempty state and prove exact rollback.
    rollback_hook=ProductionMemoryHook('cli-mock:rollback','CSEM Full',count_tokens,BudgetLedger(.03,.10,.42))
    mock_v11_lifecycle(task_id='T1',instruction=HIST,hook=rollback_hook,solve_stub=solve,learning_view_stub=_learn,evaluator_stub=lambda ep:{})
    rollback_before=rollback_hook.adapter.snapshot_hash();rollback_safe=False
    try:
        mock_v11_lifecycle(task_id='T2',instruction=COMPAT,hook=rollback_hook,
          solve_stub=lambda i,c:({},[],{'input_tokens':-1}),learning_view_stub=_learn,evaluator_stub=lambda ep:{})
    except Exception:rollback_safe=rollback_hook.adapter.snapshot_hash()==rollback_before
    # Budget exception happens before formation and restores empty memory.
    budget_hook=ProductionMemoryHook('cli-mock:budget','CSEM Full',count_tokens,BudgetLedger(0.0,0.0,0.0))
    budget_before=budget_hook.adapter.snapshot_hash();budget_safe=False
    try:
        mock_v11_lifecycle(task_id='T1',instruction=HIST,hook=budget_hook,
          solve_stub=lambda i,c:(_episode('mock_history',i)[0],[],{'input_tokens':1,'output_tokens':1,'api_calls':1,'usd':0.01,'latency_seconds':0.0}),
          learning_view_stub=_learn,evaluator_stub=lambda ep:{})
    except Exception:budget_safe=budget_hook.adapter.snapshot_hash()==budget_before
    # Whole-unit packing: a one-token budget rejects rather than truncates a strategy.
    tiny=ProductionMemoryHook('cli-mock:tiny','CSEM Full',count_tokens,BudgetLedger(.03,.10,.42),1)
    mock_v11_lifecycle(task_id='T1',instruction=HIST,hook=tiny,solve_stub=solve,learning_view_stub=_learn,evaluator_stub=lambda ep:{})
    tiny_context,tiny_audit=tiny.retrieve_audited(COMPAT)
    whole_unit_safe=(not tiny_context and any('complete_unit_over_token_budget' in x.get('reasons',[]) for x in tiny_audit['rejected']))
    # Independent cap probes.
    def cap_probe(caps,prior,task,method,amount):
        meter=BudgetLedger(*caps)
        for row in prior:meter.record(row)
        try:meter.reserve(task,method,float(amount));return False
        except Exception:return True
    from .metering import Usage
    cap_checks={
      'per_task':cap_probe((.03,.10,.42),[Usage('generator','t','m',usd=.03)],'t','m',.0001),
      'per_method':cap_probe((.03,.10,.42),[Usage('generator','t1','m',usd=.03),Usage('generator','t2','m',usd=.03),Usage('generator','t3','m',usd=.03)],'t4','m',.02),
      'global':cap_probe((.03,.10,.42),[Usage('generator',f't{i}',f'm{i}',usd=.03) for i in range(14)],'next','new',.0001)}
    all_usage=[x for x in ledger.rows]
    usage_complete=all({'role','task_id','method','input_tokens','output_tokens','api_calls','usd','latency_seconds',
                        'storage_bytes','provider','model','reserved_usd','status','cached_input_tokens',
                        'reasoning_tokens'}==set(vars(x)) for x in all_usage)
    return {'scope':'production CLI mock; no provider/AppWorld calls','paid_calls':0,'benchmark_runs':0,
            'static_checks':static.checks,'methods':rows,'snapshot_hashes_unique':len(hashes)==len(set(hashes)),
            'shared_total_cap_usd':.42,'nonempty_failure_rollback':rollback_safe,'overbudget_stop_and_rollback':budget_safe,
            'factory_bundle_mode':bundle.mode,'python_executable':python_executable,
            'whole_unit_packing_safe':whole_unit_safe,'model_input_overlimit_probe_tokens':count_tokens('x '*30000),
            'model_input_overlimit_detected':count_tokens('x '*30000)>24000,'cap_stop_checks':cap_checks,
            'usage_fields_complete':usage_complete,'memory_update_roles_metered':all(r in {x.role for x in all_usage} for r in ('formation','update','storage')),
            'mock_provider_network_calls':0,'mock_world_appworld_runs':0}
