import json
from appworld_formal50.v2_policy import ChatPolicy
from baselines.reasoningbank.providers import MemoryProviderMeter
from m6_memory_runner.metering import BudgetLedger
from sa_csem_pilot.verifier import MeteredVerifier

def test_verifier_usage_is_reserved_and_settled(tmp_path):
    plan={'model_id':'deepseek-flash','model_max_output_tokens':512,'input_usd_per_million':.3,
          'cached_input_usd_per_million':.006,'output_usd_per_million':1.2,'experiment_total_usd':2.0,
          'per_method_usd':1.0,'per_task_usd':.1,'execution_usd':.08,'memory_usd':.02,
          'role_caps_usd':{'actor':.08,'Judge':.01,'Extractor':.01},'model_max_input_tokens':24000}
    ledger=BudgetLedger(.1,1.,2.);meter=MemoryProviderMeter(ledger,'dev','CSEM Full',4,.02)
    calls=[]
    def recorded(**kwargs):
        calls.append(kwargs);return {'id':'fake','usage':{'prompt_tokens':100,'completion_tokens':20,'prompt_cache_hit_tokens':0},
            'choices':[{'message':{'content':json.dumps({'status':'Unknown','supporting_refs':['task'],'missing':['tool'],'conflicts':[],'reason':'missing'})}}]}
    policy=ChatPolicy(plan,tmp_path/'verifier.jsonl');policy.begin_task()
    verifier=MeteredVerifier(policy,recorded,meter,lambda messages:100,'deepseek-flash',512)
    assert verifier({'task':'public'})['status']=='Unknown'
    assert len(calls)==1 and len(ledger.rows)==1 and ledger.rows[0].role=='judge' and ledger.rows[0].usd>0
    events=[json.loads(x) for x in (tmp_path/'verifier.jsonl').read_text().splitlines()]
    assert {'request_started','usage_observed','cost_observed','semantic_verifier_response'}<=set(x['event'] for x in events)
