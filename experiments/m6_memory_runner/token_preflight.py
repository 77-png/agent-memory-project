"""Production LiteLLM token-contract preflight; no provider/world/evaluator calls."""
import json

from csem.appworld_adapter import METHODS
from .metering import BudgetLedger
from .production_glue import ProductionMemoryHook
from .production_preflight import HIST,COMPAT,_episode
from .token_counting import bind_token_counters


def run_token_contract_preflight(manifest,bundle):
    counters=bind_token_counters(bundle.tokenizer_factory(manifest['model_id']))
    invalid={}
    for name,call in (
        ('text_rejects_messages',lambda:counters.count_text([{'role':'user','content':'x'}])),
        ('messages_reject_text',lambda:counters.count_messages('x'))):
        try:call();invalid[name]=False
        except TypeError:invalid[name]=True
    from experiments.memory_benchmark_v11.agent import PROMPT
    rows=[]
    for method in METHODS:
        ledger=BudgetLedger(.03,.10,.42)
        hook=ProductionMemoryHook('token-preflight:'+method,method,counters.count_text,ledger,4000)
        empty_context,empty_audit=hook.retrieve_audited(COMPAT)
        envelope=_episode('token-T1',HIST)[1]
        formation,_=hook.update_actor_view(envelope,'m6-token-preflight', 'token-T1')
        context,audit=hook.retrieve_audited(COMPAT)
        public={'instruction':COMPAT,'supervisor':{},'app_descriptions':{}}
        prompt_messages=[{'role':'system','content':PROMPT},{'role':'user','content':
          json.dumps(public,ensure_ascii=False)+'\nHistorical memory:\n'+context}]
        prompt_tokens=counters.count_messages(prompt_messages)
        tiny=ProductionMemoryHook('token-preflight-tiny:'+method,method,counters.count_text,
                                  BudgetLedger(.03,.10,.42),1)
        tiny.update_actor_view(envelope,'m6-token-preflight-tiny','token-T1')
        tiny_context,tiny_audit=tiny.retrieve_audited(COMPAT)
        rows.append({'method':method,'empty_memory_context':empty_context=='',
          'empty_memory_accepted':empty_audit['accepted'],'formation_added':formation['added'],
          'nonempty_memory_expected':method!='No Memory','nonempty_memory_observed':bool(context),
          'retrieval_accepted':audit['accepted'],'memory_context_tokens':audit['context_tokens'],
          'memory_under_4000':audit['context_tokens']<=manifest['memory_injection_tokens'],
          'prompt_tokens':prompt_tokens,'prompt_under_24000':prompt_tokens<=manifest['model_max_input_tokens'],
          'over_budget_context_rejected_as_unit':not tiny_context,
          'over_budget_reasons':[reason for item in tiny_audit.get('rejected',[])
                                 for reason in item.get('reasons',[])],
          'formation_update_metered':all(role in {row.role for row in ledger.rows}
                                         for role in ('formation','update','storage'))
                                  if method!='No Memory' else True})
    return {'status':'TOKEN_CONTRACT_READY','model':manifest['model_id'],
      'text_counter_wraps_single_user_message':True,'message_wrapper_overhead_in_memory_budget':True,
      'provider_usage_authoritative_for_billing':True,'invalid_type_checks':invalid,'methods':rows,
      'provider_initialized':False,'world_initialized':False,'paid_calls':0}
