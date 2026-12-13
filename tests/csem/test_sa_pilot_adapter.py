from types import SimpleNamespace
from csem.appworld_adapter import CSEMAppWorldAdapter,RuntimeConfig
from csem.evidence import Source,ActorView
from csem.grounding import GroundedFact
from csem.strategy import StrategyRecord
from sa_csem_pilot.adapter import bind_original_adapter

def test_original_store_and_packer_call_verifier_and_preserve_tool_binding():
    adapter=CSEMAppWorldAdapter('dev',RuntimeConfig('CSEM Full'),len)
    h='a'*64
    def fact(i,ep,n):return GroundedFact(i,'endpoint_attempt',{'endpoint':ep,'step':n,'order':0,'executed':True},'dev1',h,'action',None,'b'*64,'actor_generated_action_hash')
    facts=(fact('x','apis.api_docs.show',1),fact('y','apis.spotify.search',2))
    record=StrategyRecord('id','inspect_docs_before_use','Inspect current public API documentation before using task-relevant application APIs.',{'tool':'spotify','operation_class':'any'},('x','y'),'dev1',h,'rule_supported',())
    adapter._strategies=(record,);adapter._facts[h]=facts
    calls=[]
    def verifier(payload):
        calls.append(payload);return {'status':'Applicable','supporting_refs':['tool:spotify'],'missing':[],'conflicts':[],'reason':'recorded'}
    bind_original_adapter(adapter,verifier,lambda _: {'spotify':{'endpoints':['search']}})
    context,audit=adapter.retrieve_audited('Find the requested public information')
    assert calls and audit['accepted']==1 and 'Inspect current public API' in context
    bind_original_adapter(adapter,verifier,lambda _: {})
    context,audit=adapter.retrieve_audited('Find the requested public information')
    assert context=='' and audit['accepted']==0 and audit['rejected'][0]['reasons']==('current_tool_capability_unconfirmed',)
