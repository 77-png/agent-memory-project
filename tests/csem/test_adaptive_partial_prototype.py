from dataclasses import replace
from csem.strategy import StrategyRecord
from csem.grounding import GroundedFact
from adaptive_csem.partial import assess,pack,SAFE_TEXT
import json
from pathlib import Path

def fixture():
    h='a'*64
    def fact(i,ep,step):return GroundedFact(i,'endpoint_attempt',{'endpoint':ep,'step':step,'order':0,'executed':True},'dev-task',h,'public.action',None,'b'*64,'actor_generated_action_hash')
    facts=(fact('p1','apis.api_docs.show',1),fact('p2','apis.spotify.search_song',2))
    record=StrategyRecord('r','inspect_docs_before_use',SAFE_TEXT,{'tool':None,'operation_class':'any'},('p1','p2'),'dev-task',h,'rule_supported',())
    return record,facts,h

def test_supported_generic_partial_admission_and_whole_unit():
    r,f,h=fixture();d=assess(r,f,trusted_record_hash=h,current_task_visible=True,current_public_docs_available=True)
    assert d.accepted and d.state=='partial_verified'
    assert pack([d],len,10)=='' and pack([d],len,200)==SAFE_TEXT

def test_mismatch_unverified_and_unknown_fail_closed():
    r,f,h=fixture()
    for bad in (replace(r,text='unsafe'),replace(r,applicability={'tool':'spotify','operation_class':'any'}),replace(r,abstraction_status='unknown'),replace(r,premises=('missing',))):
        assert not assess(bad,f,trusted_record_hash=h,current_task_visible=True,current_public_docs_available=True).accepted
    assert not assess(r,f,trusted_record_hash='c'*64,current_task_visible=True,current_public_docs_available=True).accepted
    assert not assess(r,f,trusted_record_hash=h,current_task_visible=True,current_public_docs_available=False).accepted
    assert not assess(r,f,trusted_record_hash=h,current_task_visible=False,current_public_docs_available=True).accepted
    assert not assess(r,(replace(f[0],record_hash='c'*64),f[1]),trusted_record_hash=h,current_task_visible=True,current_public_docs_available=True).accepted
    assert not assess(r,(replace(f[0],value={**f[0].value,'step':3}),f[1]),trusted_record_hash=h,current_task_visible=True,current_public_docs_available=True).accepted
    assert not assess(r,(replace(f[0],value={**f[0].value,'executed':False}),f[1]),trusted_record_hash=h,current_task_visible=True,current_public_docs_available=True).accepted

def test_real_development_snapshot_does_not_erase_tool_conditions():
    payload=json.loads(Path('artifacts/m6_engineering_expansion_20261114/csem_final_snapshot.json').read_text(encoding='utf8'))
    candidates=[x for x in payload['strategies'] if x['rule']=='inspect_docs_before_use']
    assert candidates
    for item in candidates:
        record=StrategyRecord(**{**item,'premises':tuple(item['premises']),'limitations':tuple(item['limitations'])})
        raw=payload['facts'].get(record.source_record_hash,[])
        facts=tuple(GroundedFact(**x) for x in raw)
        result=assess(record,facts,trusted_record_hash=record.source_record_hash,current_task_visible=True,current_public_docs_available=True)
        assert not result.accepted and result.reason=='task_specific_or_extra_conditions'
