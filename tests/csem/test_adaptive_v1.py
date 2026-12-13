from dataclasses import replace
from csem.evidence import Source,ActorView
from adaptive_csem.v1 import Claim,Unit,assess,pack

def claim(source,name):return Claim(name,source.content,source.id,source.digest(),0,len(source.content))
def setup(scope='tool'):
    strategy=Source('s','dev-1','public_documentation','Inspect current docs before using the API')
    target=Source('t','dev-2','public_documentation','spotify.search')
    sv=ActorView((strategy,),frozenset({'s'}));tv=ActorView((target,),frozenset({'t'}))
    unit=Unit(strategy.content,scope,(('tool_capability','spotify.search'),),(),(claim(strategy,'strategy'),))
    return unit,sv,tv,claim(target,'tool_capability')
def test_direct_supported_unit_and_whole_unit():
    u,s,t,c=setup();d=assess(u,s,t,(c,),source_task_id='dev-1',target_task_id='dev-2')
    assert d['accepted'] and pack([d],len,2)=='' and pack([d],len,100)==u.strategy
def test_tampered_missing_hidden_conflict_and_same_task():
    u,s,t,c=setup()
    for claims in ((),(replace(c,source_hash='a'*64),),(replace(c,value='wrong'),)):
        assert not assess(u,s,t,claims,source_task_id='dev-1',target_task_id='dev-2')['accepted']
    hidden=ActorView(t.sources,frozenset())
    assert not assess(u,s,hidden,(c,),source_task_id='dev-1',target_task_id='dev-2')['accepted']
    assert not assess(u,s,t,(c,),source_task_id='dev-1',target_task_id='dev-1')['accepted']
    assert not assess(replace(u,evidence=(replace(u.evidence[0],source_hash='a'*64),)),s,t,(c,),source_task_id='dev-1',target_task_id='dev-2')['accepted']
def test_tool_binding_is_not_dropped():
    u,s,t,c=setup();other=Source('x','dev-2','public_documentation','other.tool');v=ActorView((other,),frozenset({'x'}))
    assert assess(u,s,v,(claim(other,'tool_capability'),),source_task_id='dev-1',target_task_id='dev-2')['status']=='conflict'
