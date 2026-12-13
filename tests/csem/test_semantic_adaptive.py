import json
from csem.evidence import Source,ActorView
from adaptive_csem.semantic import Memory,form,retrieve,verify,inject

def view(*sources):return ActorView(tuple(sources),frozenset(x.id for x in sources))
def test_recorded_verifier_compatible_and_conditions():
    src=Source('s','dev-1','public_documentation','spotify: inspect docs before using API')
    task=Source('t','dev-2','public_task','Find the latest playlist')
    doc=Source('d','dev-2','public_documentation','spotify search available')
    m=Memory('m',src.content,'dev-1',('s',),'spotify',('spotify search',),(1.,0.))
    assert form(m,view(src))==m and retrieve((1.,0.),[m])==(m,)
    def verifier(**kw):return json.dumps(dict(status='Applicable',preconditions=['search'],supported_refs=['d'],missing=[],conflicts=[],rationale='public docs'))
    d=verify(m,view(src),view(task,doc),'dev-2',verifier)
    assert d['accepted'] and inject([d],len,3)=='' and inject([d],len,200)==m.text

def test_invalid_references_conflicts_missing_and_tool_do_not_inject():
    s=Source('s','dev-1','public_documentation','spotify safe guidance');t=Source('t','dev-2','public_task','task')
    d=Source('d','dev-2','public_documentation','spotify search');m=Memory('m',s.content,'dev-1',('s',),'spotify',('spotify search',),(1.,))
    for status,refs,missing,conflicts in [('Applicable',['fake'],[],[]),('Applicable',['d'],['unknown'],[]),('Conflict',['d'],[],['conflict'])]:
        v=lambda **kw:json.dumps(dict(status=status,preconditions=[],supported_refs=refs,missing=missing,conflicts=conflicts,rationale='x'))
        assert not verify(m,view(s),view(t,d),'dev-2',v)['accepted']
    assert not verify(m,view(s),view(t),'dev-2',lambda **kw:'{}')['accepted']
    assert not verify(m,view(s),view(t,d),'dev-2',lambda **kw:'bad json')['accepted']
