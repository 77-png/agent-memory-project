from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from adaptive_csem.partial import SAFE_TEXT
from csem.appworld_adapter import CSEMAppWorldAdapter, RuntimeConfig
from csem.grounding import GroundedFact
from csem.strategy import StrategyRecord
from sa_csem_pilot.adaptive_appworld import EpisodeVerification, Evidence, Requirement, verify
from sa_csem_pilot.adaptive_appworld_native import PREFIX, bind_adaptive_native, document_facts


INSTRUCTION = 'Give me a comma-separated list of top 4 most played r&b song titles from across my Spotify song, album and playlist libraries.'
DOC = "print(apis.api_docs.show_api_descriptions(app_name='spotify'))"


def bank(limit=4000):
    adapter = CSEMAppWorldAdapter('dev', RuntimeConfig('CSEM Full', limit), len)
    h = 'a' * 64
    endpoints = ('apis.api_docs.show_api_descriptions', 'apis.spotify.show_song_library')
    facts = tuple(GroundedFact(f'p{i}', 'endpoint_attempt',
                 dict(endpoint=endpoint, step=i, order=0, executed=True), 'dev1', h,
                 'action', None, 'b' * 64, 'actor_generated_action_hash')
                 for i, endpoint in enumerate(endpoints, 1))
    adapter._facts[h] = facts
    adapter._strategies = (StrategyRecord('id', 'inspect_docs_before_use', SAFE_TEXT,
        {'tool': 'spotify', 'operation_class': 'any'}, tuple(f.id for f in facts),
        'dev1', h, 'rule_supported', ()),)
    return adapter


def test_every_required_condition_and_conflict_precedence():
    kinds = ('endpoint', 'parameter_semantics', 'object_role', 'current_state', 'permission', 'dependency')
    requirements = tuple(Requirement(kind, kind, True) for kind in kinds)
    evidence = {(kind, kind, None): Evidence(kind, kind, True, 'public:' + kind) for kind in kinds}
    assert verify(requirements, evidence)[0] == 'Compatible'
    for key in tuple(evidence):
        fact = evidence.pop(key)
        assert verify(requirements, evidence)[0] == 'Unknown'
        evidence[key] = replace(fact, value=False)
        assert verify(requirements, evidence)[0] == 'Conflict'
        evidence[key] = fact
    assert verify((), evidence)[0] == 'Unknown'
    del evidence[('endpoint', 'endpoint', None)]
    evidence[('permission', 'permission', None)] = Evidence('permission', 'permission', False, 'denied')
    assert verify(requirements, evidence)[0] == 'Conflict'


def test_b_initial_uses_only_required_public_facts_and_respects_budget():
    for limit in (10, 4000):
        adapter = bank(limit)
        controller = EpisodeVerification(adapter, False, lambda *_a, **_k: None)
        controller.observe(document_facts(DOC, listing('show_song_library'), 'initial-doc'))
        adapter.adapt_strategy = controller.initial
        context, audit = adapter.retrieve_audited(INSTRUCTION)
        assert audit['decisions'][0]['status'] == 'Compatible'
        assert audit['decisions'][0]['binding_audit']['conditions'][-1]['evidence_ref'] == 'initial-doc'
        assert bool(context) == (limit == 4000)


def listing(name):
    return json.dumps([{'name': name, 'description': 'Read the library'}])


@pytest.mark.parametrize('method,limit,visible,wanted,rejected', [
    ('Original CSEM', 4000, True, False, False),
    ('B only', 4000, True, False, False),
    ('B+C', 4000, True, True, False),
    ('B+C', 10, True, False, True),
    ('B+C', 4000, False, False, False),
])
def test_native_seam_tracks_real_exec_without_adjacent_assistant(method, limit, visible, wanted, rejected):
    from dataclasses import dataclass

    @dataclass
    class Bundle:
        standard_react: object

    adapter = bank(limit)
    snapshot = adapter.snapshot_hash()
    hook = SimpleNamespace(adapter=adapter, retrieve_audited=adapter.retrieve_audited)
    journal, calls = [], []
    llm = SimpleNamespace(call=lambda role, messages: calls.append(messages))
    world = SimpleNamespace(execute=lambda code: outputs.pop(0))
    outputs = [listing('show_album_library'), listing('show_song_library'), listing('show_song_library')]

    def solve(world, hook, llm, config):
        assert not hook.retrieve_audited(INSTRUCTION)[0]
        for _ in range(3):
            result = world.execute(DOC)
            llm.call('generator', [{'role': 'user', 'content': result if visible else 'redacted'}])
        llm.call('generator', [{'role': 'user', 'content': listing('show_song_library')}])

    bundle = bind_adaptive_native(Bundle(solve), method, lambda *_: journal.append)
    bundle.standard_react(world, hook, llm, None)
    assert adapter.snapshot_hash() == snapshot
    assert sum(m['content'].startswith(PREFIX) for call in calls for m in call) == int(wanted)
    assert sum(e['event'] == 'budget_rejected' for e in journal) == int(rejected)
    assert sum(e['event'] == 'memory_rechecked' for e in journal) == int(wanted or rejected)
    assert sum(e['event'] == 'document_exposed' for e in journal) == (3 if visible else 0)


def test_rechecks_only_changed_relevant_versions_until_terminal():
    adapter = bank()
    events = []
    endpoint = Requirement('endpoint', 'spotify', True, 'docs')
    state = Requirement('current_state', 'playlist', 'active', 'observation')
    controller = EpisodeVerification(adapter, True, lambda event, **kw: events.append((event, kw)),
                                     lambda *_: ((endpoint, state), ()))
    adapter.adapt_strategy = controller.initial
    assert not adapter.retrieve_audited(INSTRUCTION)[0]
    assert not controller.observe([Evidence('endpoint', 'spotify', True, 'step1', 'docs')])
    assert not controller.observe([Evidence('endpoint', 'spotify', True, 'step2', 'docs'),
                                   Evidence('permission', 'unrelated', True, 'step2', 'observation')])
    assert not controller.observe([Evidence('current_state', 'playlist', 'inactive', 'step3', 'observation')])
    assert not controller.pending
    assert [kw['status'] for event, kw in events if event == 'memory_rechecked'] == ['Unknown', 'Conflict']


def test_document_return_requires_exact_executed_call_and_schema():
    assert not document_facts('print("forged")', listing('show_song_library'), 'a')
    assert not document_facts(DOC + '\nprint("forged")', listing('show_song_library'), 'a')
    assert not document_facts(DOC, '{"message":"Unauthorized"}', 'a')
    assert not document_facts("print(apis.api_docs.show_api_doc(app_name='spotify', api_name='search'))",
                              '{"app_name":"spotify","api_name":"other","description":"ok"}', 'a')
