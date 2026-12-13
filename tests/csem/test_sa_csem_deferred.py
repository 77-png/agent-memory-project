from csem.appworld_adapter import CSEMAppWorldAdapter, RuntimeConfig
from csem.grounding import GroundedFact
from csem.strategy import StrategyRecord
from sa_csem_pilot.deferred import DeferredVerification, actor_visible_document


def test_deferred_public_document_and_single_injection():
    adapter = CSEMAppWorldAdapter('dev', RuntimeConfig('CSEM Full'), len)
    h = 'a' * 64
    def fact(i, endpoint, step):
        return GroundedFact(i, 'endpoint_attempt', {'endpoint': endpoint, 'step': step, 'order': 0,
            'executed': True}, 'dev1', h, 'action', None, 'b' * 64, 'actor_generated_action_hash')
    adapter._facts[h] = (fact('x', 'apis.api_docs.show', 1), fact('y', 'apis.spotify.search', 2))
    record = StrategyRecord('id', 'inspect_docs_before_use', 'Inspect current public documentation.',
                            {'tool': 'spotify', 'operation_class': 'any'}, ('x', 'y'),
                            'dev1', h, 'rule_supported', ())
    adapter._strategies = (record,)
    calls = []
    def verifier(payload):
        calls.append(payload)
        return {'status': 'Applicable', 'supporting_refs': ['tool:spotify'], 'missing': [],
                'conflicts': [], 'reason': 'fixture'}
    controller = DeferredVerification(adapter, verifier)
    adapter.adapt_strategy = controller.initial
    context, audit = adapter.retrieve_audited('Find the requested public information')
    assert not context and audit['accepted'] == 0 and not calls
    messages = [{'role': 'assistant', 'content': '```python\nprint(apis.api_docs.show_api_descriptions(app_name="spotify"))\n```'},
                {'role': 'user', 'content': 'apis.spotify.search: Search for a song.'}]
    injected = controller.before_actor_call(messages)
    assert 'Inspect current public documentation.' in injected[-1]['content'] and len(calls) == 1
    assert controller.before_actor_call(messages) == messages and len(calls) == 1


def test_unrelated_or_unprinted_evidence_is_not_used():
    assert actor_visible_document([{'role': 'assistant', 'content': '```python\napis.api_docs.show_api_descriptions(app_name="spotify")\n```'},
                                   {'role': 'user', 'content': 'apis.spotify.search'}]) is None
    assert actor_visible_document([{'role': 'assistant', 'content': '```python\nprint(apis.api_docs.show_api_descriptions(app_name="spotify"))\n```'},
                                   {'role': 'user', 'content': 'No public endpoints found'}]) is None
