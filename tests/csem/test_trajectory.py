import copy
from dataclasses import replace
import hashlib
import json
import unittest

from csem.abstraction import documentation_candidates
from csem.adaptation import CONFIGS
from csem.evidence import ActorView, Source
from csem.extraction import form_candidates, verify_extractor
from csem.pipeline import replay
from csem.schema import SchemaError
from csem.trajectory import bridge_learning_view

TASK = 'Follow all artists of all classical-genre songs in any of my playlists on Spotify.'


def envelope(instruction=TASK):
    obs = json.dumps(dict(app_name='spotify', api_name='follow_artist', description='Follow an artist.',
                          parameters=[], response_schemas={}))
    steps = [dict(output='not evidence', code='never_execute()', executed=True, observation=obs),
             dict(output='answer omitted', executed=True, observation='[not consumed by Actor; omitted]')]
    record = dict(instruction=instruction, trajectory=steps, termination='trace_end')
    sha = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return dict(episode=dict(task_id='historical', memory_audit={}, **record), audit=dict(
        task_id='historical', policy='actor-seen-v1', captured_returns_forwarded=False,
        host_termination_not_learned=True, instruction_actor_seen=True, record_sha256=sha,
        steps=[dict(step=1, observation_actor_seen=True, redacted_visible_observation_sha256=hashlib.sha256(obs.encode()).hexdigest()),
               dict(step=2, observation_actor_seen=False, redacted_visible_observation_sha256=None)]))


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.history = bridge_learning_view(envelope(), 'mock_history')
        self.current = bridge_learning_view(envelope(TASK.replace('classical', 'jazz')), 'mock_current')

    def run_pipeline(self, **kwargs):
        return replay(self.history, self.current, token_budget=3000, count_tokens=lambda s: len(s.encode()), byte_budget=20000, **kwargs)

    def test_complete_loop_rebinds(self):
        r = self.run_pipeline()
        self.assertTrue(r['context'])
        self.assertIn('jazz', r['context'])
        self.assertNotIn('classical', r['context'])
        self.assertEqual(r['decisions'][0]['status'], 'Compatible')

    def test_no_assistant_or_unconsumed_evidence(self):
        self.assertEqual(len(self.history.view.sources), 2)
        self.assertEqual(self.history.omitted_steps, (2,))
        self.assertNotIn('never_execute', str(self.history.view))

    def test_record_tamper(self):
        e = envelope(); e['episode']['instruction'] += ' changed'
        with self.assertRaises(SchemaError): bridge_learning_view(e, 'x')

    def test_observation_hash_tamper(self):
        e = envelope(); e['audit']['steps'][0]['redacted_visible_observation_sha256'] = '0' * 64
        with self.assertRaises(SchemaError): bridge_learning_view(e, 'x')

    def test_visibility_not_truthy(self):
        e = envelope(); e['audit']['steps'][0]['observation_actor_seen'] = 'true'
        with self.assertRaises(SchemaError): bridge_learning_view(e, 'x')

    def test_unseen_task(self):
        e = envelope(); e['audit']['instruction_actor_seen'] = False
        with self.assertRaises(SchemaError): bridge_learning_view(e, 'x')

    def test_unsafe_policy(self):
        e = envelope(); e['audit']['captured_returns_forwarded'] = True
        with self.assertRaises(SchemaError): bridge_learning_view(e, 'x')

    def test_namespaced_sources(self):
        self.assertNotEqual(self.history.task_source_id, self.current.task_source_id)

    def test_unknown_current_continues(self):
        current = bridge_learning_view(envelope('Do something else.'), 'unknown')
        r = replay(self.history, current, token_budget=3000, count_tokens=len, byte_budget=20000)
        self.assertFalse(r['context']); self.assertTrue(r['continue_base_agent'])
        self.assertEqual(r['decisions'][0]['status'], 'Unknown')

    def test_missing_history_fails_closed(self):
        history = replace(self.history, view=ActorView(self.history.view.sources, frozenset()))
        r = replay(history, self.current, token_budget=3000, count_tokens=len, byte_budget=20000)
        self.assertFalse(r['context']); self.assertEqual(r['decisions'][0]['status'], 'Unknown')

    def test_whole_unit_budget(self):
        r = replay(self.history, self.current, token_budget=1, count_tokens=len, byte_budget=20000)
        self.assertEqual(r['context'], '')

    def test_storage_cap(self):
        with self.assertRaises(SchemaError):
            replay(self.history, self.current, token_budget=1000, count_tokens=len, byte_budget=1)

    def test_costs_are_local_and_complete(self):
        costs = self.run_pipeline()['costs']
        for stage in ('formation_and_evidence', 'storage_write', 'retrieval', 'adaptation_and_compatibility', 'injection_packing'):
            self.assertGreaterEqual(costs[stage + '_seconds'], 0)
        self.assertEqual(costs['model_calls'], 0)
        self.assertGreater(costs['storage_snapshot_bytes'], 0)
        self.assertGreater(costs['active_memory_envelope_bytes'], costs['storage_snapshot_bytes'])

    def test_abstraction_separate_from_evidence(self):
        candidate = documentation_candidates(self.history)[0]
        source = self.history.view.get(candidate['source_id'])
        self.assertEqual(candidate['evidence_status'], 'source_supported')
        self.assertEqual(candidate['strategy_status'], 'Unknown')
        self.assertNotEqual(candidate['abstraction'], source.content[candidate['start']:candidate['end']])

    def test_mock_extractor_cannot_self_verify(self):
        proposal = form_candidates(self.history).entries[0].data
        proposal['strategy_units'][0]['text'] = 'Invented effective strategy with $genre.'
        class Mock:
            def propose(self, trajectory): return [proposal]
        entry, report = verify_extractor(self.history, Mock())[0]
        self.assertEqual(report.get('unit.directive').status, 'unknown')
        self.assertEqual(entry.data['state'], 'candidate')

    def test_mock_forbidden_source_fails(self):
        proposal = form_candidates(self.history).entries[0].data
        original = self.history.view.get(self.history.task_source_id)
        bad = replace(original, kind='hidden_score')
        history = replace(self.history, view=ActorView((bad,), frozenset({bad.id})))
        class Mock:
            def propose(self, trajectory): return [proposal]
        with self.assertRaises(SchemaError): verify_extractor(history, Mock())

    def test_unknown_formation_not_pass(self):
        h = bridge_learning_view(envelope('A complex unparsed task.'), 'complex')
        self.assertFalse(form_candidates(h).entries)
        self.assertTrue(form_candidates(h).findings)

    def test_safe_action_summary_no_arguments(self):
        e = envelope()
        e['episode']['trajectory'][0]['code'] = 'apis.spotify.login(password="mock-secret-never-retain")'
        record = {k:e['episode'][k] for k in ('instruction', 'trajectory', 'termination')}
        e['audit']['record_sha256'] = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        h = bridge_learning_view(e, 'action')
        self.assertEqual(h.actions[0]['endpoints'], ['apis.spotify.login'])
        self.assertNotIn('mock-secret-never-retain', str(h))
        self.assertEqual(h.actions[0]['status'], 'attempt_only')

    def test_hidden_document_not_candidate(self):
        h = replace(self.history, view=ActorView(self.history.view.sources, frozenset()))
        self.assertEqual(documentation_candidates(h), [])

    def test_wrong_document_shape_not_candidate(self):
        task = self.history.view.get(self.history.task_source_id)
        obs = Source('fake_doc', task.task_id, 'public_observation', '{"answer": "not documentation"}', 1)
        h = replace(self.history, view=ActorView((task,obs), frozenset({task.id,obs.id})))
        self.assertEqual(documentation_candidates(h), [])

    def test_mock_malformed_does_not_default_pass(self):
        class Mock:
            def propose(self, trajectory): return {'entries': 'parse failure'}
        with self.assertRaises(SchemaError): verify_extractor(self.history, Mock())


if __name__ == '__main__': unittest.main()
