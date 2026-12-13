import hashlib
import json
import unittest
from dataclasses import replace

from csem.appworld_adapter import CSEMAppWorldAdapter, RoleMeter, RuntimeConfig
from csem.evidence import ActorView, Source
from csem.grounding import ground_trajectory
from csem.schema import SchemaError
from csem.strategy import abstract_strategies, adapt_strategy, verify_strategy, StrategyRecord
from csem.trajectory import bridge_learning_view

TASK = 'Download all the songs from my Spotify playlists that I have liked.'


def trace(task=TASK, codes=None):
    codes = codes or [
        'apis.api_docs.show_api_descriptions(app_name="spotify")',
        'apis.spotify.login(username="u", password="[credential redacted]")',
        'apis.spotify.show_playlist_library()',
        'apis.spotify.download_song(song_id="historical-id")',
        'apis.spotify.show_downloaded_songs()',
    ]
    steps, audits = [], []
    for i, code in enumerate(codes, 1):
        obs = json.dumps({'step': i, 'public': True})
        steps.append(dict(output='```python\n'+code+'\n```', code=code, executed=True, observation=obs))
        audits.append(dict(step=i, observation_actor_seen=True,
                           redacted_visible_observation_sha256=hashlib.sha256(obs.encode()).hexdigest()))
    record = dict(instruction=task, trajectory=steps, termination='trace_end')
    sha = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    envelope = dict(episode=dict(task_id='history', memory_audit={}, **record), audit=dict(
        task_id='history', policy='actor-seen-v1', captured_returns_forwarded=False,
        host_termination_not_learned=True, instruction_actor_seen=True, record_sha256=sha, steps=audits))
    return bridge_learning_view(envelope, 'strategy-test')


def current(text):
    source = Source('current_task', 'current', 'public_task', text)
    return ActorView((source,), frozenset({source.id})), source.id


class GroundingAndAbstractionTests(unittest.TestCase):
    def test_grounding_keeps_endpoint_not_arguments(self):
        facts, issues = ground_trajectory(trace())
        self.assertFalse(issues)
        wire = str(facts)
        self.assertIn('apis.spotify.download_song', wire)
        self.assertNotIn('historical-id', wire)
        self.assertNotIn('password', wire)

    def test_supported_rules_are_nonverbatim(self):
        records, facts, _ = abstract_strategies(trace())
        rules = {r.rule for r in records}
        self.assertEqual(rules, {'inspect_docs_before_use', 'authenticate_before_operation',
                                 'read_before_mutation', 'verify_after_mutation'})
        self.assertTrue(all(verify_strategy(r, facts)[0] == 'rule_supported' for r in records))
        self.assertTrue(all(r.text not in TASK for r in records))

    def test_wrong_order_does_not_support_read_before_mutation(self):
        h = trace(codes=['apis.spotify.download_song()', 'apis.spotify.show_playlist_library()'])
        records, _, _ = abstract_strategies(h)
        self.assertNotIn('read_before_mutation', {r.rule for r in records})

    def test_tampered_premise_is_unknown(self):
        records, facts, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'read_before_mutation')
        self.assertEqual(verify_strategy(replace(r, premises=('missing',)), facts)[0], 'unknown')

    def test_llm_style_assertion_cannot_self_verify(self):
        records, facts, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'read_before_mutation')
        forged = replace(r, text='Always reuse historical-id.', abstraction_status='rule_supported', premises=('missing',))
        self.assertEqual(verify_strategy(forged, facts)[0], 'unknown')

    def test_non_same_task_compatible_transfer(self):
        records, _, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'read_before_mutation')
        view, sid = current('Follow all artists of all jazz-genre songs in any of my playlists on Spotify.')
        d = adapt_strategy(r, view, sid)
        self.assertEqual(d.status, 'Compatible'); self.assertTrue(d.accepted)

    def test_tool_conflict(self):
        records, _, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'read_before_mutation')
        view, sid = current('\n'.join(['Tool: phone.', 'Operation: add.']))
        d = adapt_strategy(r, view, sid)
        self.assertEqual(d.status, 'Conflict'); self.assertFalse(d.accepted)

    def test_missing_operation_unknown(self):
        records, _, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'read_before_mutation')
        view, sid = current('Tool: spotify.')
        d = adapt_strategy(r, view, sid)
        self.assertEqual(d.status, 'Unknown'); self.assertFalse(d.accepted)

    def test_query_conflicts_with_mutation_strategy(self):
        records, _, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'read_before_mutation')
        view, sid = current('Songs of which genre have I liked the most in my Spotify song library?')
        self.assertEqual(adapt_strategy(r, view, sid).status, 'Conflict')

    def test_auth_requires_current_precondition(self):
        records, _, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'authenticate_before_operation')
        view, sid = current('Download all the songs from my Spotify song library that I have liked.')
        self.assertEqual(adapt_strategy(r, view, sid).status, 'Unknown')

    def test_binding_audit_covers_typed_roles(self):
        records, _, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'read_before_mutation')
        view, sid = current('Download all the songs from my Spotify song library that I have liked.')
        audit=adapt_strategy(r,view,sid).binding_audit
        self.assertEqual(set(audit), {'entity_type','target_set','filters','tool_preconditions',
                                      'operation_order','temporal_constraints','task_specific_constants'})
        self.assertEqual(audit['task_specific_constants']['policy'],'never_transfer_historical_values')

    def test_explicit_order_conflict(self):
        records, _, _ = abstract_strategies(trace())
        r = next(x for x in records if x.rule == 'read_before_mutation')
        view,sid=current('\n'.join(['Tool: spotify.','Operation: add.','Order: ["add","filter"].']))
        d=adapt_strategy(r,view,sid)
        self.assertEqual(d.status,'Conflict'); self.assertIn('operation_order_conflict',d.reasons)

    def test_evidence_ablation_changes_acceptance_not_status(self):
        records,_,_=abstract_strategies(trace())
        r=replace(next(x for x in records if x.rule=='read_before_mutation'),abstraction_status='unknown')
        view,sid=current('Download all the songs from my Spotify song library that I have liked.')
        full=adapt_strategy(r,view,sid); ablated=adapt_strategy(r,view,sid,evidence_validation=False)
        self.assertEqual(full.status,'Unknown'); self.assertFalse(full.accepted)
        self.assertEqual(ablated.status,'Unknown'); self.assertTrue(ablated.accepted)


class AdapterTests(unittest.TestCase):
    def adapter(self, method='CSEM Full', budget=4000):
        return CSEMAppWorldAdapter('owner', RuntimeConfig(method, memory_context_tokens=budget), len)

    def test_update_retrieve_snapshot_isolation(self):
        a = self.adapter(); result = a.update(trace()); before = a.snapshot_hash()
        context, audit = a.retrieve_audited('Follow all artists of all jazz-genre songs in any of my playlists on Spotify.')
        self.assertGreater(result['added'], 0); self.assertTrue(context)
        self.assertEqual(before, a.snapshot_hash()); self.assertTrue(audit['continue_base_agent'])

    def test_unknown_does_not_stop_agent(self):
        a = self.adapter(); a.update(trace())
        context, audit = a.retrieve_audited('Unparsed current task.')
        self.assertEqual(context, ''); self.assertTrue(audit['continue_base_agent'])

    def test_whole_strategy_budget(self):
        a = self.adapter(budget=1); a.update(trace())
        context, audit = a.retrieve_audited('Follow all artists of all jazz-genre songs in any of my playlists on Spotify.')
        self.assertEqual(context, ''); self.assertTrue(any('complete_unit_over_token_budget' in x['reasons'] for x in audit['rejected']))

    def test_basic_strategy_not_impersonated(self):
        a = self.adapter('Basic Strategy Memory'); result = a.update(trace())
        context,audit=a.retrieve_audited(TASK)
        self.assertEqual(result['added'], 1); self.assertTrue(context)
        self.assertNotIn('applicability',context); self.assertEqual(audit['accepted'],1)

    def test_basic_snapshot_roundtrip(self):
        a=self.adapter('Basic Strategy Memory'); h=trace(); a.update(h)
        restored=CSEMAppWorldAdapter.restore(a.snapshot(),'owner',a.config,len,(h,))
        self.assertEqual(restored.snapshot_hash(),a.snapshot_hash())

    def test_extended_public_grammar(self):
        records,_,_=abstract_strategies(trace())
        r=next(x for x in records if x.rule=='read_before_mutation')
        cases=[
            ('Make me a Spotify playlist called "X" containing only the highest-rated song from each of my playlists.','Compatible'),
            ('Songs of which genre have I liked the least in my Spotify album library?','Conflict'),
            ('Make a new public playlist from all my liked songs from my Spotify song, album and playlist libraries, and share its URL with my wife via phone text message.','Compatible')]
        for text,expected in cases:
            view,sid=current(text); self.assertEqual(adapt_strategy(r,view,sid).status,expected)

    def test_no_memory_stays_empty(self):
        a = self.adapter('No Memory'); a.update(trace())
        self.assertEqual(a.retrieve_audited(TASK)[0], '')

    def test_role_meter_caps(self):
        meter = RoleMeter(1, .01); meter.record('mock_model', latency_seconds=0.0, api_calls=1, usd=.01)
        with self.assertRaises(SchemaError): meter.record('mock_model', latency_seconds=0.0, api_calls=1)

    def test_restore_requires_matching_trusted_trace(self):
        a=self.adapter(); h=trace(); a.update(h)
        restored=CSEMAppWorldAdapter.restore(a.snapshot(),'owner',a.config,len,(h,))
        self.assertEqual(restored.snapshot_hash(),a.snapshot_hash())
        with self.assertRaises(SchemaError):
            CSEMAppWorldAdapter.restore(a.snapshot(),'owner',a.config,len,())


if __name__ == '__main__': unittest.main()
