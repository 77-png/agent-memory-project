import json
import unittest

from csem.appworld_adapter import CSEMAppWorldAdapter, RuntimeConfig
from csem.strategy import abstract_strategies, adapt_strategy
from csem.task_contract import parse_public
from tests.csem.test_strategy_abstraction import current, trace
from tools.m6_parser_pair_preflight import run as run_pair


T1 = "Follow all the artists who have sung at least one song I have liked on Spotify."
T2 = "Unfollow all the artists who have not sung even a single song I have liked on Spotify."


class RelationalContractTests(unittest.TestCase):
    def facts(self, text):
        parsed = parse_public(text)
        self.assertEqual(parsed.issues, ())
        return {fact.path: fact.value for fact in parsed.facts}

    def test_positive_existential_relation(self):
        facts = self.facts(T1)
        self.assertEqual(facts["mutation.op"], "follow")
        self.assertEqual(facts["selection.relation"], "artist_performed_song")
        self.assertEqual(facts["selection.quantifier"], "exists")
        self.assertEqual(facts["selection.aggregate.cmp"], "ge")
        self.assertEqual(facts["selection.aggregate.value"], 1)

    def test_negative_zero_count_and_complement(self):
        facts = self.facts(T2)
        self.assertEqual(facts["mutation.op"], "unfollow")
        self.assertEqual(facts["selection.quantifier"], "zero")
        self.assertEqual(facts["selection.aggregate.cmp"], "eq")
        self.assertEqual(facts["selection.aggregate.value"], 0)
        self.assertEqual(facts["selection.operator"], "difference")
        self.assertEqual(facts["selection.scope"], "currently_followed_artists")

    def test_every_semantic_fact_has_actor_visible_span(self):
        parsed = parse_public(T2)
        self.assertFalse(parsed.issues)
        for fact in parsed.facts:
            self.assertGreater(fact.end, fact.start)
            self.assertTrue(T2[fact.start:fact.end])

    def test_ambiguous_negation_abstains(self):
        parsed = parse_public("Unfollow all the artists who may not have sung a song I liked on Spotify.")
        self.assertIn("unsupported_clause", parsed.issues)

    def test_missing_quantifier_abstains(self):
        parsed = parse_public("Unfollow all the artists who have not sung songs I have liked on Spotify.")
        self.assertTrue(parsed.issues)

    def test_wrong_relation_or_entity_abstains(self):
        for text in (
            "Unfollow all the albums which contain no liked song on Spotify.",
            "Unfollow all the artists who have not written even a single song I have liked on Spotify.",
        ):
            self.assertTrue(parse_public(text).issues)

    def test_boundary_case_and_punctuation_abstain(self):
        for text in (
            "Unfollow some artists who have not sung even a single song I have liked on Spotify.",
            T2[:-1],
            T2 + " Now.",
        ):
            self.assertTrue(parse_public(text).issues)

    def test_typed_adaptation_distinguishes_rule_requirements(self):
        records, _, _ = abstract_strategies(trace(task=T1))
        view, source_id = current(T2)
        decisions = {r.rule: adapt_strategy(r, view, source_id) for r in records}
        self.assertEqual(decisions["inspect_docs_before_use"].status, "Compatible")
        self.assertEqual(decisions["authenticate_before_operation"].status, "Unknown")
        self.assertIn("current_auth_precondition_unconfirmed",
                      decisions["authenticate_before_operation"].reasons)
        self.assertEqual(decisions["read_before_mutation"].status, "Compatible")
        self.assertEqual(decisions["verify_after_mutation"].status, "Compatible")
        audit = decisions["read_before_mutation"].binding_audit
        self.assertEqual(audit["entity_type"]["value"], "artist")
        self.assertEqual(audit["filters"]["value"]["selection.quantifier"], "zero")

    def test_offline_t1_to_t2_memory_application(self):
        adapter = CSEMAppWorldAdapter("relational-e2e", RuntimeConfig("CSEM Full"), len)
        formation = adapter.update(trace(task=T1))
        frozen_t1_snapshot = adapter.snapshot()
        context, audit = adapter.retrieve_audited(T2)
        self.assertEqual(formation["added"], 4)
        self.assertEqual(audit["accepted"], 3)
        self.assertEqual(len(audit["rejected"]), 1)
        self.assertGreater(audit["context_tokens"], 0)
        self.assertIn("Read the current source state before mutation", context)
        self.assertEqual(adapter.snapshot(), frozen_t1_snapshot)
        self.assertTrue(audit["continue_base_agent"])

    def test_old_snapshot_remains_conservatively_unverified(self):
        adapter = CSEMAppWorldAdapter("relational-old", RuntimeConfig("CSEM Full"), len)
        data = json.loads(adapter.snapshot())
        self.assertEqual(data["strategies"], [])

    def test_original_and_extended_parser_pair(self):
        result = run_pair()
        original, extended = result["arms"]
        self.assertTrue(result["same_initial_snapshot"])
        self.assertFalse(original["parse_acceptance"])
        self.assertEqual(original["accepted_memory_units"], 0)
        self.assertTrue(extended["parse_acceptance"])
        self.assertEqual(extended["accepted_memory_units"], 3)
        self.assertIsNone(extended["official_task_success"])


if __name__ == "__main__":
    unittest.main()
