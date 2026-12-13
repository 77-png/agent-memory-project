import hashlib
import json
from pathlib import Path
import unittest

from csem.appworld_adapter import CSEMAppWorldAdapter, RuntimeConfig
from csem.benchmark import AppWorldBenchmarkAdapter, EpisodeEnvelope
from csem.common_result import CommonTaskResult
from csem.parser_registry import (APPWORLD_PARSER_REGISTRY, ContractParser,
                                  ContractParserRegistry)
from csem.schema import SchemaError, canonical
from csem.task_contract import Parsed
from csem.trajectory import bridge_learning_view
from tests.csem.test_strategy_abstraction import TASK, trace
from tests.csem.test_trajectory import envelope


class ParserRegistryTests(unittest.TestCase):
    def test_appworld_parser_is_explicit_and_no_cross_benchmark_fallback(self):
        registry = APPWORLD_PARSER_REGISTRY
        self.assertEqual(registry.benchmark_ids(), ("appworld",))
        self.assertEqual(registry.get("appworld").source_sha256,
                         hashlib.sha256(Path("csem/task_contract.py").read_bytes()).hexdigest())
        self.assertFalse(registry.parse("appworld", TASK).issues)
        with self.assertRaises(SchemaError):
            registry.parse("alfworld", "put a book in a desk")

    def test_independent_benchmark_parser(self):
        calls = []
        def parse(text):
            calls.append(text)
            return Parsed((), ("alfworld_fixture_only",))
        registry = ContractParserRegistry((ContractParser("alfworld", "alf-test-v1", parse),))
        result = registry.parse("alfworld", "public goal")
        self.assertEqual(result.issues, ("alfworld_fixture_only",))
        self.assertEqual(calls, ["public goal"])
        with self.assertRaises(SchemaError):
            registry.parse("appworld", TASK)


class EpisodeEnvelopeTests(unittest.TestCase):
    def test_legacy_appworld_bridge_round_trip_is_equivalent(self):
        legacy = envelope()
        old = bridge_learning_view(legacy, "parity")
        unified = EpisodeEnvelope.from_appworld_learning_view(legacy, "parity")
        restored = unified.to_bridged()
        self.assertEqual(restored, old)
        self.assertEqual(unified.task_id, "historical")
        self.assertEqual(tuple(x.content for x in unified.feedback),
                         tuple(x.content for x in old.view.sources if x.kind == "public_observation"))
        self.assertNotIn("memory_audit", canonical(unified.to_dict()))

    def test_hidden_or_unconsumed_fields_are_not_added(self):
        unified = EpisodeEnvelope.from_appworld_learning_view(envelope(), "safe")
        wire = canonical(unified.to_dict())
        self.assertNotIn("official_success", wire)
        self.assertNotIn("[not consumed by Actor; omitted]", wire)
        self.assertEqual(unified.omitted_steps, (2,))


class AppWorldBenchmarkAdapterTests(unittest.TestCase):
    def test_lifecycle_reset_step_observe_evaluate_and_close(self):
        events = []
        class Tracker:
            success = True
            pass_count = 4
            fail_count = 0
            num_tests = 4
        class World:
            observation = "initial"
            def __enter__(self): events.append("enter"); return self
            def __exit__(self, *args): events.append("close")
            def reset(self): events.append("reset"); return "reset-observation"
            def execute(self, action): events.append(("step", action)); self.observation = "after"; return "after"
        def world_factory(task_id, run_id):
            events.append(("create", task_id, run_id)); return World()
        def evaluator(task_id, run_id):
            events.append(("evaluate", task_id, run_id)); return Tracker(), {"raw": "report"}
        adapter = AppWorldBenchmarkAdapter(world_factory, evaluator, seed=0)
        handle = adapter.open_task("task", 0, "run")
        self.assertEqual(adapter.reset(handle), "reset-observation")
        self.assertEqual(adapter.step(handle, "action"), "after")
        self.assertEqual(adapter.observe(handle), "after")
        adapter.close(handle)
        evaluation = adapter.task_success("task", "run")
        self.assertTrue(evaluation.success)
        self.assertEqual((evaluation.passed, evaluation.failed, evaluation.total), (4, 0, 4))
        self.assertEqual(events, [("create", "task", "run"), "enter", "reset",
                                  ("step", "action"), "close", ("evaluate", "task", "run")])

    def test_native_context_preserves_existing_world_surface(self):
        closed = []
        class World:
            marker = "same-native-world"
            def __enter__(self): return self
            def __exit__(self, *args): closed.append(True)
        adapter = AppWorldBenchmarkAdapter(lambda *args: World(), lambda *args: (None, None), seed=0)
        with adapter.native_world_context("task", "run") as world:
            self.assertEqual(world.marker, "same-native-world")
        self.assertEqual(closed, [True])


class AppWorldMemoryParityTests(unittest.TestCase):
    def test_default_and_explicit_registry_have_identical_memory_behavior(self):
        config = RuntimeConfig("CSEM Full")
        old = CSEMAppWorldAdapter("owner", config, len)
        new = CSEMAppWorldAdapter("owner", config, len,
                                  parser_binding=APPWORLD_PARSER_REGISTRY.get("appworld"))
        historical = trace()
        self.assertEqual(old.update(historical), new.update(historical))
        instruction = "Follow all artists of all jazz-genre songs in any of my playlists on Spotify."
        old_context, old_audit = old.retrieve_audited(instruction)
        new_context, new_audit = new.retrieve_audited(instruction)
        self.assertEqual(old.snapshot(), new.snapshot())
        self.assertEqual(old_context, new_context)
        # Runtime timing is intentionally excluded; every semantic audit field is identical.
        old_audit.pop("role_metrics")
        new_audit.pop("role_metrics")
        self.assertEqual(old_audit, new_audit)


class CommonTaskResultTests(unittest.TestCase):
    def test_legacy_missing_fields_remain_explicitly_unavailable(self):
        row = {"task_id": "t1", "method": "No Memory", "seed": 0,
               "status": "completed", "official_success": True, "rounds": 3,
               "task_input_tokens": 10, "task_output_tokens": 2, "task_usd": 0.001,
               "memory": {"formation_added": 0, "retrieval_count": 0}}
        result = CommonTaskResult.from_appworld_legacy(row, provenance={"source": "fixture"})
        self.assertIsNone(result.cached_input_tokens)
        self.assertIsNone(result.reasoning_tokens)
        self.assertIsNone(result.provider_latency_seconds)
        self.assertIn("cached_input_tokens", result.unavailable_fields)
        self.assertIn("official_score", result.unavailable_fields)
        self.assertNotEqual(result.cached_input_tokens, 0)

    def test_observed_zero_is_not_marked_missing(self):
        row = {"task_id": "t1", "method": "No Memory", "seed": 0,
               "status": "completed", "official_success": False, "rounds": 0,
               "metrics": {"input_tokens": 0, "output_tokens": 0,
                           "cached_input_tokens": 0, "reasoning_tokens": 0,
                           "api_cost_usd": 0.0, "provider_latency_seconds": 0.0,
                           "wall_seconds": 0.0}}
        result = CommonTaskResult.from_appworld_legacy(row)
        self.assertNotIn("cached_input_tokens", result.unavailable_fields)
        self.assertEqual(result.cached_input_tokens, 0)


if __name__ == "__main__":
    unittest.main()

