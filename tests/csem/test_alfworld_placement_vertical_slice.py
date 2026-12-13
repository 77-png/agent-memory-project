import json
from pathlib import Path
import unittest

from csem.alfworld_benchmark import ALFWorldBenchmarkAdapter
from csem.alfworld_contract import (ALFWORLD_PLACEMENT_PARSER_REGISTRY,
                                    parse_placement_public)
from csem.alfworld_memory import make_alfworld_placement_memory
from csem.appworld_adapter import RuntimeConfig
from csem.common_result import CommonTaskResult
from csem.schema import SchemaError, canonical


class FakeALFWorld:
    def __init__(self, initial="You are in a room."):
        self.initial = initial
        self.closed = False
        self.actions = []

    def reset(self):
        return self.initial, {"expert_plan": ["hidden"], "won": False}

    def step(self, action):
        self.actions.append(action)
        observation = "Public observation after: " + action
        return observation, 1, action.startswith("put "), {
            "expert_plan": ["hidden action"], "won": action.startswith("put ")}

    def close(self):
        self.closed = True


def run_fixture(task_id, goal, actions, initial="You are in a room."):
    worlds = []
    def factory(*_args):
        world = FakeALFWorld(initial); worlds.append(world); return world
    adapter = ALFWorldBenchmarkAdapter(factory, lambda *_: (True, {"official": "hidden"}), seed=0)
    handle = adapter.open_task(task_id, 0, "run-" + task_id)
    adapter.reset(handle)
    for action in actions:
        adapter.step(handle, action)
    envelope = adapter.to_episode_envelope(handle, goal)
    return adapter, handle, envelope, worlds[0]


class PlacementContractTests(unittest.TestCase):
    def test_frozen_cpu_fixture_contract(self):
        fixture = json.loads(Path("fixtures/alfworld_placement_v1/cpu_cases.json").read_text())
        self.assertTrue(fixture["development_only"])
        self.assertTrue(fixture["actor_visible_only"])
        self.assertEqual(len(fixture["cases"]), 4)

    def test_single_object_contract(self):
        parsed = parse_placement_public("Put a book in the desk.")
        self.assertFalse(parsed.issues)
        facts = {x.path: x.value for x in parsed.facts}
        self.assertEqual(facts["selection.entities"], ["book"])
        self.assertEqual(facts["mutation.target"], "desk")
        self.assertEqual(facts["placement.required_count"], 1)
        self.assertEqual(facts["placement.relation"], "in")
        self.assertEqual(facts["placement.preconditions"], ["object_held_before_place"])

    def test_two_object_contract(self):
        parsed = parse_placement_public("Your task is to: put two books on a shelf.")
        self.assertFalse(parsed.issues)
        facts = {x.path: x.value for x in parsed.facts}
        self.assertEqual(facts["selection.entities"], ["book"])
        self.assertEqual(facts["placement.required_count"], 2)
        self.assertEqual(facts["placement.relation"], "on")

    def test_real_development_goal_variants_some_and_find_two(self):
        single = parse_placement_public("put some candle on toilet.")
        two = parse_placement_public("find two keychain and put them in armchair.")
        self.assertFalse(single.issues)
        self.assertFalse(two.issues)
        self.assertEqual(single.get("placement.required_count").value, 1)
        self.assertEqual(two.get("placement.required_count").value, 2)

    def test_unknown_state_transform_and_ambiguous_goal(self):
        self.assertTrue(parse_placement_public("Clean a plate and put it in a cabinet.").issues)
        self.assertTrue(parse_placement_public("Put a clean plate in a cabinet.").issues)
        self.assertTrue(parse_placement_public("Put some objects somewhere.").issues)

    def test_registry_has_no_appworld_fallback(self):
        parser = ALFWORLD_PLACEMENT_PARSER_REGISTRY.get("alfworld")
        self.assertEqual(parser.parser_id, "alfworld-placement-contract-v1")
        result = ALFWORLD_PLACEMENT_PARSER_REGISTRY.parse(
            "alfworld", "Follow all artists of all jazz-genre songs in any of my playlists on Spotify.")
        self.assertTrue(result.issues)
        with self.assertRaises(SchemaError):
            ALFWORLD_PLACEMENT_PARSER_REGISTRY.parse("appworld", "Put a book in a desk.")


class ALFWorldLifecycleAndEnvelopeTests(unittest.TestCase):
    def test_lifecycle_observation_termination_evaluation_and_close(self):
        adapter, handle, _envelope, world = run_fixture(
            "single", "Put a book in the desk.", ["take book from table"])
        self.assertEqual(adapter.observe(handle), "Public observation after: take book from table")
        self.assertFalse(adapter.terminated(handle))
        result = adapter.step(handle, "put book in desk")
        self.assertTrue(result.terminated)
        self.assertTrue(adapter.task_success("single", "run-single").success)
        adapter.close(handle)
        self.assertTrue(world.closed)

    def test_envelope_contains_only_actor_visible_goal_action_observation(self):
        adapter, handle, envelope, _ = run_fixture(
            "safe", "Put a book in the desk.", ["take book from table", "put book in desk"])
        wire = canonical(envelope.to_dict())
        self.assertNotIn("expert_plan", wire)
        self.assertNotIn("official", wire)
        self.assertNotIn('"won"', wire)
        self.assertEqual(len(envelope.actions), 2)
        self.assertEqual(len(envelope.feedback), 3)
        self.assertEqual(envelope.actions[0].endpoints, ("apis.alfworld.get_object",))
        self.assertEqual(envelope.actions[1].endpoints, ("apis.alfworld.place",))
        adapter.close(handle)

    def test_malformed_observation_fails_closed(self):
        class Bad(FakeALFWorld):
            def step(self, action): return {"hidden": "object"}, 0, False, {}
        adapter = ALFWorldBenchmarkAdapter(lambda *_: Bad(), lambda *_: False)
        handle = adapter.open_task("bad", 0, "bad-run")
        adapter.reset(handle)
        with self.assertRaises(SchemaError):
            adapter.step(handle, "look")
        adapter.close(handle)


class PlacementCSEMClosedLoopTests(unittest.TestCase):
    def setUp(self):
        self.adapter, self.handle, self.envelope, _ = run_fixture(
            "placement-history", "Put a book in the desk.",
            ["take book from table", "put book in desk"])
        self.memory = make_alfworld_placement_memory(
            "alf-placement", RuntimeConfig("CSEM Full"), len)
        self.formation = self.memory.update(self.envelope.to_bridged())

    def tearDown(self):
        if not self.handle.closed:
            self.adapter.close(self.handle)

    def test_formation_storage_compatible_retrieval_and_injection(self):
        self.assertGreaterEqual(self.formation["added"], 1)
        context, audit = self.memory.retrieve_audited("Put a candle in the shelf.")
        self.assertTrue(context)
        self.assertGreaterEqual(audit["accepted"], 1)
        self.assertTrue(all(x["status"] == "Compatible" for x in audit["decisions"]))
        self.assertNotIn("book", context)
        self.assertNotIn("desk", context)

    def test_two_object_count_conflict_is_rejected(self):
        context, audit = self.memory.retrieve_audited("Put two candles in the shelf.")
        self.assertEqual(context, "")
        self.assertTrue(any(x["status"] == "Conflict" for x in audit["decisions"]))
        self.assertTrue(any("placement_count_conflict" in x["reasons"] for x in audit["decisions"]))

    def test_unknown_goal_is_rejected_and_base_agent_continues(self):
        context, audit = self.memory.retrieve_audited("Clean a plate and put it in a cabinet.")
        self.assertEqual(context, "")
        self.assertTrue(all(x["status"] == "Unknown" for x in audit["decisions"]))
        self.assertTrue(audit["continue_base_agent"])

    def test_snapshot_restore_and_failed_update_rollback(self):
        snapshot = self.memory.snapshot()
        restored = type(self.memory).restore(snapshot, "alf-placement", RuntimeConfig("CSEM Full"), len,
            (self.envelope.to_bridged(),),
            ALFWORLD_PLACEMENT_PARSER_REGISTRY.get("alfworld"),
            self.memory.form_strategies)
        self.assertEqual(restored.snapshot(), snapshot)
        before = self.memory.snapshot()
        class Invalid:
            pass
        with self.assertRaises((AttributeError, SchemaError)):
            self.memory.update(Invalid())
        self.assertEqual(self.memory.snapshot(), before)

    def test_common_task_result_serializes_alfworld_metrics_without_fabrication(self):
        result = CommonTaskResult("csem-common-task-result-v1", "alfworld", "alfworld-2.1.1",
            "placement-history", "CSEM Full", 0, "completed", True, 1.0, 2,
            0, 0, None, None, 0.0, None, 0.01,
            {"formation_added": self.formation["added"], "retrieval_count": 1,
             "injection_count": 1, "snapshot_after_bytes": len(self.memory.snapshot().encode())},
            {"compatible": 1, "conflict": 0, "unknown": 0}, None,
            {"episode_envelope_sha256": self.envelope.digest()},
            ("cached_input_tokens", "reasoning_tokens", "provider_latency_seconds"))
        wire = json.loads(canonical(result.to_dict()))
        self.assertEqual(wire["benchmark_id"], "alfworld")
        self.assertIsNone(wire["cached_input_tokens"])
        self.assertGreater(wire["memory_operations"]["snapshot_after_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
