import json
from dataclasses import replace
import unittest

from csem.alfworld_benchmark import ALFWorldBenchmarkAdapter
from csem.alfworld_state_contract import (
    ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY,
    parse_state_transformation_public,
)
from csem.alfworld_state_memory import (
    StateToolEvidence,
    abstract_state_transform_strategies,
    adapt_state_transform_strategy,
    make_alfworld_state_memory,
    public_protocol_text,
)
from csem.appworld_adapter import RuntimeConfig
from csem.common_result import CommonTaskResult
from csem.evidence import ActorView, Source
from csem.schema import SchemaError, canonical


class FakeStateWorld:
    def __init__(self):
        self.closed = False

    def reset(self):
        return "Public room observation.", {"expert_plan": ["hidden"], "won": False}

    def step(self, action):
        return "Public observation after: " + action, 0, False, {
            "expert_plan": ["hidden"], "won": False}

    def close(self):
        self.closed = True


def state_trajectory(task_id, goal, operation):
    worlds = []
    def factory(*_args):
        world = FakeStateWorld(); worlds.append(world); return world
    adapter = ALFWorldBenchmarkAdapter(factory, lambda *_: (_ for _ in ()).throw(
        AssertionError("Evaluator must not be used in formation")), seed=0)
    handle = adapter.open_task(task_id, 0, "run-" + task_id)
    adapter.reset(handle)
    adapter.step(handle, "take object 1 from table 1")
    adapter.step(handle, f"{operation} object 1 with appliance 1")
    adapter.step(handle, "move object 1 to receptacle 1")
    envelope = adapter.to_episode_envelope(handle, goal)
    adapter.close(handle)
    return envelope.to_bridged(), envelope, worlds[0]


def tool_evidence(tool_type, *, kind="public_documentation", visible=True, content=None):
    source = Source("state_tool_doc", "current", kind,
                    content or public_protocol_text(tool_type), 0)
    view = ActorView((source,), frozenset({source.id}) if visible else frozenset())
    return StateToolEvidence(view, source.id)


class StateMemoryFormationRetrievalTests(unittest.TestCase):
    CASES = (
        ("clean", "Clean some knife and put it in diningtable.",
         "Clean some ladle and put it in countertop.", "cleaning_appliance"),
        ("cool", "Cool some mug and put it in coffeemachine.",
         "Cool some potato and put it in garbagecan.", "cooling_appliance"),
        ("heat", "Heat some plate and put it in fridge.",
         "Heat some apple and put it in diningtable.", "heating_appliance"),
    )

    def test_clean_cool_heat_each_form_retrieve_and_inject(self):
        for operation, historical_goal, current_goal, tool_type in self.CASES:
            with self.subTest(operation=operation):
                trajectory, _envelope, world = state_trajectory(operation, historical_goal, operation)
                self.assertEqual(_envelope.metadata["task_family"], "state_transformation")
                memory = make_alfworld_state_memory(operation, RuntimeConfig("CSEM Full"), len)
                formation = memory.update(trajectory)
                context, audit = memory.retrieve_audited(
                    current_goal, adaptation_context=tool_evidence(tool_type))
                self.assertEqual(formation["added"], 1)
                self.assertTrue(context)
                self.assertEqual(audit["accepted"], 1)
                self.assertEqual(audit["decisions"][0]["status"], "Compatible")
                self.assertNotIn(historical_goal.split()[2].lower(), context.lower())
                self.assertTrue(world.closed)

    def test_missing_tool_precondition_remains_unknown(self):
        trajectory, _, _ = state_trajectory(
            "clean-history", "Clean some knife and put it in diningtable.", "clean")
        memory = make_alfworld_state_memory("unknown", RuntimeConfig("CSEM Full"), len)
        memory.update(trajectory)
        context, audit = memory.retrieve_audited("Clean some ladle and put it in countertop.")
        self.assertEqual(context, "")
        self.assertEqual(audit["decisions"][0]["status"], "Unknown")
        self.assertIn("current_tool_precondition_unconfirmed", audit["decisions"][0]["reasons"])
        self.assertTrue(audit["continue_base_agent"])

    def test_incomplete_public_trajectory_reports_formation_rejection_stage(self):
        worlds = []
        def factory(*_args):
            world = FakeStateWorld(); worlds.append(world); return world
        adapter = ALFWorldBenchmarkAdapter(factory, lambda *_: (_ for _ in ()).throw(
            AssertionError("Evaluator must not be used in formation")), seed=0)
        handle = adapter.open_task("incomplete-clean", 0, "run-incomplete-clean")
        adapter.reset(handle)
        adapter.step(handle, "take apple 1 from table 1")
        trajectory = adapter.to_episode_envelope(
            handle, "Clean some apple and put it in diningtable.").to_bridged()
        adapter.close(handle)
        memory = make_alfworld_state_memory("incomplete", RuntimeConfig("CSEM Full"), len)
        formation = memory.update(trajectory)
        self.assertEqual(formation["formed"], 0)
        self.assertEqual(formation["added"], 0)
        self.assertEqual(formation["stored_ids"], [])
        self.assertGreater(formation["grounded_fact_count"], 0)
        self.assertEqual(formation["findings"][0]["reason"],
                         "state_transform_order_not_grounded")
        self.assertTrue(worlds[0].closed)

    def test_hidden_or_wrong_tool_evidence_cannot_enable_injection(self):
        trajectory, _, _ = state_trajectory(
            "heat-history", "Heat some plate and put it in fridge.", "heat")
        memory = make_alfworld_state_memory("hidden", RuntimeConfig("CSEM Full"), len)
        memory.update(trajectory)
        current = "Heat some apple and put it in diningtable."
        hidden, hidden_audit = memory.retrieve_audited(current,
            adaptation_context=tool_evidence("heating_appliance", kind="hidden_score"))
        wrong, wrong_audit = memory.retrieve_audited(current,
            adaptation_context=tool_evidence("heating_appliance", content="Unrelated public text."))
        self.assertEqual(hidden, "")
        self.assertEqual(wrong, "")
        self.assertEqual(hidden_audit["decisions"][0]["status"], "Unknown")
        self.assertEqual(wrong_audit["decisions"][0]["status"], "Unknown")

    def test_different_required_state_is_conflict(self):
        trajectory, _, _ = state_trajectory(
            "clean-history", "Clean some knife and put it in diningtable.", "clean")
        memory = make_alfworld_state_memory("conflict", RuntimeConfig("CSEM Full"), len)
        memory.update(trajectory)
        context, audit = memory.retrieve_audited("Heat some apple and put it in diningtable.",
            adaptation_context=tool_evidence("heating_appliance"))
        self.assertEqual(context, "")
        self.assertEqual(audit["decisions"][0]["status"], "Conflict")
        self.assertIn("required_state_conflict", audit["decisions"][0]["reasons"])

    def test_no_gate_accepts_same_verified_conflict_but_full_rejects(self):
        trajectory, _, _ = state_trajectory(
            "clean-history", "Clean some knife and put it in diningtable.", "clean")
        full = make_alfworld_state_memory("full-conflict", RuntimeConfig("CSEM Full"), len)
        no_gate = make_alfworld_state_memory(
            "no-gate-conflict", RuntimeConfig("CSEM without Compatibility Gate"), len)
        full.update(trajectory); no_gate.update(trajectory)
        instruction = "Heat some apple and put it in diningtable."
        evidence = tool_evidence("heating_appliance")
        full_context, full_audit = full.retrieve_audited(instruction, adaptation_context=evidence)
        no_gate_context, no_gate_audit = no_gate.retrieve_audited(
            instruction, adaptation_context=evidence)
        self.assertEqual(full_context, "")
        self.assertEqual(full_audit["decisions"][0]["status"], "Conflict")
        self.assertFalse(full_audit["decisions"][0]["accepted"])
        self.assertEqual(no_gate_audit["decisions"][0]["status"], "Conflict")
        self.assertTrue(no_gate_audit["decisions"][0]["accepted"])
        self.assertIn("apply the required state transformation", no_gate_context)

    def test_no_gate_does_not_bypass_unknown_tool_evidence(self):
        trajectory, _, _ = state_trajectory(
            "heat-history", "Heat some plate and put it in fridge.", "heat")
        memory = make_alfworld_state_memory(
            "no-gate-unknown", RuntimeConfig("CSEM without Compatibility Gate"), len)
        memory.update(trajectory)
        context, audit = memory.retrieve_audited(
            "Heat some apple and put it in fridge.", adaptation_context=None)
        self.assertEqual(context, "")
        self.assertEqual(audit["decisions"][0]["status"], "Unknown")
        self.assertFalse(audit["decisions"][0]["accepted"])

    def test_relation_and_operation_order_conflicts(self):
        trajectory, _, _ = state_trajectory(
            "heat-history", "Heat some plate and put it in fridge.", "heat")
        records, _facts, _findings = abstract_state_transform_strategies(
            trajectory, parse_state_transformation_public)
        task = Source("current_task", "current", "public_task",
                      "Heat some apple and put it on diningtable.")
        current_view = ActorView((task,), frozenset({task.id}))
        relation = adapt_state_transform_strategy(records[0], current_view, task.id,
            parser=parse_state_transformation_public,
            adaptation_context=tool_evidence("heating_appliance"))
        self.assertEqual(relation.status, "Conflict")
        self.assertIn("placement_relation_conflict", relation.reasons)

        reversed_record = replace(records[0], applicability={
            **records[0].applicability,
            "operation_order": ["locate", "pick", "place", "heat", "verify"]})
        task2 = Source("current_task", "current", "public_task",
                       "Heat some apple and put it in diningtable.")
        view2 = ActorView((task2,), frozenset({task2.id}))
        order = adapt_state_transform_strategy(reversed_record, view2, task2.id,
            parser=parse_state_transformation_public,
            adaptation_context=tool_evidence("heating_appliance"))
        self.assertEqual(order.status, "Conflict")
        self.assertIn("operation_order_conflict", order.reasons)


class StateMemoryPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.trajectory, self.envelope, _ = state_trajectory(
            "cool-history", "Cool some mug and put it in coffeemachine.", "cool")
        self.memory = make_alfworld_state_memory("state-owner", RuntimeConfig("CSEM Full"), len)
        self.formation = self.memory.update(self.trajectory)

    def test_snapshot_restore_and_rollback(self):
        snapshot = self.memory.snapshot()
        restored = type(self.memory).restore(snapshot, "state-owner", RuntimeConfig("CSEM Full"), len,
            (self.trajectory,), ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY.get("alfworld"),
            self.memory.form_strategies, self.memory.adapt_strategy)
        self.assertEqual(restored.snapshot(), snapshot)
        before = self.memory.snapshot()
        class Invalid: pass
        with self.assertRaises((AttributeError, SchemaError)):
            self.memory.update(Invalid())
        self.assertEqual(self.memory.snapshot(), before)

    def test_common_task_result_serialization(self):
        result = CommonTaskResult("csem-common-task-result-v1", "alfworld", "alfworld-2.1.1",
            "cool-history", "CSEM Full", 0, "completed", None, None, 3,
            0, 0, None, None, 0.0, None, 0.01,
            {"formation_added": self.formation["added"], "retrieval_count": 1,
             "injection_count": 0, "snapshot_after_bytes": len(self.memory.snapshot().encode())},
            {"compatible": 0, "conflict": 0, "unknown": 1}, None,
            {"episode_envelope_sha256": self.envelope.digest()},
            ("official_success", "official_score", "cached_input_tokens", "reasoning_tokens",
             "provider_latency_seconds"))
        wire = json.loads(canonical(result.to_dict()))
        self.assertEqual(wire["benchmark_id"], "alfworld")
        self.assertIsNone(wire["official_success"])
        self.assertEqual(wire["memory_operations"]["formation_added"], 1)


if __name__ == "__main__":
    unittest.main()
