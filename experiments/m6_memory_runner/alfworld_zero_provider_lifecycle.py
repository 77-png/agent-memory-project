"""Zero-provider Production-hook validation for ALFWorld state memory.

This module deliberately uses development-only Actor-visible trajectories.  It
does not import an LLM provider, open a native World, or call an evaluator.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from csem.alfworld_benchmark import ALFWorldBenchmarkAdapter
from csem.alfworld_state_contract import ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY
from csem.alfworld_state_memory import (
    StateToolEvidence,
    make_alfworld_state_memory,
    public_protocol_text,
)
from csem.appworld_adapter import RuntimeConfig
from csem.common_result import CommonTaskResult
from csem.evidence import ActorView, Source
from csem.schema import canonical, digest, require


EXPECTED_HELD_OUT_MANIFEST_SHA256 = "e163029268dc01cd19c6d54711327b52490a2f2109f979e8dacc2c03cdd8767d"
FORBIDDEN_ENVELOPE_TEXT = ("expert_plan", '"score"', '"won"', "admissible_commands",
                           "phase2c-hidden-sentinel")


def sha256_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DevelopmentWorld:
    def __init__(self):
        self.closed = False

    def reset(self):
        return "Public development room observation.", {
            "expert_plan": ["hidden"], "score": 0, "won": False,
            "phase2c-hidden-sentinel": "must-not-enter-envelope"}

    def step(self, action):
        return "Public observation after: " + action, 0, False, {
            "expert_plan": ["hidden"], "score": 0, "won": False,
            "phase2c-hidden-sentinel": "must-not-enter-envelope"}

    def close(self):
        self.closed = True


class ForbiddenRuntime:
    def __init__(self):
        self.provider_calls = 0
        self.evaluator_calls = 0

    def evaluator(self, *_args, **_kwargs):
        self.evaluator_calls += 1
        raise AssertionError("Evaluator is forbidden in zero-provider lifecycle validation")

    def provider(self, *_args, **_kwargs):
        self.provider_calls += 1
        raise AssertionError("Provider is forbidden in zero-provider lifecycle validation")


def _trajectory(case, guard):
    worlds = []

    def factory(*_args):
        world = DevelopmentWorld()
        worlds.append(world)
        return world

    adapter = ALFWorldBenchmarkAdapter(factory, guard.evaluator, seed=0)
    handle = adapter.open_task(case["historical_task_id"], 0, "phase2c-b-" + case["id"])
    adapter.reset(handle)
    adapter.step(handle, "take current object from current receptacle")
    adapter.step(handle, f"{case['operation']} current object with current public appliance")
    adapter.step(handle, "move current object to current target receptacle")
    envelope = adapter.to_episode_envelope(handle, case["historical_goal"])
    adapter.close(handle)
    require(worlds[0].closed, "Development World did not close")
    wire = canonical(envelope.to_dict())
    require(not any(value in wire for value in FORBIDDEN_ENVELOPE_TEXT),
            "Hidden state leaked into development envelope")
    return envelope.to_bridged(), envelope


def _tool_evidence(tool_type):
    source = Source("current_public_tool_protocol", "current", "public_documentation",
                    public_protocol_text(tool_type), 0)
    view = ActorView((source,), frozenset((source.id,)))
    return StateToolEvidence(view, source.id)


def _assert_fixture(fixture, held_out_ids):
    require(fixture.get("schema_version") == "alfworld-state-lifecycle-development-v1",
            "Unsupported lifecycle fixture")
    provenance = fixture.get("provenance", {})
    require(provenance.get("split") == "development_only"
            and provenance.get("held_out_tasks_used") is False
            and provenance.get("official_evaluator_used") is False
            and provenance.get("hidden_state_used") is False,
            "Lifecycle fixture is not development-only")
    cases = fixture.get("cases")
    require(isinstance(cases, list) and {row.get("id") for row in cases} == {"clean", "cool", "heat"},
            "Lifecycle fixture must contain Clean/Cool/Heat")
    for row in cases:
        require(row.get("historical_task_id") not in held_out_ids,
                "Held-out task used in lifecycle fixture")
        require(not str(row.get("historical_task_id", "")).endswith("game.tw-pddl"),
                "Lifecycle fixture contains a native task identity")
    return cases


def run_zero_provider_lifecycle(fixture_path, held_out_manifest_path):
    fixture_path = Path(fixture_path).resolve()
    held_out_manifest_path = Path(held_out_manifest_path).resolve()
    require(sha256_file(held_out_manifest_path) == EXPECTED_HELD_OUT_MANIFEST_SHA256,
            "Held-out manifest hash mismatch")
    manifest = json.loads(held_out_manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("status") == "FROZEN_NOT_AUTHORIZED"
            and manifest.get("real_execution_authorized") is False,
            "Held-out manifest execution state changed")
    held_out_ids = frozenset(manifest.get("task_order", ()))
    require(len(held_out_ids) == manifest.get("task_count") == 100,
            "Held-out manifest identity set mismatch")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    cases = _assert_fixture(fixture, held_out_ids)
    guard = ForbiddenRuntime()
    rows = []
    for case in cases:
        trajectory, envelope = _trajectory(case, guard)
        memory = make_alfworld_state_memory("phase2c-b-" + case["id"],
            RuntimeConfig("CSEM Full"), len)
        empty_snapshot = memory.snapshot()
        formation = memory.update(trajectory)
        require(formation.get("added") == 1 and formation.get("unknown") == 0,
                "Formation did not create one verified state strategy")
        formed_snapshot = memory.snapshot()
        formed_hash = memory.snapshot_hash()
        strategy_id = memory._strategies[0].id
        require(memory._strategies[0].abstraction_status == "rule_supported",
                "Formation evidence did not verify strategy")

        compatible_context, compatible = memory.retrieve_audited(
            case["compatible_goal"], adaptation_context=_tool_evidence(case["tool_type"]))
        compatible_items = json.loads(compatible_context)
        require(compatible["accepted"] == 1 and len(compatible_items) == 1
                and compatible_items[0]["id"] == strategy_id,
                "Compatible memory was not injected as one whole unit")
        require(compatible["decisions"][0]["status"] == "Compatible",
                "Compatible branch was not reached")

        conflict_context, conflict = memory.retrieve_audited(
            case["conflict_goal"], adaptation_context=_tool_evidence(case["tool_type"]))
        require(conflict_context == "" and conflict["accepted"] == 0
                and conflict["decisions"][0]["status"] == "Conflict",
                "Conflict memory was not rejected")

        unknown_context, unknown = memory.retrieve_audited(case["compatible_goal"])
        require(unknown_context == "" and unknown["accepted"] == 0
                and unknown["decisions"][0]["status"] == "Unknown"
                and "current_tool_precondition_unconfirmed" in unknown["decisions"][0]["reasons"],
                "Evidence-Unknown memory was not rejected")

        before_failed_update = memory.snapshot()
        try:
            memory.update(object())
        except (AttributeError, TypeError, ValueError):
            pass
        else:
            raise AssertionError("Malformed update did not fail closed")
        require(memory.snapshot() == before_failed_update,
                "Failed update polluted memory snapshot")
        restored = type(memory).restore(formed_snapshot, memory.owner, memory.config, len,
            (trajectory,), ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY.get("alfworld"),
            memory.form_strategies, memory.adapt_strategy)
        require(restored.snapshot_hash() == formed_hash,
                "Snapshot restore did not reproduce state")

        result = CommonTaskResult(
            "csem-common-task-result-v1", "alfworld", "alfworld-0.4.2/cache-2.1.1",
            case["historical_task_id"], "CSEM Full", 0, "completed", None, None, 3,
            0, 0, 0, 0, 0.0, None, None,
            {"formation_added": 1, "retrieval_count": 3, "injection_count": 1,
             "injection_tokens": compatible["context_tokens"],
             "snapshot_before_bytes": len(empty_snapshot.encode()),
             "snapshot_after_bytes": len(formed_snapshot.encode()),
             "snapshot_hash": formed_hash},
            {"compatible": 1, "conflict": 1, "unknown": 1,
             "injected_strategy_ids": [strategy_id],
             "conflict_reasons": conflict["decisions"][0]["reasons"],
             "unknown_reasons": unknown["decisions"][0]["reasons"]},
            None,
            {"fixture_sha256": sha256_file(fixture_path),
             "episode_envelope_sha256": envelope.digest(),
             "held_out_manifest_sha256": EXPECTED_HELD_OUT_MANIFEST_SHA256,
             "held_out_task_used": False,
             "source_policy": fixture["provenance"]["source_policy"]},
            ("official_success", "official_score", "provider_latency_seconds", "wall_seconds"),
        )
        rows.append({
            "case": case["id"], "formation": formation,
            "strategy_id": strategy_id,
            "compatible": compatible, "conflict": conflict, "evidence_unknown": unknown,
            "snapshot": {"empty_sha256": digest(json.loads(empty_snapshot)),
                         "formed_sha256": formed_hash,
                         "rollback_preserved": memory.snapshot() == before_failed_update,
                         "restore_matches": restored.snapshot_hash() == formed_hash},
            "common_task_result": result.to_dict(),
        })
    require(guard.provider_calls == 0 and guard.evaluator_calls == 0,
            "Forbidden runtime dependency was called")
    return {
        "schema_version": "alfworld-zero-provider-production-lifecycle-v1",
        "status": "PASS",
        "fixture_path": str(fixture_path),
        "fixture_sha256": sha256_file(fixture_path),
        "held_out_manifest_path": str(held_out_manifest_path),
        "held_out_manifest_sha256": EXPECTED_HELD_OUT_MANIFEST_SHA256,
        "held_out_task_count": len(held_out_ids),
        "held_out_tasks_used": 0,
        "provider_calls": guard.provider_calls,
        "evaluator_calls": guard.evaluator_calls,
        "agent_runs": 0,
        "cases": rows,
    }

