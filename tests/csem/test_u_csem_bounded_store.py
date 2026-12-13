import json
import re
from pathlib import Path

import pytest

from csem.alfworld_benchmark import ALFWorldBenchmarkAdapter
from csem.alfworld_state_contract import (
    ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY,
)
from csem.appworld_adapter import CSEMAppWorldAdapter, RuntimeConfig
from csem.schema import SchemaError, canonical
from csem.alfworld_state_memory import adapt_state_transform_strategy
from u_csem.bounded_store import BoundedEvidenceCSEMAdapter
from u_csem.formation import form_observed_procedure


ROOT = Path(__file__).resolve().parents[2]
V5_EVIDENCE = (
    ROOT / "artifacts" / "m9_alfworld_u_csem" / "pilot_output"
    / "evidence.jsonl"
)
PARSER = ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY.get("alfworld")


class FixtureWorld:
    def __init__(self, initial, steps):
        self.initial = initial
        self.steps = list(steps)
        self.position = 0

    def reset(self):
        return self.initial

    def step(self, action):
        expected, observation = self.steps[self.position]
        assert action == expected
        self.position += 1
        return observation, 0, False, {}

    def close(self):
        pass


def trajectory(task_id, obj="apple", target="cabinet"):
    goal = f"Heat some {obj} and put it in {target}."
    steps = (
        (
            f"take {obj} 1 from countertop 1",
            f"You pick up the {obj} 1 from the countertop 1.",
        ),
        (
            f"heat {obj} 1 with microwave 1",
            f"You heat the {obj} 1 using the microwave 1.",
        ),
        (
            f"put {obj} 1 in {target} 1",
            f"You put the {obj} 1 in the {target} 1.",
        ),
    )
    env = ALFWorldBenchmarkAdapter(
        lambda *_args: FixtureWorld("A kitchen.", steps),
        lambda *_args: None,
        seed=0,
    )
    handle = env.open_task(task_id, 0, "offline")
    env.reset(handle)
    for action, _observation in steps:
        env.step(handle, action)
    result = env.to_episode_envelope(handle, goal).to_bridged()
    env.close(handle)
    return result


def make_memory(owner="test", cap=262144):
    return BoundedEvidenceCSEMAdapter(
        owner,
        RuntimeConfig("CSEM Full", storage_budget_bytes=cap),
        lambda text: max(1, len(text.split())),
        parser_binding=PARSER,
        formation_binding=form_observed_procedure,
        adaptation_binding=adapt_state_transform_strategy,
    )


def _recorded_u_csem_episodes():
    assert V5_EVIDENCE.is_file(), "The frozen v5 evidence journal is required"
    groups = {}
    active = None
    with V5_EVIDENCE.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "task_started":
                payload = row["payload"]
                active = (payload["method"], payload["task_id"])
                if payload["method"] == "U-CSEM":
                    groups.setdefault(
                        active, {"initial": None, "steps": []},
                    )
            elif row["event"] == "world_trace" and active in groups:
                payload = row["payload"]
                if payload.get("task_id") != active[1]:
                    continue
                if payload.get("event") == "reset_observation":
                    groups[active]["initial"] = payload["observation"]
                elif payload.get("event") == "action_observation":
                    groups[active]["steps"].append(
                        (payload["action"], payload["observation"]),
                    )

    episodes = []
    for (method, task_id), trace in groups.items():
        if method != "U-CSEM":
            continue
        match = re.search(
            r"Your task is to:\s*([^\r\n]+)",
            trace["initial"] or "",
            re.IGNORECASE,
        )
        assert match is not None
        goal = match.group(1).strip()
        env = ALFWorldBenchmarkAdapter(
            lambda *_args, trace=trace: FixtureWorld(
                trace["initial"], trace["steps"],
            ),
            lambda *_args: None,
            seed=0,
        )
        handle = env.open_task(task_id, 0, "offline-v5-replay")
        env.reset(handle)
        for action, _observation in trace["steps"]:
            env.step(handle, action)
        envelope = env.to_episode_envelope(handle, goal).to_bridged()
        env.close(handle)
        episodes.append(envelope)
    return episodes[:12]


def make_legacy_u_store():
    return CSEMAppWorldAdapter(
        "alfworld:U-CSEM:seed-0:alf_state_transform",
        RuntimeConfig("CSEM Full", storage_budget_bytes=500000),
        lambda text: max(1, len(text.split())),
        parser_binding=PARSER,
        formation_binding=form_observed_procedure,
        adaptation_binding=adapt_state_transform_strategy,
    )


def test_v5_recorded_overflow_replay_is_admitted_with_minimal_proof():
    episodes = _recorded_u_csem_episodes()
    assert len(episodes) == 12

    legacy = make_legacy_u_store()
    legacy_sizes = []
    legacy_results = []
    for episode in episodes:
        legacy_results.append(legacy.update(episode))
        legacy_sizes.append(len(legacy.snapshot().encode("utf-8")))
    assert legacy_sizes[10] == 242441
    assert legacy_sizes[11] == 280920
    assert legacy_results[11]["grounded_fact_count"] == 64

    repaired = make_memory("alfworld:U-CSEM:seed-0:alf_state_transform")
    repaired_results = [repaired.update(item) for item in episodes]
    assert repaired_results[11]["grounded_fact_count"] == 64
    assert repaired_results[11]["memory_admission"]["status"] == "Accepted"
    assert len(repaired._facts[episodes[11].record_hash]) == 3
    assert len(repaired.snapshot().encode("utf-8")) <= 262144

    restored = repaired.restore(
        repaired.snapshot(), repaired.owner, repaired.config,
        repaired.count_tokens, (),
    )
    assert restored.snapshot() == repaired.snapshot()


def test_shared_evidence_is_content_addressed_and_deduplicated():
    memory = make_memory()
    first = trajectory("train/synthetic-1", "apple", "cabinet")
    second = trajectory("train/synthetic-2", "apple", "cabinet")

    assert memory.update(first)["added"] == 1
    assert memory.update(second)["added"] == 1
    data = json.loads(memory.snapshot())
    assert len(data["strategies"]) == 2
    assert len(data["evidence_references"]) == 8
    assert len(data["evidence_blobs"]) == 4
    first_unit, second_unit = data["strategies"]
    assert (first_unit["applicability"]["task_evidence_id"]
            == second_unit["applicability"]["task_evidence_id"])
    assert len(data["proof_facts"][first.record_hash]) == 3
    assert len(data["proof_facts"][second.record_hash]) == 3


def test_missing_or_corrupt_evidence_is_rejected_as_integrity_failure():
    memory = make_memory()
    memory.update(trajectory("train/integrity"))
    valid = json.loads(memory.snapshot())
    evidence_id = next(iter(valid["evidence_blobs"]))

    missing = json.loads(memory.snapshot())
    del missing["evidence_blobs"][evidence_id]
    with pytest.raises(SchemaError, match="evidence"):
        type(memory).restore(
            canonical(missing), memory.owner, memory.config,
            memory.count_tokens, (), memory.parser_binding,
            memory.form_strategies, memory.adapt_strategy,
        )

    corrupt = json.loads(memory.snapshot())
    corrupt["evidence_blobs"][evidence_id]["content"] += " tampered"
    with pytest.raises(SchemaError, match="evidence"):
        type(memory).restore(
            canonical(corrupt), memory.owner, memory.config,
            memory.count_tokens, (), memory.parser_binding,
            memory.form_strategies, memory.adapt_strategy,
        )


def test_exact_capacity_is_admitted_and_next_unit_is_atomically_rejected():
    probe = make_memory()
    probe.update(trajectory("train/capacity-1", "apple", "cabinet"))
    exact_wire = probe.snapshot()
    exact_cap = len(exact_wire.encode("utf-8"))
    assert exact_cap >= 4096

    memory = make_memory(cap=exact_cap)
    accepted = memory.update(
        trajectory("train/capacity-1", "apple", "cabinet"),
    )
    assert accepted["memory_admission"]["status"] == "Accepted"
    assert len(memory.snapshot().encode("utf-8")) == exact_cap
    checkpoint = memory.snapshot()

    rejected = memory.update(
        trajectory("train/capacity-2", "potato", "drawer"),
    )
    assert rejected["added"] == 0
    assert rejected["memory_admission"]["reason"] == "storage_capacity"
    assert rejected["memory_admission"]["state_unchanged"] is True
    assert memory.snapshot() == checkpoint

    restored = type(memory).restore(
        checkpoint, memory.owner, memory.config, memory.count_tokens, (),
        memory.parser_binding, memory.form_strategies, memory.adapt_strategy,
    )
    assert restored.snapshot() == checkpoint


def test_failed_atomic_commit_rolls_back_the_previous_bank(monkeypatch):
    memory = make_memory()
    before = memory.snapshot()
    original_snapshot = memory.snapshot
    snapshot_calls = 0

    def fail_commit_verification():
        nonlocal snapshot_calls
        snapshot_calls += 1
        if snapshot_calls == 2:
            raise RuntimeError("injected commit verification failure")
        return original_snapshot()

    monkeypatch.setattr(memory, "snapshot", fail_commit_verification)
    with pytest.raises(RuntimeError, match="commit verification"):
        memory.update(trajectory("train/atomic-rollback"))

    monkeypatch.setattr(memory, "snapshot", original_snapshot)
    assert memory.snapshot() == before


@pytest.mark.parametrize("task_count", [20, 50])
def test_synthetic_20_and_50_unit_bank_growth_stays_bounded(task_count):
    memory = make_memory()
    accepted = rejected = 0
    previous = len(memory.snapshot().encode("utf-8"))

    for index in range(task_count):
        result = memory.update(trajectory(
            f"train/synthetic-pressure-{index:02d}",
            f"object-{index:02d}",
            f"cabinet-{index:02d}",
        ))
        if result["memory_admission"]["status"] == "Accepted":
            accepted += result["added"]
        else:
            rejected += 1
            assert memory.snapshot()
        current = len(memory.snapshot().encode("utf-8"))
        assert current <= 262144
        assert current >= previous
        previous = current

    restored = type(memory).restore(
        memory.snapshot(), memory.owner, memory.config, memory.count_tokens,
        (), memory.parser_binding, memory.form_strategies,
        memory.adapt_strategy,
    )
    assert restored.snapshot() == memory.snapshot()
    assert accepted + rejected == task_count
