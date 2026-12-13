import json
from pathlib import Path

import pytest

from m6_memory_runner.alfworld_dry_run import run_dry_preflight
from m6_memory_runner.alfworld_production_runner import (
    TaskAccessPolicy, validate_plan_before_provider,
)


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "configs/alfworld_paid_smoke_pre_authorization_v14.json"
HELD_OUT = ROOT / "configs/alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"


def load():
    return json.loads(PLAN.read_text()), TaskAccessPolicy(HELD_OUT, LEDGER)


def test_plan_is_development_only_and_hash_bound():
    plan, policy = load()
    tasks = validate_plan_before_provider(plan, policy)
    assert len(tasks) == 4
    assert all(task.split == "train" and task.task_id not in policy.held_out_ids for task in tasks)
    assert {task.task_family for task in tasks} >= {
        "pick_and_place_simple", "pick_clean_then_place_in_recep",
        "pick_heat_then_place_in_recep"}


def test_two_method_zero_provider_lifecycle_budget_and_rollback():
    plan, policy = load()
    result = run_dry_preflight(plan, policy)
    assert result["status"] == "PASS"
    lifecycle = result["lifecycle"]
    assert lifecycle["provider"]["network_calls"] == 0
    assert lifecycle["held_out_tasks_used"] == 0
    assert lifecycle["all_worlds_closed"]
    assert lifecycle["evaluation_binding"]["all_after_memory_update"]
    for row in lifecycle["results"]:
        accounting = row["provenance"]["role_accounting"]
        assert accounting["actor"]["provider_requests"] > 0
        assert all(accounting[role]["provider_requests"] == 0
                   for role in ("formation", "retrieval", "adaptation", "update", "judge"))
    no_memory = [row for row in lifecycle["results"] if row["method"] == "No Memory"]
    csem = [row for row in lifecycle["results"] if row["method"] == "CSEM Full"]
    assert all(row["memory_operations"]["injection_count"] == 0 for row in no_memory)
    assert any(row["memory_operations"]["injection_count"] > 0 for row in csem)
    assert result["budget_rejection"]["provider_calls"] == 0
    assert result["budget_rejection"]["snapshot_unchanged"]
    assert result["pre_provider_fail_closed"]["provider_initializations"] == 0
    assert result["rollback"]["snapshot_unchanged"]
    assert result["rollback"]["worlds_closed"]


def test_held_out_task_is_rejected():
    plan, policy = load()
    plan["tasks"][0] = next(row for row in
        json.loads(HELD_OUT.read_text())["tasks"] if row["category"] == "alf_placement")
    plan["tasks"][0]["task_id"] = plan["tasks"][0].pop("canonical_id")
    plan["tasks"][0].pop("order")
    with pytest.raises(Exception):
        validate_plan_before_provider(plan, policy)


def test_world_lifecycle_records_close_success_and_failure():
    from m6_memory_runner.alfworld_production_runner import ActorWorldSession
    class Native:
        def close(self): return "closed"
    session=ActorWorldSession(Native(),"session-ok")
    assert session.close()=="closed" and session.closed
    assert [x["event"] for x in session.lifecycle][-2:]==["close_attempted","close_succeeded"]
    class Bad:
        def close(self): raise RuntimeError("close-broke")
    failed=ActorWorldSession(Bad(),"session-bad")
    with pytest.raises(RuntimeError):failed.close()
    assert not failed.closed and failed.lifecycle[-1]["event"]=="close_failed"

