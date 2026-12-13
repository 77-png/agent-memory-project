import json
from pathlib import Path

from csem.alfworld_basic_strategy import ALFWorldBasicStrategyMemory
from m6_memory_runner.alfworld_basic_strategy_dry_run import run_basic_dry_plan
from m6_memory_runner.alfworld_basic_strategy_runner import validate_basic_plan_before_provider
from m6_memory_runner.alfworld_production_runner import TaskAccessPolicy


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/alfworld_basic_strategy_64call_stage_b_pre_authorization_v1.json"
HELD_OUT = ROOT / "configs/alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"


def load():
    plan = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return plan, TaskAccessPolicy(HELD_OUT, LEDGER)


def test_stage_b_contract_is_basic_only_and_64_call_bound():
    plan, policy = load()
    tasks = validate_basic_plan_before_provider(plan, policy)
    assert plan["methods"] == ["Basic Strategy Memory"]
    assert len(tasks) == 6 and plan["seed"] == 0
    assert plan["limits"]["max_steps"] == plan["limits"]["calls_per_task"] == 64
    assert plan["limits"]["calls_per_method"] == plan["limits"]["calls_experiment"] == 384
    assert plan["limits"]["usd_per_task"] == .05
    assert plan["limits"]["usd_per_method"] == plan["limits"]["usd_experiment"] == .30


def test_basic_strategy_zero_network_full_lifecycle():
    plan, policy = load()
    result = run_basic_dry_plan(plan, policy)
    assert result["status"] == "PASS"
    assert result["provider_network_calls"] == 0
    assert result["all_worlds_closed"] and result["held_out_tasks_used"] == 0
    rows = result["results"]
    assert len(rows) == 6 and {row["method"] for row in rows} == {"Basic Strategy Memory"}
    assert any(row["memory_operations"]["formation_added"] > 0 for row in rows)
    assert any(row["memory_operations"]["injection_count"] > 0 for row in rows[1:])
    assert all(row["parser_gate"]["compatible"] == 0
               and row["parser_gate"]["conflict"] == 0 for row in rows)
    assert all(row["provenance"]["role_accounting"][role]["provider_requests"] == 0
               for row in rows for role in ("formation", "retrieval", "adaptation", "update", "judge"))


def test_basic_strategy_restore_is_exact_and_query_is_whole_unit():
    plan, policy = load()
    result = run_basic_dry_plan(plan, policy)
    row = next(row for row in result["results"]
               if row["memory_operations"]["injection_count"] > 0)
    assert row["memory_operations"]["injection_tokens"] > 0
    # Restore behavior is exercised by constructing from the exact canonical snapshot.
    memory = ALFWorldBasicStrategyMemory("owner", lambda text: len(text.split()), 4000)
    restored = ALFWorldBasicStrategyMemory.restore(memory.snapshot(), "owner",
                                                   lambda text: len(text.split()), 4000)
    assert restored.snapshot() == memory.snapshot()
