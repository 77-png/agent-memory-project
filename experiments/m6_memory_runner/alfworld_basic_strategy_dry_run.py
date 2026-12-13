"""Zero-network Stage B lifecycle validation."""
from .alfworld_basic_strategy_runner import build_basic_runner_after_validation
from .alfworld_dry_run import RecordedProvider, RecordedWorldFactory, offline_count_tokens
from .alfworld_production_runner import ALFWorldEvaluationBinding
from csem.schema import require


def run_basic_dry_plan(plan, policy):
    provider = RecordedProvider()
    worlds = RecordedWorldFactory()
    tasks, runner, budget = build_basic_runner_after_validation(
        plan, policy, world_factory=worlds, provider_factory=lambda: provider,
        evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
        count_tokens=offline_count_tokens)
    rows = [runner.run_task(task).to_dict() for task in tasks]
    require(any(row["memory_operations"]["formation_added"] > 0 for row in rows),
            "Basic Strategy Formation not exercised")
    require(any(row["memory_operations"]["injection_count"] > 0 for row in rows[1:]),
            "Basic Strategy Retrieval/Injection not exercised")
    require(all(world.closed for _, world in worlds.created), "Basic Strategy World leak")
    return {"status": "PASS", "results": rows, "provider_network_calls": 0,
            "recorded_provider_calls": len(provider.calls), "worlds": len(worlds.created),
            "all_worlds_closed": True, "held_out_tasks_used": 0,
            "budget_rows": len(budget.rows),
            "actual_usd": sum(row["actual_usd"] for row in budget.rows)}
