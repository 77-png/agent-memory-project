"""Zero-network 30-task x three-method Main Experiment lifecycle."""
from csem.schema import require
from .alfworld_dry_run import RecordedProvider, RecordedWorldFactory, offline_count_tokens
from .alfworld_main_experiment_runner import MAIN_METHODS, build_main_runners_after_validation
from .alfworld_production_runner import ALFWorldEvaluationBinding


def run_main_dry_plan(plan, policy):
    provider = RecordedProvider(); worlds = RecordedWorldFactory(); bindings = []
    tasks, runners, budget = build_main_runners_after_validation(
        plan, policy, world_factory=worlds, provider_factory=lambda: provider,
        evaluator_factory=lambda: bindings.append(ALFWorldEvaluationBinding(simulated=True)) or bindings[-1],
        count_tokens=offline_count_tokens)
    rows = []
    for method in MAIN_METHODS:
        for task in tasks:
            rows.append(runners[method].run_task(task).to_dict())
    require(len(rows) == 90 and all(world.closed for _, world in worlds.created),
            "Main dry lifecycle incomplete")
    require(all(row["memory_operations"]["injection_count"] == 0
                for row in rows if row["method"] == "No Memory"), "No Memory injected")
    require(any(row["memory_operations"]["injection_count"] > 0
                for row in rows if row["method"] == "Basic Strategy Memory"),
            "Basic Strategy injection unexercised")
    require(any(row["memory_operations"]["formation_added"] > 0
                for row in rows if row["method"] == "CSEM Full"), "CSEM Formation unexercised")
    return {"status": "PASS", "results": rows, "provider_network_calls": 0,
            "recorded_provider_calls": len(provider.calls), "worlds": len(worlds.created),
            "all_worlds_closed": True, "held_out_tasks_used": 0,
            "official_evaluator_calls": 0, "budget_rows": len(budget.rows),
            "actual_usd": sum(row["actual_usd"] for row in budget.rows)}
