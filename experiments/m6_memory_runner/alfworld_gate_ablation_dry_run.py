"""Zero-network 30-task x two-method Compatibility-Gate ablation."""
from csem.schema import require
from .alfworld_dry_run import RecordedProvider, RecordedWorldFactory, offline_count_tokens
from .alfworld_gate_ablation_runner import (
    GATE_ABLATION_METHODS, build_gate_ablation_runners_after_validation,
)
from .alfworld_production_runner import ALFWorldEvaluationBinding


def run_gate_ablation_dry_plan(plan, policy):
    provider = RecordedProvider(); worlds = RecordedWorldFactory(); bindings = []
    tasks, runners, budget = build_gate_ablation_runners_after_validation(
        plan, policy, world_factory=worlds, provider_factory=lambda: provider,
        evaluator_factory=lambda: bindings.append(ALFWorldEvaluationBinding(simulated=True)) or bindings[-1],
        count_tokens=offline_count_tokens)
    rows = []
    for method in GATE_ABLATION_METHODS:
        for task in tasks:
            rows.append(runners[method].run_task(task).to_dict())
    require(len(rows) == 60 and all(world.closed for _, world in worlds.created),
            "Gate ablation dry lifecycle incomplete")
    require(all(row["provenance"]["provider_network"] is False for row in rows),
            "Gate ablation dry run attempted network Provider")
    return {"status": "PASS", "results": rows, "provider_network_calls": 0,
            "recorded_provider_calls": len(provider.calls), "worlds": len(worlds.created),
            "all_worlds_closed": True, "held_out_tasks_used": 0,
            "official_evaluator_calls": 0, "budget_rows": len(budget.rows),
            "actual_usd": sum(row["actual_usd"] for row in budget.rows)}
