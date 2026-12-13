"""Paired ALFWorld Full-vs-no-Compatibility-Gate Production binding."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from csem.schema import require
from .alfworld_production_runner import (
    ALFWorldProductionRunner, HardBudget, RunnerLimits, validate_plan_before_provider,
)


GATE_ABLATION_METHODS = ("CSEM Full", "CSEM without Compatibility Gate")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_gate_ablation_plan_before_provider(plan, policy):
    require(tuple(plan.get("methods", ())) == GATE_ABLATION_METHODS,
            "Gate ablation method/order drift")
    require(plan.get("seed") == 0, "Gate ablation seed drift")
    shared = deepcopy(plan)
    # Reuse the frozen Production validator without changing its historical
    # two-method contract; task, source, prompt, exposure and budget checks are
    # identical.
    shared["methods"] = ["No Memory", "CSEM Full"]
    tasks = validate_plan_before_provider(shared, policy)
    require(len(tasks) == 30 and len({task.task_id for task in tasks}) == 30,
            "Gate ablation requires 30 distinct tasks")
    require(all(task.seed == plan["seed"] for task in tasks), "Gate ablation task seed drift")
    candidate = plan.get("main_candidate_manifest") or {}
    candidate_path = Path(candidate.get("path", ""))
    require(candidate_path.is_file() and _sha256(candidate_path) == candidate.get("sha256"),
            "Gate ablation candidate Manifest mismatch")
    frozen = json.loads(candidate_path.read_text(encoding="utf-8"))
    require(tuple(row["task_id"] for row in frozen["tasks"]) ==
            tuple(task.task_id for task in tasks), "Gate ablation task order drift")
    limits = RunnerLimits(**plan["limits"])
    require((limits.max_steps, limits.calls_per_task, limits.calls_per_method,
             limits.calls_experiment) == (64, 64, 1920, 3840),
            "Gate ablation call limits drift")
    require((limits.usd_per_task, limits.usd_per_method, limits.usd_experiment)
            == (.05, 1.50, 3.00), "Gate ablation cost limits drift")
    require(plan.get("protocol") == "online_prequential_empty_memory_predict_update_evaluate"
            and plan.get("memory_initialization") == "empty_per_method",
            "Gate ablation online-memory protocol drift")
    return tasks


def build_gate_ablation_runners_after_validation(plan, policy, *, world_factory,
                                                  provider_factory, evaluator_factory,
                                                  count_tokens):
    tasks = validate_gate_ablation_plan_before_provider(plan, policy)
    provider = provider_factory()  # strictly after deterministic validation
    limits = RunnerLimits(**plan["limits"])
    budget = HardBudget(limits)
    runners = {method: ALFWorldProductionRunner(
        method=method, seed=plan["seed"], world_factory=world_factory,
        provider=provider, evaluator_binding=evaluator_factory(), task_policy=policy,
        budget=budget, count_tokens=count_tokens, model_id=plan["model_id"],
        max_steps=limits.max_steps, max_output_tokens=limits.max_output_tokens,
        memory_tokens=plan["memory_injection_tokens"])
        for method in GATE_ABLATION_METHODS}
    return tasks, runners, budget
