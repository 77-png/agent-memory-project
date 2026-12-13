"""Three-method ALFWorld Main Experiment Production binding."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from csem.schema import require
from .alfworld_basic_strategy_runner import ALFWorldBasicStrategyRunner
from .alfworld_production_runner import (
    ALFWorldProductionRunner, HardBudget, RunnerLimits, validate_plan_before_provider,
)


MAIN_METHODS = ("No Memory", "Basic Strategy Memory", "CSEM Full")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_main_plan_before_provider(plan, policy):
    require(tuple(plan.get("methods", ())) == MAIN_METHODS,
            "Main Experiment method/order drift")
    shared = deepcopy(plan); shared["methods"] = ["No Memory", "CSEM Full"]
    tasks = validate_plan_before_provider(shared, policy)
    require(len(tasks) == 30 and len({task.task_id for task in tasks}) == 30,
            "Main Experiment requires 30 distinct tasks")
    candidate = plan.get("main_candidate_manifest") or {}
    candidate_path = Path(candidate.get("path", ""))
    require(candidate_path.is_file() and _sha256(candidate_path) == candidate.get("sha256"),
            "Main candidate Manifest mismatch")
    frozen = json.loads(candidate_path.read_text(encoding="utf-8"))
    require(tuple(row["task_id"] for row in frozen["tasks"]) == tuple(task.task_id for task in tasks),
            "Main task order drift")
    counts = {family: sum(task.task_family == family for task in tasks) for family in
              ("pick_and_place_simple", "pick_clean_then_place_in_recep",
               "pick_heat_then_place_in_recep")}
    require(set(counts.values()) == {10}, "Main category balance drift")
    limits = RunnerLimits(**plan["limits"])
    require((limits.max_steps, limits.calls_per_task, limits.calls_per_method,
             limits.calls_experiment) == (64, 64, 1920, 5760), "Main call limits drift")
    require((limits.usd_per_task, limits.usd_per_method, limits.usd_experiment)
            == (.05, 1.50, 4.50), "Main cost limits drift")
    require(plan.get("protocol") == "online_prequential_empty_memory_predict_update_evaluate"
            and plan.get("memory_initialization") == "empty_per_method",
            "Main online-memory protocol drift")
    return tasks


def build_main_runners_after_validation(plan, policy, *, world_factory, provider_factory,
                                        evaluator_factory, count_tokens):
    tasks = validate_main_plan_before_provider(plan, policy)
    provider = provider_factory()
    limits = RunnerLimits(**plan["limits"]); budget = HardBudget(limits)
    runners = {}
    for method in MAIN_METHODS:
        cls = ALFWorldBasicStrategyRunner if method == "Basic Strategy Memory" else ALFWorldProductionRunner
        runners[method] = cls(method=method, seed=plan["seed"], world_factory=world_factory,
            provider=provider, evaluator_binding=evaluator_factory(), task_policy=policy,
            budget=budget, count_tokens=count_tokens, model_id=plan["model_id"],
            max_steps=limits.max_steps, max_output_tokens=limits.max_output_tokens,
            memory_tokens=plan["memory_injection_tokens"])
    return tasks, runners, budget
