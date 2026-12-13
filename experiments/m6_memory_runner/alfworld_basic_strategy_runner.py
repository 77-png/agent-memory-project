"""ALFWorld Production binding for the independent Basic Strategy baseline."""
from copy import deepcopy

from csem.alfworld_basic_strategy import ALFWorldBasicStrategyMemory
from csem.schema import require
from .alfworld_production_runner import (
    ALFWorldProductionRunner, HardBudget, MemoryPartition, RunnerLimits,
    validate_plan_before_provider,
)


BASIC_METHOD = "Basic Strategy Memory"
BASIC_METHODS = (BASIC_METHOD,)


class BasicMemoryPartition(MemoryPartition):
    def __init__(self, owner, method, category, count_tokens, memory_tokens):
        require(method == BASIC_METHOD, "Invalid Basic Strategy method")
        self.owner, self.method, self.category = owner, method, category
        self.count_tokens, self.memory_tokens = count_tokens, memory_tokens
        self.adapter = ALFWorldBasicStrategyMemory(owner, count_tokens, memory_tokens)
        self.trusted = []

    def rollback(self, checkpoint):
        wire, trusted = checkpoint
        self.adapter = ALFWorldBasicStrategyMemory.restore(
            wire, self.owner, self.count_tokens, self.memory_tokens)
        self.trusted = list(trusted)


class ALFWorldBasicStrategyRunner(ALFWorldProductionRunner):
    def __init__(self, *, method, seed, world_factory, provider, evaluator_binding,
                 task_policy, budget, count_tokens, model_id, max_steps=64,
                 max_output_tokens=512, memory_tokens=4000):
        require(method == BASIC_METHOD and type(seed) is int and callable(world_factory),
                "Invalid Basic Strategy runner")
        require(callable(getattr(provider, "complete", None)) and callable(count_tokens),
                "Invalid Basic Strategy dependencies")
        require(max_steps == budget.limits.max_steps
                and max_output_tokens == budget.limits.max_output_tokens,
                "Basic Strategy runner/budget drift")
        self.method, self.seed, self.world_factory = method, seed, world_factory
        self.provider, self.evaluator_binding, self.task_policy = provider, evaluator_binding, task_policy
        self.budget, self.count_tokens, self.model_id = budget, count_tokens, model_id
        self.max_steps, self.max_output_tokens = max_steps, max_output_tokens
        self.owner = f"alfworld:{method}:seed-{seed}"
        self.partitions = {category: BasicMemoryPartition(
            self.owner + ":" + category, method, category, count_tokens, memory_tokens)
            for category in ("alf_placement", "alf_state_transform")}
        self.results = []


def validate_basic_plan_before_provider(plan, policy):
    require(tuple(plan.get("methods", ())) == BASIC_METHODS,
            "Stage B must contain only Basic Strategy Memory")
    # Reuse the frozen Production validator for every shared field/hash/task.
    shared = deepcopy(plan)
    shared["methods"] = ["No Memory", "CSEM Full"]
    tasks = validate_plan_before_provider(shared, policy)
    limits = RunnerLimits(**plan["limits"])
    require(limits.max_steps == 64 and limits.calls_per_task == 64
            and limits.calls_per_method == 384 and limits.calls_experiment == 384,
            "Stage B call contract drift")
    require(limits.usd_per_task == .05 and limits.usd_per_method == .30
            and limits.usd_experiment == .30, "Stage B cost contract drift")
    return tasks


def build_basic_runner_after_validation(plan, policy, *, world_factory, provider_factory,
                                        evaluator_factory, count_tokens):
    tasks = validate_basic_plan_before_provider(plan, policy)
    provider = provider_factory()
    limits = RunnerLimits(**plan["limits"])
    budget = HardBudget(limits)
    runner = ALFWorldBasicStrategyRunner(
        method=BASIC_METHOD, seed=plan["seed"], world_factory=world_factory,
        provider=provider, evaluator_binding=evaluator_factory(), task_policy=policy,
        budget=budget, count_tokens=count_tokens, model_id=plan["model_id"],
        max_steps=limits.max_steps, max_output_tokens=limits.max_output_tokens,
        memory_tokens=plan["memory_injection_tokens"])
    return tasks, runner, budget
