"""Recorded-provider, zero-network ALFWorld Production dry run."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import re

from csem.schema import require
from .alfworld_production_runner import (
    ActorResponse, ActorWorldSession, ALFWorldEvaluationBinding, ProviderUsage,
    build_runners_after_validation,
)


class RecordedProvider:
    def __init__(self):
        self.network = False
        self.calls = []
        self.fail_at_call = None

    def complete(self, **request):
        if self.fail_at_call is not None and len(self.calls) + 1 == self.fail_at_call:
            raise RuntimeError("recorded_provider_failure")
        actions = request["available_actions"]
        require(actions, "Recorded Provider received no actions")
        action = actions[0]
        input_tokens = max(1, len(request["prompt"].split()))
        response = ActorResponse("Follow the next recorded public action.", action,
            ProviderUsage(input_tokens, 12, 0, 0, 0.001))
        self.calls.append({key: request[key] for key in
                           ("model", "temperature", "max_output_tokens", "task_id", "method")}
                          | {"action": action, "network": False})
        return response


class RecordedNativeWorld:
    def __init__(self, goal, actions):
        self.goal = goal
        self.actions = tuple(actions)
        self.position = 0
        self.closed = False

    def _info(self):
        done = self.position >= len(self.actions)
        return {"admissible_commands": [] if done else [self.actions[self.position]],
                "won": done, "score": int(done), "max_score": 1,
                "expert_plan": ["hidden-never-returned"], "phase2c_hidden": "hidden"}

    def reset(self):
        return ("-= Recorded ALFWorld development task =-\nYour task is to: " + self.goal,
                self._info())

    def step(self, action):
        require(self.position < len(self.actions) and action == self.actions[self.position],
                "Recorded action mismatch")
        self.position += 1
        done = self.position >= len(self.actions)
        return f"Public recorded observation after {action}.", int(done), done, self._info()

    def close(self):
        self.closed = True


def _surface(value):
    return re.sub(r"(?<!^)(?=[A-Z])", " ", value).lower()


def goal_and_actions(task):
    directory = task.task_id.split("/")[1]
    parts = directory.split("-")
    obj, target = _surface(parts[1]), _surface(parts[3])
    if task.task_family == "pick_and_place_simple":
        return f"put a {obj} in {target}.", (
            "take current object from current source", "move current object to current target")
    if task.task_family == "pick_two_obj_and_place":
        return f"put two {obj}s in {target}.", (
            "take first object from source", "move first object to target",
            "take second object from source", "move second object to target")
    operation = ("clean" if task.task_family.startswith("pick_clean") else
                 "cool" if task.task_family.startswith("pick_cool") else "heat")
    return f"{operation} some {obj} and put it in {target}.", (
        "take current object from current source",
        f"{operation} current object with current public appliance",
        "move current object to current target")


class RecordedWorldFactory:
    def __init__(self):
        self.created = []

    def __call__(self, task):
        goal, actions = goal_and_actions(task)
        world = ActorWorldSession(RecordedNativeWorld(goal, actions))
        self.created.append((task.task_id, world))
        return world


def offline_count_tokens(text):
    return max(1, len(text.split()))


def run_dry_plan(plan, policy):
    provider = RecordedProvider()
    worlds = RecordedWorldFactory()
    bindings = []
    tasks, runners, budget = build_runners_after_validation(
        plan, policy, world_factory=worlds, provider_factory=lambda: provider,
        evaluator_factory=lambda: bindings.append(ALFWorldEvaluationBinding(simulated=True)) or bindings[-1],
        count_tokens=offline_count_tokens)
    rows = []
    for method in plan["methods"]:
        for task in tasks:
            result = runners[method].run_task(task)
            rows.append(result.to_dict())
    csem_rows = [row for row in rows if row["method"] == "CSEM Full"]
    no_memory_rows = [row for row in rows if row["method"] == "No Memory"]
    require(all(row["memory_operations"]["injection_count"] == 0 for row in no_memory_rows),
            "No Memory injected cross-task memory")
    require(any(row["memory_operations"]["injection_count"] > 0 for row in csem_rows),
            "CSEM never exercised cross-task injection")
    require(all(world.closed for _, world in worlds.created), "Recorded World leak")
    return {
        "schema_version": "alfworld-production-zero-provider-dry-run-v1",
        "status": "PASS", "tasks_per_method": len(tasks), "methods": list(plan["methods"]),
        "results": rows, "provider": {"network_calls": 0, "recorded_calls": len(provider.calls)},
        "evaluation_binding": {"official_environment_calls": 0,
                               "simulated_binding_calls": sum(len(item.audit) for item in bindings),
                               "all_after_memory_update": all(row["phase"] == "after_memory_update"
                                   for item in bindings for row in item.audit)},
        "budget": {"settled_requests": len(budget.rows), "rejections": budget.rejections,
                   "actual_usd": sum(row["actual_usd"] for row in budget.rows)},
        "held_out_tasks_used": 0,
        "worlds_created": len(worlds.created),
        "all_worlds_closed": all(world.closed for _, world in worlds.created),
    }


def run_dry_preflight(plan, policy):
    lifecycle = run_dry_plan(plan, policy)

    budget_plan = deepcopy(plan)
    budget_plan["limits"]["usd_per_task"] = 0.0
    budget_plan["limits"]["usd_per_method"] = 0.0
    budget_plan["limits"]["usd_experiment"] = 0.0
    budget_provider = RecordedProvider()
    budget_worlds = RecordedWorldFactory()
    tasks, runners, budget = build_runners_after_validation(
        budget_plan, policy, world_factory=budget_worlds,
        provider_factory=lambda: budget_provider,
        evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
        count_tokens=offline_count_tokens)
    before = runners["CSEM Full"].partitions[tasks[0].category].adapter.snapshot_hash()
    try:
        runners["CSEM Full"].run_task(tasks[0])
    except RuntimeError as error:
        require("hard budget" in str(error), "Unexpected budget probe failure")
    else:
        raise AssertionError("Zero budget did not reject request")
    after = runners["CSEM Full"].partitions[tasks[0].category].adapter.snapshot_hash()
    budget_probe = {"status": "PASS", "provider_calls": len(budget_provider.calls),
                    "rejections": budget.rejections, "snapshot_unchanged": before == after,
                    "worlds_closed": all(world.closed for _, world in budget_worlds.created)}
    require(budget_probe["provider_calls"] == 0 and budget_probe["snapshot_unchanged"]
            and budget_probe["worlds_closed"], "Budget rejection was not fail closed")

    invalid_plan = deepcopy(plan)
    invalid_plan["prompt_sha256"] = "0" * 64
    provider_initializations = []
    try:
        build_runners_after_validation(invalid_plan, policy,
            world_factory=RecordedWorldFactory(),
            provider_factory=lambda: provider_initializations.append(True) or RecordedProvider(),
            evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
            count_tokens=offline_count_tokens)
    except Exception:
        pass
    else:
        raise AssertionError("Tampered plan passed validation")
    pre_provider_probe = {"status": "PASS", "provider_initializations": len(provider_initializations)}
    require(not provider_initializations, "Provider initialized before deterministic validation")

    failure_provider = RecordedProvider()
    failure_provider.fail_at_call = 1
    failure_worlds = RecordedWorldFactory()
    tasks, runners, _ = build_runners_after_validation(
        plan, policy, world_factory=failure_worlds,
        provider_factory=lambda: failure_provider,
        evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
        count_tokens=offline_count_tokens)
    partition = runners["CSEM Full"].partitions[tasks[0].category]
    before = partition.adapter.snapshot_hash()
    try:
        runners["CSEM Full"].run_task(tasks[0])
    except RuntimeError as error:
        require("recorded_provider_failure" in str(error), "Unexpected rollback probe failure")
    else:
        raise AssertionError("Recorded provider failure did not stop task")
    rollback_probe = {"status": "PASS", "snapshot_unchanged": before == partition.adapter.snapshot_hash(),
                      "worlds_closed": all(world.closed for _, world in failure_worlds.created),
                      "completed_results": len(runners["CSEM Full"].results)}
    require(rollback_probe["snapshot_unchanged"] and rollback_probe["worlds_closed"]
            and rollback_probe["completed_results"] == 0, "Failure rollback was incomplete")

    return {"schema_version": "alfworld-production-zero-provider-preflight-v1",
            "status": "PASS", "lifecycle": lifecycle, "budget_rejection": budget_probe,
            "pre_provider_fail_closed": pre_provider_probe, "rollback": rollback_probe}

