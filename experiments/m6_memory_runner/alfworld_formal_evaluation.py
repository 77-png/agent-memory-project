"""Isolated held-out ALFWorld formal-evaluation contract.

This module does not alter the development-only TaskSpec/TaskAccessPolicy.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path

from csem.schema import require
from .alfworld_production_runner import (
    PLACEMENT_FAMILIES, STATE_FAMILIES, RunnerLimits, TaskAccessPolicy, TaskSpec,
)

FORMAL_METHODS = ("No Memory", "Basic Strategy Memory", "CSEM Full")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class FormalTaskSpec(TaskSpec):
    def __post_init__(self):
        require(self.split in {"valid_seen", "valid_unseen"}, "Formal task must use frozen validation split")
        require(self.task_family in STATE_FAMILIES | PLACEMENT_FAMILIES, "Unsupported ALFWorld task family")
        require(self.category in {"alf_placement", "alf_state_transform"}, "Invalid task category")
        require(type(self.seed) is int and self.seed == 0 and bool(self.task_id), "Invalid formal identity")
        for value in (self.gamefile_sha256, self.trajectory_sha256, self.initial_state_sha256):
            require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "Invalid task hash")


class FormalTaskAccessPolicy(TaskAccessPolicy):
    """Narrow TaskAccessPolicy subtype bound only to the immutable formal set."""
    def __init__(self, held_out_manifest_path, expected_sha256):
        require(sha256(held_out_manifest_path) == expected_sha256, "Held-out Manifest hash mismatch")
        frozen = json.loads(Path(held_out_manifest_path).read_text(encoding="utf-8"))
        require(frozen.get("status") == "FROZEN_NOT_AUTHORIZED"
                and frozen.get("real_execution_authorized") is False
                and frozen.get("task_count") == 100, "Invalid held-out freeze")
        require(tuple(frozen["task_order"]) == tuple(x["canonical_id"] for x in frozen["tasks"]),
                "Held-out order mismatch")
        self.manifest_sha256 = expected_sha256
        self.order = tuple(frozen["task_order"])
        self.rows = {x["canonical_id"]: x for x in frozen["tasks"]}

    def tasks(self):
        return tuple(FormalTaskSpec(task_id=x["canonical_id"], split=x["split"],
            task_family=x["task_family"], category=x["category"],
            gamefile_sha256=x["gamefile_sha256"], trajectory_sha256=x["trajectory_sha256"],
            initial_state_sha256=x["initial_state_sha256"], seed=x["seed"])
            for x in (self.rows[key] for key in self.order))

    def validate(self, task):
        require(isinstance(task, FormalTaskSpec), "Development task cannot enter formal evaluation")
        source = self.rows.get(task.task_id)
        require(source is not None, "Task is not in frozen formal set")
        expected = FormalTaskSpec(task_id=source["canonical_id"], split=source["split"],
            task_family=source["task_family"], category=source["category"],
            gamefile_sha256=source["gamefile_sha256"], trajectory_sha256=source["trajectory_sha256"],
            initial_state_sha256=source["initial_state_sha256"], seed=source["seed"])
        require(task == expected, "Formal task identity/hash drift")
        return source


def validate_formal_plan(plan, policy, repo_root="."):
    require(tuple(plan.get("methods", ())) == FORMAL_METHODS, "Formal method/order drift")
    require(plan.get("seed") == 0 and plan.get("automatic_retries") is False, "Seed/retry drift")
    require(plan.get("protocol") == "sequential_online_prequential_predict_update_evaluate"
            and plan.get("memory_initialization") == "independent_empty_store_per_method",
            "Formal online protocol drift")
    require(plan.get("held_out_manifest", {}).get("sha256") == policy.manifest_sha256,
            "Formal held-out binding drift")
    tasks = policy.tasks()
    require(tuple(plan.get("task_order", ())) == tuple(x.task_id for x in tasks), "Formal task order drift")
    require(len(tasks) == 100 and sum(x.category == "alf_placement" for x in tasks) == 50
            and sum(x.category == "alf_state_transform" for x in tasks) == 50, "Formal balance drift")
    limits = RunnerLimits(**plan["limits"])
    require((limits.max_steps, limits.calls_per_task, limits.calls_per_method,
             limits.calls_experiment) == (64, 64, 6400, 19200), "Formal call limits drift")
    require((limits.usd_per_task, limits.usd_per_method, limits.usd_experiment) == (.05, 5.0, 15.0),
            "Formal cost limits drift")
    root = Path(repo_root)
    for relative, expected in plan.get("source_hashes", {}).items():
        target = root / relative
        require(target.is_file() and sha256(target) == expected, "Formal source mismatch: " + relative)
    require(not Path(plan["result_directory"]).exists(), "Formal output already exists")
    return tasks
