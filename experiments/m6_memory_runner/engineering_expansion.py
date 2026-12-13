"""Frozen 20-task, three-method M6 engineering expansion protocol."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from csem.schema import require
from .runtime_config import BASELINE_METHODS


PROTOCOL_ID = "m6-engineering-expansion-v1"
TASK_STREAMS = (
    ("229360a_1", "229360a_2", "229360a_3"),
    ("3ab5b8b_1", "3ab5b8b_2", "3ab5b8b_3"),
    ("425a494_1", "425a494_2", "425a494_3"),
    ("6171bbc_1", "6171bbc_2", "6171bbc_3"),
    ("652485c_1", "652485c_2", "652485c_3"),
    ("aa8502b_1", "aa8502b_2", "aa8502b_3"),
    ("b7a9ee9_1", "b7a9ee9_2"),
)
TASK_IDS = tuple(task for stream in TASK_STREAMS for task in stream)
SEEDS = (0,)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_expansion_manifest(path, *, repo_root, appworld_root, output=None, real=False):
    path = Path(path)
    repo_root = Path(repo_root).resolve()
    appworld_root = Path(appworld_root).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data.get("protocol_id") == PROTOCOL_ID, "Expansion protocol drift")
    require(tuple(data.get("methods", ())) == BASELINE_METHODS, "Expansion method drift")
    require(tuple(data.get("task_ids", ())) == TASK_IDS, "Expansion task/order drift")
    require(tuple(tuple(x) for x in data.get("task_streams", ())) == TASK_STREAMS,
            "Expansion stream boundary drift")
    require(tuple(data.get("seeds", ())) == SEEDS, "Expansion seed drift")
    require(data.get("evaluation_protocol") == "online_prequential_predict_then_update",
            "Expansion evaluation protocol drift")
    require(data.get("initial_memory_policy") == "empty_isolated_per_method",
            "Expansion initial-memory drift")
    require(data.get("generator_max_calls") == 24
            and data.get("memory_operation_max_calls") == 4
            and data.get("aggregate_calls_per_task") == 28, "Expansion call budget drift")
    require(data.get("max_react_rounds") == 24 and data.get("memory_injection_tokens") == 4000,
            "Expansion ReAct/memory budget drift")
    require(data.get("per_task_usd") == .03 and data.get("per_method_usd") == .60
            and data.get("experiment_total_usd") == 1.80, "Expansion USD cap drift")
    require(data.get("task_execution_cap") == 60
            and data.get("experiment_actor_call_cap") == 1440
            and data.get("experiment_aggregate_call_cap") == 1680,
            "Expansion global cap drift")
    require(data.get("automatic_retry") is False, "Expansion retry drift")
    require(data.get("official_scoring_isolation", {}).get("score_to_memory") is False,
            "Expansion official-score leakage")
    require(data.get("real_execution_authorized") is (True if real else False),
            "Expansion authorization-state misuse")
    require((data.get("authorization") is not None) is real, "Expansion authorization record mismatch")
    external = {
        "v11_agent.py": appworld_root / "experiments/memory_benchmark_v11/agent.py",
        "v11_runner.py": appworld_root / "experiments/memory_benchmark_v11/runner.py",
        "v11_learning.py": appworld_root / "experiments/memory_benchmark_v11/learning.py",
        "base_provider_llm.py": appworld_root / "experiments/memory_benchmark/llm.py",
        "v11_metering.py": appworld_root / "experiments/memory_benchmark_v11/metering.py",
    }
    for relative, expected in data.get("source_hashes", {}).items():
        target = external.get(relative, (repo_root / relative).resolve())
        require(target.is_file() and sha256(target) == expected, "Expansion source hash mismatch: " + relative)
    for task_id, expected in data.get("task_spec_hashes", {}).items():
        target = appworld_root / "data/tasks" / task_id / "specs.json"
        require(target.is_file() and sha256(target) == expected, "Expansion task hash mismatch: " + task_id)
    require(set(data.get("task_spec_hashes", {})) == set(TASK_IDS), "Expansion task hash coverage drift")
    frozen = data.get("pilot_config") or {}
    require(sha256(frozen["path"]) == frozen["sha256"], "Expansion frozen config hash mismatch")
    expected_output = Path(data["result_directory"])
    if output is not None:
        require(Path(output) == expected_output, "Expansion output path mismatch")
    require(not expected_output.exists(), "Expansion output already exists")
    return data


def expansion_mock_preflight(manifest, *, appworld_root, count_tokens=len):
    from .unified_baseline import unified_mock_preflight
    result = unified_mock_preflight(manifest, appworld_root=appworld_root, count_tokens=count_tokens)
    result["status"] = "ENGINEERING_EXPANSION_MOCK_READY"
    result["protocol_id"] = PROTOCOL_ID
    result["task_count"] = len(TASK_IDS)
    result["task_execution_cap"] = 60
    return result


def run_authorized_engineering_expansion(manifest, bundle, output, authorization_id, runtime_configs):
    from .production_runtime import run_authorized_methods
    return run_authorized_methods(manifest, bundle, output, authorization_id, runtime_configs,
                                  methods=BASELINE_METHODS, protocol_id=PROTOCOL_ID)
