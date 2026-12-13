"""Strict three-method baseline protocol; importing performs no I/O."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from csem.schema import require
from .runtime_config import BASELINE_METHODS


SCHEMA_VERSION="m6-unified-result-v1"
TASK_IDS=("024c982_1","024c982_2")
SEEDS=(0,)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def memory_counts(snapshot):
    data=json.loads(snapshot) if isinstance(snapshot,str) else snapshot
    return {"structured":len(data.get("strategies",[])),
            "basic":len(data.get("basic_strategies",[])),
            "total":len(data.get("strategies",[]))+len(data.get("basic_strategies",[]))}


def audit_counts(audit):
    audit=audit or {};decisions=audit.get("decisions") or []
    accepted=[x for x in decisions if x.get("accepted")]
    rejected=audit.get("rejected") or []
    return {"retrieved":len(decisions),"compatible":sum(x.get("status")=="Compatible" for x in decisions),
            "conflict":sum(x.get("status")=="Conflict" for x in decisions),
            "unknown":sum(x.get("status")=="Unknown" for x in decisions),
            "accepted":len(accepted),"rejected":len(rejected),
            "injected_ids":[x.get("strategy_id") for x in accepted
                            if x.get("strategy_id") not in {r.get("strategy_id") for r in rejected}],
            "injection_tokens":int(audit.get("context_tokens",0))}


def validate_unified_result_row(row):
    require(type(row) is dict and row.get("schema_version")==SCHEMA_VERSION,
            "Unified result schema mismatch")
    require(row.get("protocol_id")=="m6-unified-baseline-v1" and row.get("method") in BASELINE_METHODS,
            "Unified result protocol/method mismatch")
    require(row.get("task_id") in TASK_IDS and row.get("seed")==0
            and type(row.get("position")) is int,"Unified result task identity mismatch")
    require(type(row.get("official_success")) is bool and row.get("status") in
            {"completed","failed","budget_stopped","evaluation_blocked"},"Unified result status mismatch")
    metrics=row.get("metrics") or {};memory=row.get("memory") or {}
    for key in ("actor_calls","provider_requests","input_tokens","output_tokens",
                "cached_input_tokens","reasoning_tokens"):
        require(type(metrics.get(key)) is int and metrics[key]>=0,"Invalid metric: "+key)
    for key in ("api_cost_usd","provider_latency_seconds","wall_seconds"):
        require(type(metrics.get(key)) is float and metrics[key]>=0,"Invalid metric: "+key)
    for key in ("snapshot_before_count","snapshot_after_count","snapshot_after_bytes",
                "formation_added","retrieval_count","injection_count","injection_tokens"):
        require(type(memory.get(key)) is int and memory[key]>=0,"Invalid memory metric: "+key)
    require(type(memory.get("snapshot_before_sha256")) is str
            and type(memory.get("snapshot_after_sha256")) is str
            and type(memory.get("injected_ids")) is list,"Invalid snapshot/injection evidence")
    return row


def validate_unified_manifest(path, *, repo_root, appworld_root, output=None, real=False):
    """Validate all deterministic contracts before any provider construction."""
    path=Path(path);repo_root=Path(repo_root).resolve();appworld_root=Path(appworld_root).resolve()
    data=json.loads(path.read_text(encoding="utf-8"))
    require(data.get("protocol_id")=="m6-unified-baseline-v1","Protocol id drift")
    require(tuple(data.get("methods",()))==BASELINE_METHODS,"Baseline method whitelist drift")
    require(tuple(data.get("task_ids",()))==TASK_IDS and tuple(data.get("seeds",()))==SEEDS,
            "Task/order/seed drift")
    require(data.get("evaluation_protocol")=="online_prequential_predict_then_update",
            "Evaluation protocol drift")
    require(data.get("generator_max_calls")==24 and data.get("memory_operation_max_calls")==4
            and data.get("aggregate_calls_per_task")==28,"Call budget drift")
    require(data.get("max_react_rounds")==24 and data.get("memory_injection_tokens")==4000,
            "ReAct/memory budget drift")
    require(data.get("per_task_usd")==.03 and data.get("per_method_usd")==.06
            and data.get("experiment_total_usd")==.18,"USD cap drift")
    require(data.get("execution_usd")==.02 and data.get("memory_usd")==.01,
            "Phase budget drift")
    require(data.get("automatic_retry") is False,"Automatic retry must remain disabled")
    require(data.get("official_scoring_isolation",{}).get("score_to_memory") is False,
            "Official-score leakage")
    require(data.get("initial_memory_policy")=="empty_isolated_per_method","Initial-memory drift")
    require(data.get("real_execution_authorized") is (True if real else False),
            "Authorization-state misuse")
    require(data.get("authorization") is not None if real else data.get("authorization") is None,
            "Authorization record mismatch")
    external={"v11_agent.py":appworld_root/"experiments/memory_benchmark_v11/agent.py",
      "v11_runner.py":appworld_root/"experiments/memory_benchmark_v11/runner.py",
      "v11_learning.py":appworld_root/"experiments/memory_benchmark_v11/learning.py",
      "base_provider_llm.py":appworld_root/"experiments/memory_benchmark/llm.py",
      "v11_metering.py":appworld_root/"experiments/memory_benchmark_v11/metering.py"}
    for relative,expected in data.get("source_hashes",{}).items():
        target=external.get(relative,(repo_root/relative).resolve())
        require(target.is_file() and sha256(target)==expected,"Source hash mismatch: "+relative)
    for task_id,expected in data.get("task_spec_hashes",{}).items():
        target=appworld_root/"data/tasks"/task_id/"specs.json"
        require(target.is_file() and sha256(target)==expected,"Task spec hash mismatch: "+task_id)
    require(set(data.get("task_spec_hashes",{}))==set(TASK_IDS),"Task hash coverage drift")
    expected_output=Path(data["result_directory"])
    if output is not None:require(Path(output)==expected_output,"Output path mismatch")
    require(not expected_output.exists(),"Output directory already exists")
    return data


def unified_mock_preflight(manifest, *, appworld_root, count_tokens=len):
    """Exercise all three real hooks through the existing zero-network lifecycle."""
    from .production_preflight import run_preflight
    result=run_preflight(appworld_root,methods=list(BASELINE_METHODS),count_tokens=count_tokens)
    rows={x["method"]:x for x in result["methods"]}
    require(tuple(rows)==BASELINE_METHODS,"Mock method order drift")
    no=rows["No Memory"];basic=rows["Basic Strategy Memory"];full=rows["CSEM Full"]
    require(no["t1_added"]==0 and no["strategies"]==0 and no["basic_strategies"]==0,
            "No Memory wrote persistent state")
    require(basic["t1_added"]>0 and basic["basic_strategies"]>0 and basic["strategies"]==0,
            "Basic Strategy formation/storage contract failed")
    require(full["t1_added"]>0 and full["strategies"]>0 and full["basic_strategies"]==0,
            "CSEM formation/storage contract failed")
    require(result["snapshot_hashes_unique"] and result["nonempty_failure_rollback"]
            and result["overbudget_stop_and_rollback"],"Isolation/rollback contract failed")
    require(all(result["cap_stop_checks"].values()) and result["mock_provider_network_calls"]==0,
            "Budget/network contract failed")
    return {"status":"UNIFIED_BASELINE_MOCK_READY","protocol_id":manifest["protocol_id"],
            "methods":result["methods"],"cap_stop_checks":result["cap_stop_checks"],
            "snapshot_hashes_unique":result["snapshot_hashes_unique"],
            "rollback_safe":result["nonempty_failure_rollback"],"paid_calls":0,
            "provider_initialized":False,"benchmark_runs":0}


def run_authorized_unified_baseline(manifest,bundle,output,authorization_id,runtime_configs):
    """Delegate execution to the shared Production controller with a strict method set."""
    require(tuple(manifest.get("methods",()))==BASELINE_METHODS,"Unified method drift")
    from .production_runtime import run_authorized_methods
    return run_authorized_methods(manifest,bundle,output,authorization_id,runtime_configs,
                                  methods=BASELINE_METHODS,protocol_id=manifest["protocol_id"])
