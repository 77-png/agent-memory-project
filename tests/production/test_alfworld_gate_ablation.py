import copy
import json
from pathlib import Path

import pytest
import hashlib

from csem.schema import SchemaError
from m6_memory_runner.alfworld_gate_ablation_runner import (
    GATE_ABLATION_METHODS, validate_gate_ablation_plan_before_provider,
)
from m6_memory_runner.alfworld_gate_ablation_dry_run import run_gate_ablation_dry_plan
from m6_memory_runner.alfworld_production_runner import TaskAccessPolicy
from m6_memory_runner.alfworld_gate_ablation_authorization import validate_generation_request


ROOT = Path(__file__).resolve().parents[2]


def plan():
    base = json.loads((ROOT / "configs/alfworld_main_experiment_pre_authorization_v1.json").read_text())
    base["methods"] = list(GATE_ABLATION_METHODS)
    base["limits"]["calls_experiment"] = 3840
    base["limits"]["usd_experiment"] = 3.0
    base["result_directory"] = "artifacts/alfworld_csem_no_gate_ablation_v1"
    for relative in ("csem/alfworld_state_memory.py",
                     "experiments/m6_memory_runner/alfworld_deepseek.py",
                     "experiments/m6_memory_runner/alfworld_production_runner.py"):
        base["source_hashes"][relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    return base


def policy():
    return TaskAccessPolicy(ROOT / "configs/alfworld_held_out_freeze_v1.json",
        ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")


def test_ablation_contract_reuses_frozen_30_task_order():
    tasks = validate_gate_ablation_plan_before_provider(plan(), policy())
    assert len(tasks) == 30
    assert tuple(x.task_id for x in tasks) == tuple(
        x["task_id"] for x in json.loads((ROOT /
        "artifacts/alfworld_main_experiment_design_20261124/candidate_manifest.json").read_text())["tasks"])


@pytest.mark.parametrize("field,value", [
    ("methods", ["CSEM Full"]),
    ("seed", 1),
])
def test_ablation_contract_fails_closed(field, value):
    changed = copy.deepcopy(plan()); changed[field] = value
    with pytest.raises(SchemaError):
        validate_gate_ablation_plan_before_provider(changed, policy())


def test_ablation_budget_drift_rejected():
    changed = copy.deepcopy(plan()); changed["limits"]["usd_experiment"] = 3.01
    with pytest.raises(SchemaError):
        validate_gate_ablation_plan_before_provider(changed, policy())


def test_60_run_zero_network_lifecycle():
    result = run_gate_ablation_dry_plan(plan(), policy())
    assert result["status"] == "PASS"
    assert len(result["results"]) == 60
    assert result["provider_network_calls"] == 0
    assert result["all_worlds_closed"] is True


def test_frozen_candidate_authorization_chain_dry_run(tmp_path):
    manifest = ROOT / "configs/alfworld_csem_gate_ablation_v2_final_pre_authorization.json"
    source = json.loads(manifest.read_text(encoding="utf-8"))
    source["result_directory"] = str(tmp_path / "fresh-results")
    for relative in ("experiments/m6_memory_runner/alfworld_production_runner.py",
                     "experiments/m6_memory_runner/alfworld_gate_ablation_execution_cli.py"):
        source["source_hashes"][relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    source_bytes = (json.dumps(source, sort_keys=True, indent=2) + "\n").encode()
    source_path = tmp_path / "source.json"
    source_path.write_bytes(source_bytes)
    digest = hashlib.sha256(source_bytes).hexdigest()
    source, paths, claim = validate_generation_request(source_path=source_path,
        expected_source_sha256=digest, policy=policy(),
        manifest_path=tmp_path / "authorized.json", record_path=tmp_path / "record.json",
        diff_path=tmp_path / "diff.json")
    assert source["real_execution_authorized"] is False
    assert source["authorization"] is None
    assert not claim.exists() and not any(path.exists() for path in paths)
