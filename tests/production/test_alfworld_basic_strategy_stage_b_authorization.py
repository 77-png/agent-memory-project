import hashlib
import json
from pathlib import Path

import pytest

from csem.schema import SchemaError
from m6_memory_runner.alfworld_basic_strategy_authorization import (
    generate_authorization, validate_generation_request, validate_pre_authorization,
)
from m6_memory_runner.alfworld_basic_strategy_authorization_cli import main as authorization_main
from m6_memory_runner.alfworld_basic_strategy_execution_cli import main as execution_main
from m6_memory_runner.alfworld_production_runner import TaskAccessPolicy


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "configs/alfworld_basic_strategy_64call_stage_b_pre_authorization_v1.json"
HELD = ROOT / "configs/alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy():
    return TaskAccessPolicy(HELD, LEDGER)


def temporary_source(tmp_path):
    target = tmp_path / "source.json"
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    data["result_directory"] = str(tmp_path / "result")
    target.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    return target


def test_validate_and_dry_run_are_side_effect_free(tmp_path):
    source = temporary_source(tmp_path)
    common = ["--source-manifest", str(source), "--expected-source-sha256", digest(source),
              "--held-out-manifest", str(HELD), "--exposure-ledger", str(LEDGER)]
    assert authorization_main(["--mode", "validate-only", *common]) == 0
    outputs = [str(tmp_path / name) for name in ("authorized.json", "record.json", "diff.json")]
    assert authorization_main(["--mode", "dry-run", *common,
        "--authorized-manifest", outputs[0], "--authorization-record", outputs[1],
        "--field-diff", outputs[2]]) == 0
    assert not any(Path(item).exists() for item in outputs)
    assert execution_main(["--mode", "validate-only", "--manifest", str(source),
        "--held-out-manifest", str(HELD), "--exposure-ledger", str(LEDGER)]) == 0


def test_tamper_and_budget_increase_fail_before_outputs(tmp_path):
    source = temporary_source(tmp_path)
    outputs = tuple(tmp_path / name for name in ("authorized.json", "record.json", "diff.json"))
    data = json.loads(source.read_text())
    data["limits"]["usd_experiment"] = .31
    source.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    with pytest.raises(SchemaError):
        validate_generation_request(source_path=source, expected_source_sha256=digest(source),
            policy=policy(), manifest_path=outputs[0], record_path=outputs[1], diff_path=outputs[2])
    assert not any(path.exists() for path in outputs)


def test_test_only_grant_is_atomic_and_contract_bound(tmp_path):
    source = temporary_source(tmp_path)
    outputs = tuple(tmp_path / name for name in ("authorized.json", "record.json", "diff.json"))
    approval = f"TEST ONLY {digest(source)} $0.05 $0.30 $0.30"
    result = generate_authorization(source_path=source, expected_source_sha256=digest(source),
        policy=policy(), manifest_path=outputs[0], record_path=outputs[1], diff_path=outputs[2],
        authorized_at="TEST", authorization_source=approval)
    assert result["authorization_id"].startswith("alfworld-basic-stage-b-")
    with pytest.raises(SchemaError):
        generate_authorization(source_path=source, expected_source_sha256=digest(source),
            policy=policy(), manifest_path=outputs[0], record_path=outputs[1], diff_path=outputs[2],
            authorized_at="TEST", authorization_source=approval)
