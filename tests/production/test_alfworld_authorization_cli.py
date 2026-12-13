import hashlib
import json
from pathlib import Path

import pytest

from m6_memory_runner.alfworld_authorization_cli import main


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "configs/alfworld_paid_smoke_pre_authorization_v14.json"
HELD = ROOT / "configs/alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def args(mode, source, expected=None):
    return ["--mode", mode, "--source-manifest", str(source),
            "--expected-source-sha256", expected or digest(source),
            "--held-out-manifest", str(HELD), "--exposure-ledger", str(LEDGER)]


def temporary_source(tmp_path, mutate=None):
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    data["status"] = "READY_TO_REQUEST_AUTHORIZATION"
    data["result_directory"] = str(tmp_path / "result")
    if mutate:
        mutate(data)
    path = tmp_path / "source.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def outputs(tmp_path):
    paths = [tmp_path / "authorized.json", tmp_path / "record.json", tmp_path / "diff.json"]
    flags = ["--authorized-manifest", str(paths[0]), "--authorization-record", str(paths[1]),
             "--field-diff", str(paths[2])]
    return paths, flags


def test_validate_only_and_dry_run_create_nothing(tmp_path, capsys):
    source = temporary_source(tmp_path)
    assert main(args("validate-only", source)) == 0
    paths, flags = outputs(tmp_path)
    assert main(args("dry-run", source) + flags) == 0
    assert not any(path.exists() for path in paths)
    assert not Path(str(source) + ".authorization-generated.json").exists()
    lines = capsys.readouterr().out.splitlines()
    assert all(json.loads(line)["provider_constructed"] is False for line in lines)


def test_cli_test_grant_is_single_and_never_consumed(tmp_path, capsys):
    source = temporary_source(tmp_path)
    paths, flags = outputs(tmp_path)
    command = args("authorize", source) + flags + ["--authorized-at", "TEST",
        "--authorization-source", "TEST-ONLY temporary contract"]
    assert main(command) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["authorization_consumed"] is False
    assert all(path.exists() for path in paths)
    assert not Path(str(paths[1]) + ".consumed.json").exists()
    with pytest.raises(Exception):
        main(command)


@pytest.mark.parametrize("mutation", [
    lambda data: data.__setitem__("model_id", "tampered"),
    lambda data: data["limits"].__setitem__("usd_experiment", 1.0),
    lambda data: data.__setitem__("methods", ["No Memory"]),
])
def test_cli_rejects_tampered_contract(tmp_path, mutation):
    source = temporary_source(tmp_path, mutation)
    paths, flags = outputs(tmp_path)
    with pytest.raises(Exception):
        main(args("dry-run", source) + flags)
    assert not any(path.exists() for path in paths)


def test_cli_rejects_hash_and_output_conflicts(tmp_path):
    source = temporary_source(tmp_path)
    paths, flags = outputs(tmp_path)
    with pytest.raises(Exception):
        main(args("dry-run", source, "0" * 64) + flags)
    paths[0].write_text("occupied", encoding="utf-8")
    with pytest.raises(Exception):
        main(args("dry-run", source) + flags)


def test_utf8_authorization_file_round_trips_exact_bytes(tmp_path, capsys):
    source = temporary_source(tmp_path)
    source_sha = digest(source)
    approval = (
        "我明确批准 ALFWorld Paid Smoke。\n"
        f"Manifest SHA256: `{source_sha}`\n"
        "总费用硬上限 `$0.40`；路径 `D:\\Course\\IP\\agent-memory-project`。\n"
        "引用：\"禁止自动重试\"。\n"
    )
    approval_path = tmp_path / "批准原文.txt"
    raw = approval.encode("utf-8")
    approval_path.write_bytes(raw)
    approval_sha = hashlib.sha256(raw).hexdigest()
    paths, flags = outputs(tmp_path)
    command = args("authorize", source, source_sha) + flags + [
        "--authorized-at", "TEST", "--authorization-source-file", str(approval_path),
        "--expected-authorization-source-sha256", approval_sha]
    assert main(command) == 0
    capsys.readouterr()
    record = json.loads(paths[1].read_text(encoding="utf-8"))
    assert record["authorization_source"] == approval
    assert record["authorization_source_sha256"] == approval_sha
    assert record["authorization_source_utf8_bytes"] == len(raw)


def test_utf8_authorization_file_rejects_hash_and_missing_contract_literals(tmp_path):
    source = temporary_source(tmp_path)
    paths, flags = outputs(tmp_path)
    approval_path = tmp_path / "approval.txt"
    approval_path.write_text("批准，但缺少合同字段", encoding="utf-8")
    with pytest.raises(Exception):
        main(args("authorize", source) + flags + ["--authorized-at", "TEST",
            "--authorization-source-file", str(approval_path),
            "--expected-authorization-source-sha256", "0" * 64])
    correct = digest(approval_path)
    with pytest.raises(Exception):
        main(args("authorize", source) + flags + ["--authorized-at", "TEST",
            "--authorization-source-file", str(approval_path),
            "--expected-authorization-source-sha256", correct])
    assert not any(path.exists() for path in paths)
