import hashlib
import json
from pathlib import Path

import pytest

from m6_memory_runner.alfworld_authorization_cli import main


ROOT = Path(__file__).resolve().parents[2]
HELD = ROOT / "configs/alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source(tmp_path, frozen, name):
    data = json.loads((ROOT / frozen).read_text(encoding="utf-8"))
    data["result_directory"] = str(tmp_path / (name + "_result"))
    # Historical manifests remain immutable. Test copies deliberately rebind
    # every source dependency to the current tree so only the budget-text
    # contract varies.
    for relative in tuple(data["source_hashes"]):
        target = ROOT / relative
        if target.is_file():
            data["source_hashes"][relative] = digest(target)
    path = tmp_path / (name + ".json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def command(tmp_path, source_path, approval):
    approval_path = tmp_path / (source_path.stem + "_批准原文.md")
    raw = approval.encode("utf-8")
    approval_path.write_bytes(raw)
    outputs = [tmp_path / (source_path.stem + suffix)
               for suffix in ("_authorized.json", "_record.json", "_diff.json")]
    args = ["--mode", "authorize", "--source-manifest", str(source_path),
        "--expected-source-sha256", digest(source_path), "--held-out-manifest", str(HELD),
        "--exposure-ledger", str(LEDGER), "--authorized-manifest", str(outputs[0]),
        "--authorization-record", str(outputs[1]), "--field-diff", str(outputs[2]),
        "--authorized-at", "TEST", "--authorization-source-file", str(approval_path),
        "--expected-authorization-source-sha256", hashlib.sha256(raw).hexdigest()]
    return args, outputs, raw


def approval(source_path, task, method, global_):
    return ("我明确批准测试合同。\n"
            f"Manifest SHA256: `{digest(source_path)}`\n"
            f"每任务 `{task}`，每方法 `{method}`，全局 `{global_}`。\n"
            "路径 `D:\\Course\\IP\\agent-memory-project`；禁止自动重试。\n")


def test_old_040_and_new_060_contracts_both_pass(tmp_path):
    old = source(tmp_path, "configs/alfworld_paid_smoke_pre_authorization_v14.json", "old")
    new = source(tmp_path, "configs/alfworld_positive_transfer_pre_authorization_v3.json", "new")
    for item, values in ((old, ("$0.05", "$0.20", "$0.40")),
                         (new, ("$0.05", "$0.30", "$0.60"))):
        args, outputs, _ = command(tmp_path, item, approval(item, *values))
        assert main(args) == 0
        assert all(path.exists() for path in outputs)


@pytest.mark.parametrize("values", [
    ("$0.05", "$0.30", "$0.40"),
    ("$0.05", "$0.30", "missing"),
    ("$0.05", "$0.31", "$0.60"),
    ("$0.06", "$0.30", "$0.60"),
])
def test_wrong_or_missing_budget_fails_before_outputs(tmp_path, values):
    src = source(tmp_path, "configs/alfworld_positive_transfer_pre_authorization_v3.json",
                 "bad_" + values[-1].replace("$", ""))
    args, outputs, _ = command(tmp_path, src, approval(src, *values))
    with pytest.raises(Exception):
        main(args)
    assert not any(path.exists() for path in outputs)
    assert not Path(str(src) + ".authorization-generated.json").exists()


def test_utf8_markdown_budget_source_round_trips(tmp_path):
    src = source(tmp_path, "configs/alfworld_positive_transfer_pre_authorization_v3.json", "utf8")
    text = approval(src, "$0.05", "$0.30", "$0.60") + "中文、引号‘测试’与 `$符号`。\n"
    args, outputs, raw = command(tmp_path, src, text)
    assert main(args) == 0
    record = json.loads(outputs[1].read_text(encoding="utf-8"))
    assert record["authorization_source"] == text
    assert record["authorization_source_utf8_bytes"] == len(raw)
