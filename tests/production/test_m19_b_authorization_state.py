import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from csem.schema import SchemaError
from reports.m19_b_pace_standard50 import controller


def test_authorization_state_transitions(tmp_path):
    cli = controller.recorded.cli
    approval = tmp_path / "approval.json"
    output = tmp_path / "attempt"
    marker = tmp_path / "approval.json.consumed.json"
    identity = {"authorization_id": "test", "manifest_sha256": "test"}

    controller.check_attempt_state(cli, "preflight", output, approval, identity)
    controller.check_attempt_state(cli, "authorize", output, approval, identity)
    with pytest.raises(SchemaError, match="Authorization mismatch"):
        controller.check_attempt_state(cli, "real", output, approval, identity)

    approval.write_text(json.dumps(identity), encoding="utf8")
    controller.check_attempt_state(cli, "preflight", output, approval, identity)
    controller.check_attempt_state(cli, "real", output, approval, identity)
    with pytest.raises(SchemaError, match="Authorization already exists"):
        controller.check_attempt_state(cli, "authorize", output, approval, identity)
    with pytest.raises(SchemaError, match="Authorization mismatch"):
        controller.check_attempt_state(cli, "real", output, approval, {"authorization_id": "other"})

    cli.consume(approval, "test", "test")
    assert marker.is_file()
    for mode in ("preflight", "authorize", "real"):
        with pytest.raises(SchemaError, match="Attempt already used"):
            controller.check_attempt_state(cli, mode, output, approval, identity)
    with pytest.raises(FileExistsError):
        cli.consume(approval, "test", "test")

    marker.unlink()
    output.mkdir()
    for mode in ("preflight", "authorize", "real"):
        with pytest.raises(SchemaError, match="Attempt already used"):
            controller.check_attempt_state(cli, mode, output, approval, identity)


def test_load_contract_accepts_matching_authorization_for_real(tmp_path):
    cli = controller.recorded.cli
    manifest = controller.HERE / "lite_manifest.json"
    sha = cli.sha(manifest)
    contract = cli.read(manifest)
    plan = cli.read(contract["parent_manifest"])
    anchor = cli.read(cli.ANCHOR)
    boundary = cli.read(anchor["boundary_evidence"])["native_bindings"]
    contract["output"] = str(tmp_path / "attempt")
    contract["authorization_path"] = str(tmp_path / "approval.json")
    approval = tmp_path / "approval.json"
    identity = dict(authorization_id="m19-b-lite-" + sha, manifest_sha256=sha, budget_usd=2.50,
                    output=(tmp_path / "attempt").as_posix())
    approval.write_text(json.dumps(identity), encoding="utf8")
    original_read = cli.read

    def read(path):
        return contract if path == manifest else original_read(path)

    class FakeWorlds:
        def __init__(self, *args):
            pass

        def resolve_task_files(self, task):
            pass

    with patch.object(cli, "read", side_effect=read), \
            patch.object(sys, "executable", plan["python"]), \
            patch.object(controller, "version", side_effect=lambda name: plan["packages"][name]), \
            patch.object(cli, "native_bindings", return_value=boundary), \
            patch.object(cli, "prompt_sha256", return_value=plan["prompt_sha256"]), \
            patch.object(cli, "Standard50NativeFactory", FakeWorlds):
        loaded = controller.load_contract("lite", sha, "real")
    assert len(loaded[4]) == 50


def test_authorize_then_real_consumes_once_without_network(tmp_path):
    cli = controller.recorded.cli
    sha = "a" * 64
    approval = tmp_path / "approval.json"
    output = tmp_path / "attempt"
    contract = {"arm": "PACE-Lite", "dynamic_retrieval": True}
    identity = dict(authorization_id="m19-b-lite-" + sha, manifest_sha256=sha, budget_usd=2.50,
                    output=output.as_posix())
    phrase = f"APPROVE M19-B PACE-LITE STANDARD50 {sha} USD 2.50 50 TASKS ONE ATTEMPT NO RETRY"

    def load(arm, actual_sha, mode):
        assert arm == "lite" and actual_sha == sha
        controller.check_attempt_state(cli, mode, output, approval, identity)
        return cli, None, contract, {}, (), None, output, approval

    with patch.object(controller, "load_contract", side_effect=load), \
            patch.object(sys.stdin, "isatty", return_value=True), \
            patch("builtins.input", return_value=phrase), \
            patch.object(controller, "execute") as execute:
        with patch.object(sys, "argv", ["controller", "lite", "authorize", "--sha256", sha]):
            controller.main()
        assert json.loads(approval.read_text(encoding="utf8")) == identity
        with patch.object(sys, "argv", ["controller", "lite", "real", "--sha256", sha]):
            controller.main()
            with pytest.raises(SchemaError, match="Attempt already used"):
                controller.main()
        execute.assert_called_once()
        assert Path(str(approval) + ".consumed.json").is_file()
