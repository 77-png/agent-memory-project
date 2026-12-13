import json
from pathlib import Path

import pytest

from m6_memory_runner.alfworld_execution_cli import execute_authorized, main


ROOT=Path(__file__).resolve().parents[2]


def test_validate_only_never_constructs_provider_or_consumes(capsys):
    assert main(["--mode","validate-only","--manifest",
        str(ROOT/"configs/alfworld_paid_smoke_pre_authorization_v14.json")])==0
    row=json.loads(capsys.readouterr().out)
    assert row=={"status":"PASS","provider_constructed":False,"authorization_consumed":False}


def test_invalid_real_authorization_fails_before_provider(tmp_path):
    calls=[]
    class Args:
        held_out_manifest=ROOT/"configs/alfworld_held_out_freeze_v1.json"
        exposure_ledger=ROOT/"artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"
        manifest=tmp_path/"bad.json";authorization_record=tmp_path/"missing.json"
        manifest_sha256="0"*64;authorization_id="bad";cache_root=tmp_path
        count_tokens=staticmethod(lambda x:len(x))
    Args.manifest.write_text("{}")
    with pytest.raises(Exception):execute_authorized(Args,provider_factory=lambda m:calls.append(True))
    assert calls==[]
