import json
from pathlib import Path

import pytest

from m6_memory_runner.alfworld_zero_provider_lifecycle import run_zero_provider_lifecycle


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures/alfworld_state_lifecycle_v1/development_cases.json"
MANIFEST = ROOT / "configs/alfworld_held_out_freeze_v1.json"


def test_clean_cool_heat_full_zero_provider_lifecycle():
    result = run_zero_provider_lifecycle(FIXTURE, MANIFEST)
    assert result["status"] == "PASS"
    assert result["provider_calls"] == result["evaluator_calls"] == result["agent_runs"] == 0
    assert result["held_out_tasks_used"] == 0
    assert {row["case"] for row in result["cases"]} == {"clean", "cool", "heat"}
    for row in result["cases"]:
        assert row["formation"]["added"] == 1
        assert row["compatible"]["accepted"] == 1
        assert row["conflict"]["accepted"] == 0
        assert row["evidence_unknown"]["accepted"] == 0
        assert row["snapshot"]["rollback_preserved"]
        assert row["snapshot"]["restore_matches"]
        assert row["common_task_result"]["official_success"] is None


def test_held_out_identity_in_fixture_fails_closed(tmp_path):
    fixture = json.loads(FIXTURE.read_text())
    manifest = json.loads(MANIFEST.read_text())
    fixture["cases"][0]["historical_task_id"] = manifest["task_order"][0]
    path = tmp_path / "bad_fixture.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")
    with pytest.raises(Exception, match="Held-out task used"):
        run_zero_provider_lifecycle(path, MANIFEST)


def test_manifest_hash_tamper_fails_closed(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    manifest["task_count"] = 99
    path = tmp_path / "tampered_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(Exception, match="manifest hash mismatch"):
        run_zero_provider_lifecycle(FIXTURE, path)

