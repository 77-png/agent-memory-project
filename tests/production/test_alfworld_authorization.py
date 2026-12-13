import concurrent.futures
import hashlib
import json
from pathlib import Path

import pytest

from m6_memory_runner.alfworld_authorization import (
    consume, generate_authorization, validate_authorization, validate_pre_authorization,
)
from m6_memory_runner.alfworld_production_runner import TaskAccessPolicy


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "configs/alfworld_paid_smoke_pre_authorization_v14.json"
HELD = ROOT / "configs/alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy(): return TaskAccessPolicy(HELD, LEDGER)


def source(tmp_path, name="source", mutate=None):
    data = json.loads(SOURCE.read_text())
    data["status"] = "READY_TO_REQUEST_AUTHORIZATION"
    data["result_directory"] = str(tmp_path / (name + "_result"))
    if mutate: mutate(data)
    path = tmp_path / (name + ".json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def grant(tmp_path, src, name="grant"):
    return generate_authorization(source_path=src, expected_source_sha256=digest(src), policy=policy(),
        manifest_path=tmp_path/(name+"_manifest.json"), record_path=tmp_path/(name+"_record.json"),
        diff_path=tmp_path/(name+"_diff.json"), authorized_at="TEST",
        authorization_source="TEST ONLY; no execution")


def test_generate_validate_and_single_consume(tmp_path):
    src = source(tmp_path)
    result = grant(tmp_path, src)
    manifest, record = validate_authorization(result["manifest"], result["record"],
        result["manifest_sha256"], result["authorization_id"], policy())
    assert manifest["authorization"]["single_use"] and record["scope"]["tasks"] == manifest["tasks"]
    marker = consume(result["record"], result["authorization_id"], result["manifest_sha256"])
    assert marker.exists()
    with pytest.raises(FileExistsError):
        consume(result["record"], result["authorization_id"], result["manifest_sha256"])


def test_tamper_scope_hash_and_output_conflict_fail_closed(tmp_path):
    for field, value in (("model_id", "other"), ("methods", ["No Memory"]),
                         ("seed", 1), ("thinking_mode", "enabled"),
                         ("automatic_retries", True)):
        src = source(tmp_path, field, lambda data, f=field, v=value: data.__setitem__(f, v))
        with pytest.raises(Exception): grant(tmp_path, src, field)
    src = source(tmp_path, "hash", lambda data: data["source_hashes"].__setitem__(
        "csem/strategy.py", "0"*64))
    with pytest.raises(Exception): grant(tmp_path, src, "hash")
    src = source(tmp_path, "occupied"); Path(json.loads(src.read_text())["result_directory"]).mkdir()
    with pytest.raises(Exception): grant(tmp_path, src, "occupied")


def test_atomic_concurrent_generation_has_one_winner(tmp_path):
    src = source(tmp_path, "race")
    def attempt(index):
        try: return grant(tmp_path, src, "g"+str(index))["authorization_id"]
        except Exception: return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    assert sum(item is not None for item in results) == 1


def test_pre_authorization_itself_never_authorizes(tmp_path):
    src = source(tmp_path)
    data = validate_pre_authorization(src, digest(src), policy())
    assert data["real_execution_authorized"] is False and data["authorization"] is None

