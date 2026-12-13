"""Single-use authorization bound only to the M6 engineering expansion."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import threading

from csem.schema import require
from .authorization import validate_authorization
from .engineering_expansion import PROTOCOL_ID, TASK_IDS, sha256, validate_expansion_manifest
from .runtime_config import BASELINE_METHODS


ALLOWED_MANIFEST_CHANGES = {"manifest_version", "status", "real_execution_authorized", "authorization"}
_LOCK = threading.Lock()


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _exclusive_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)


def _claim_path(source_path):
    source_path = Path(source_path)
    return source_path.with_name(source_path.name + ".authorization-generated.json")


def _scope(source):
    mapping = source["runtime_call_budget_mapping"]
    return {
        "benchmark": source["benchmark"], "protocol_id": source["protocol_id"],
        "provider": source["provider"], "model_id": source["model_id"],
        "python_executable": source["python_executable"], "task_ids": source["task_ids"],
        "task_streams": source["task_streams"], "seeds": source["seeds"],
        "methods": source["methods"], "max_task_executions": source["task_execution_cap"],
        "execution_calls_per_task": mapping["execution_calls_per_task"],
        "memory_calls_per_task": mapping["memory_calls_per_task"],
        "task_model_calls": mapping["task_model_calls"],
        "method_model_calls": mapping["method_model_calls_for_two_tasks"],
        "experiment_actor_call_cap": source["experiment_actor_call_cap"],
        "experiment_aggregate_call_cap": source["experiment_aggregate_call_cap"],
        "per_task_usd": source["per_task_usd"], "per_method_usd": source["per_method_usd"],
        "experiment_total_usd": source["experiment_total_usd"],
        "memory_injection_tokens": source["memory_injection_tokens"],
        "automatic_retry": source["automatic_retry"],
        "evaluation_protocol": source["evaluation_protocol"],
        "initial_memory_policy": source["initial_memory_policy"],
        "official_scoring_isolation": source["official_scoring_isolation"],
        "snapshot_policy": source["snapshot_policy"], "source_hashes": source["source_hashes"],
        "task_spec_hashes": source["task_spec_hashes"], "frozen_config": source["pilot_config"],
        "frozen_config_sha256": source["pilot_config"]["sha256"],
        "output": source["result_directory"],
        "excluded": ["automatic retries", "additional tasks", "additional seeds",
                     "additional methods", "other benchmarks", "ablations"],
    }


def validate_pre_authorization_contract(source_path, expected_sha256):
    source_path = Path(source_path)
    require(sha256(source_path) == expected_sha256, "Expansion pre-authorization SHA256 mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    require(source.get("manifest_version") == "m6-engineering-expansion-v2-preauthorization",
            "Wrong expansion source manifest")
    require(source.get("status") == "READY_TO_REQUEST_AUTHORIZATION"
            and source.get("real_execution_authorized") is False
            and source.get("authorization") is None, "Expansion source is not ready")
    require(source.get("protocol_id") == PROTOCOL_ID
            and tuple(source.get("methods", ())) == BASELINE_METHODS
            and tuple(source.get("task_ids", ())) == TASK_IDS
            and source.get("seeds") == [0], "Expansion scope drift")
    require(source.get("task_execution_cap") == 60
            and source.get("experiment_actor_call_cap") == 1440
            and source.get("experiment_aggregate_call_cap") == 1680, "Expansion execution cap drift")
    require(source.get("per_task_usd") == .03 and source.get("per_method_usd") == .60
            and source.get("experiment_total_usd") == 1.80, "Expansion cost cap drift")
    require(source.get("automatic_retry") is False, "Expansion retry drift")
    return source


def generate_engineering_expansion_authorization(*, source_path, expected_source_sha256,
        manifest_path, record_path, diff_path, authorized_at, authorization_source,
        repo_root, appworld_root):
    require(type(authorization_source) is str and authorization_source.strip(),
            "Explicit authorization source is required")
    source_path = Path(source_path)
    paths = tuple(map(Path, (manifest_path, record_path, diff_path)))
    claim = _claim_path(source_path)
    with _LOCK:
        require(not claim.exists(), "Expansion contract already generated a grant")
        require(len(set(map(str, paths))) == 3 and not any(p.exists() for p in paths),
                "Expansion authorization output conflict")
        source = validate_expansion_manifest(source_path, repo_root=repo_root, appworld_root=appworld_root)
        source = validate_pre_authorization_contract(source_path, expected_source_sha256)
        authorization_id = "m6-engineering-expansion-" + secrets.token_hex(16)
        _exclusive_write(claim, _bytes({"state": "GENERATION_CLAIMED", "authorization_id": authorization_id,
                                        "source_manifest_sha256": expected_source_sha256}))
        created = []
        try:
            authorized = json.loads(json.dumps(source))
            authorized.update({"manifest_version": "m6-engineering-expansion-v2-authorized",
                               "status": "AUTHORIZATION_GENERATED", "real_execution_authorized": True,
                               "authorization": {"authorization_id": authorization_id,
                                 "record_path": str(paths[1]), "authorized_at": authorized_at,
                                 "source_manifest_path": str(source_path),
                                 "source_manifest_sha256": expected_source_sha256, "single_use": True}})
            changed = sorted(k for k in set(source) | set(authorized)
                             if _canonical(source.get(k)) != _canonical(authorized.get(k)))
            require(set(changed) == ALLOWED_MANIFEST_CHANGES, "Unauthorized expansion manifest diff")
            manifest_bytes = _bytes(authorized)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            record = {"authorization_id": authorization_id, "state": "AUTHORIZATION_GENERATED",
              "source_type": "explicit_user_message_in_current_MSBD6910_M6_thread",
              "source_statement": authorization_source.strip(), "authorized_at": authorized_at,
              "source_manifest_path": str(source_path), "source_manifest_sha256": expected_source_sha256,
              "authorized_manifest_path": str(paths[0]), "authorized_manifest_sha256": manifest_sha,
              "single_use": True, "paid_execution": True, "scope": _scope(source)}
            diff = {"source_manifest_path": str(source_path), "source_manifest_sha256": expected_source_sha256,
                    "authorized_manifest_path": str(paths[0]), "authorized_manifest_sha256": manifest_sha,
                    "authorization_id": authorization_id, "changed_top_level_fields": changed}
            for path, payload in ((paths[0], manifest_bytes), (paths[1], _bytes(record)), (paths[2], _bytes(diff))):
                _exclusive_write(path, payload)
                created.append(path)
            tmp = claim.with_suffix(claim.suffix + ".tmp")
            _exclusive_write(tmp, _bytes({"state": "AUTHORIZATION_GENERATED", "authorization_id": authorization_id,
               "source_manifest_sha256": expected_source_sha256, "authorized_manifest_sha256": manifest_sha,
               "authorized_manifest_path": str(paths[0]), "record_path": str(paths[1])}))
            os.replace(tmp, claim)
            return {"manifest": str(paths[0]), "sha256": manifest_sha,
                    "authorization_id": authorization_id, "record": str(paths[1]),
                    "diff": str(paths[2]), "state": "AUTHORIZATION_GENERATED"}
        except Exception:
            for path in reversed(created):
                try: path.unlink()
                except FileNotFoundError: pass
            try: claim.unlink()
            except FileNotFoundError: pass
            raise


def validate_engineering_expansion_authorization(manifest_path, manifest, record_path,
        authorization_id, manifest_sha256, appworld_root, output):
    record = validate_authorization(manifest_path, manifest, record_path, authorization_id,
                                    manifest_sha256, appworld_root, output)
    scope = record.get("scope") or {}
    require(scope.get("protocol_id") == PROTOCOL_ID and scope.get("task_streams") == manifest["task_streams"],
            "Expansion authorization stream mismatch")
    require(scope.get("experiment_actor_call_cap") == 1440
            and scope.get("experiment_aggregate_call_cap") == 1680,
            "Expansion authorization global cap mismatch")
    return record
