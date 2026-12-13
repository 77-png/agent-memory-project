"""Immutable authorization artifacts for the M6 CSEM parser-pair experiment."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import uuid

from csem.schema import require
from .parser_pair import PAIR_METHODS, sha256


ALLOWED_MANIFEST_CHANGES = {
    "manifest_version", "status", "real_execution_authorized", "authorization"
}
_GENERATION_LOCK = threading.Lock()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _exclusive_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)


def _scope(source):
    fixture = source["controlled_t1_fixture"]
    arms = source["parser_arms"]
    return {
        "benchmark": source["benchmark"],
        "provider": source["provider"],
        "model_id": source["model_id"],
        "python_executable": source["python_executable"],
        "task_ids": source["task_ids"],
        "seeds": source["seeds"],
        "methods": source["methods"],
        "parser_arms": arms,
        "controlled_t1_fixture": fixture,
        "max_task_executions": len(source["methods"]) * len(source["task_ids"]),
        "actor_calls_per_arm": source["generator_max_calls"],
        "actor_call_cap": source["experiment_actor_call_cap"],
        "memory_calls_per_task": source["memory_operation_max_calls"],
        "aggregate_calls_per_task": source["aggregate_calls_per_task"],
        "per_task_usd": source["per_task_usd"],
        "per_method_usd": source["per_method_usd"],
        "experiment_total_usd": source["experiment_total_usd"],
        "automatic_retry": source["automatic_retry"],
        "output": source["result_directory"],
        "excluded": ["No Memory", "additional tasks", "automatic retries", "other benchmarks"],
    }


def validate_pre_authorization_contract(source_path, expected_source_sha256):
    """Validate immutable protocol fields after validate_pair_manifest checked all files."""
    source_path = Path(source_path)
    require(sha256(source_path) == expected_source_sha256, "Pre-authorization SHA256 mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    require(source.get("status") in {"READY_TO_REQUEST_AUTHORIZATION", "READY_TO_REQUEST_REAUTHORIZATION"},
            "Source is not ready")
    require(source.get("real_execution_authorized") is False, "Source is already authorized")
    require(source.get("authorization") is None, "Source authorization field is not empty")
    require(tuple(source.get("methods", ())) == PAIR_METHODS, "Parser-pair methods changed")
    require(source.get("task_ids") == ["aa8502b_2"] and source.get("seeds") == [0],
            "Task or seed changed")
    require(source.get("provider") == "DeepSeek Official API; OpenAI-compatible Chat Completions"
            and source.get("model_id") == "deepseek-flash", "Provider or model changed")
    require(source.get("generator_max_calls") == 24
            and source.get("experiment_actor_call_cap") == 48, "Actor budget changed")
    require(source.get("per_task_usd") == .03 and source.get("per_method_usd") == .03
            and source.get("experiment_total_usd") == .06, "USD budget changed")
    require(source.get("automatic_retry") is False, "Automatic retry must remain disabled")
    return source


def generate_parser_pair_authorization(*, source_path, expected_source_sha256,
        manifest_path, record_path, diff_path, authorized_at, authorization_source,
        repo_root, appworld_root):
    """Create one immutable credential set. The ID is always generated internally.

    Source and bound file hashes are checked against the actual repository and AppWorld
    task here, immediately before exclusive creation.
    """
    require(isinstance(authorization_source, str) and authorization_source.strip(),
            "Explicit authorization source is required")
    paths = tuple(map(Path, (manifest_path, record_path, diff_path)))
    require(len(set(map(str, paths))) == 3, "Authorization output paths must be distinct")
    with _GENERATION_LOCK:
        require(not any(path.exists() for path in paths), "Authorization output already exists")
        from .parser_pair import validate_pair_manifest
        validate_pair_manifest(source_path, repo_root=repo_root, appworld_root=appworld_root)
        source = validate_pre_authorization_contract(source_path, expected_source_sha256)
        authorization_id = "m6-parser-pair-" + uuid.uuid4().hex
        authorized = json.loads(json.dumps(source))
        authorized["manifest_version"] = "m6-csem-parser-pair-v3-authorized"
        authorized["status"] = "AUTHORIZATION_GENERATED"
        authorized["real_execution_authorized"] = True
        authorized["authorization"] = {
            "authorization_id": authorization_id,
            "record_path": str(Path(record_path)),
            "authorized_at": authorized_at,
            "source_manifest_path": str(Path(source_path)),
            "source_manifest_sha256": expected_source_sha256,
            "single_use": True,
        }
        changed = sorted(k for k in set(source) | set(authorized)
                         if canonical(source.get(k)) != canonical(authorized.get(k)))
        require(set(changed) == ALLOWED_MANIFEST_CHANGES, "Unauthorized manifest field diff")
        manifest_bytes = _bytes(authorized)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        record = {
            "authorization_id": authorization_id,
            "state": "AUTHORIZATION_GENERATED",
            "source_type": "explicit_user_message_in_current_MSBD6910_M6_thread",
            "source_statement": authorization_source.strip(),
            "authorized_at": authorized_at,
            "source_manifest_path": str(Path(source_path)),
            "source_manifest_sha256": expected_source_sha256,
            "authorized_manifest_path": str(Path(manifest_path)),
            "authorized_manifest_sha256": manifest_sha,
            "single_use": True,
            "paid_execution": True,
            "scope": _scope(source),
        }
        diff = {
            "source_manifest_path": str(Path(source_path)),
            "source_manifest_sha256": expected_source_sha256,
            "authorized_manifest_path": str(Path(manifest_path)),
            "authorized_manifest_sha256": manifest_sha,
            "authorization_id": authorization_id,
            "changed_top_level_fields": changed,
            "unchanged_protocol_fields": sorted(set(source) - set(changed)),
        }
        created = []
        try:
            for path, payload in ((paths[0], manifest_bytes), (paths[1], _bytes(record)),
                                  (paths[2], _bytes(diff))):
                _exclusive_write(path, payload); created.append(path)
        except Exception:
            for path in reversed(created):
                try: path.unlink()
                except FileNotFoundError: pass
            raise
        return {"manifest": str(paths[0]), "sha256": manifest_sha,
                "authorization_id": authorization_id, "record": str(paths[1]),
                "diff": str(paths[2]), "state": "AUTHORIZATION_GENERATED"}

