"""Single-use authorization binding for ALFWorld Basic Strategy Stage B."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import secrets
import threading

from csem.schema import require
from .alfworld_authorization import ALLOWED_CHANGES, _bytes, _exclusive, _scope, consume, sha256
from .alfworld_basic_strategy_runner import BASIC_METHODS, validate_basic_plan_before_provider


VERSION = "alfworld-basic-strategy-64call-stage-b-v1-preauthorization"
_LOCK = threading.Lock()


def validate_pre_authorization(path, expected_sha256, policy):
    require(sha256(path) == expected_sha256, "Pre-authorization SHA256 mismatch")
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    require(source.get("manifest_version") == VERSION, "Wrong Stage B version")
    require(source.get("status") == "READY_TO_REQUEST_AUTHORIZATION"
            and source.get("real_execution_authorized") is False
            and source.get("authorization") is None, "Manifest is not pre-authorized only")
    require(tuple(source.get("methods", ())) == BASIC_METHODS and source.get("seed") == 0,
            "Stage B method/seed drift")
    require(source.get("provider") == "DeepSeek Official API"
            and source.get("model_id") == "deepseek-flash"
            and source.get("thinking_mode") == "disabled"
            and source.get("tool_calling") == "disabled"
            and source.get("automatic_retries") is False, "Stage B Provider drift")
    tasks = validate_basic_plan_before_provider(source, policy)
    require(len(tasks) == 6 and source.get("memory_initialization") == "empty_per_method",
            "Stage B task/memory contract drift")
    require(not Path(source["result_directory"]).exists(), "Output directory already exists")
    return source


def validate_generation_request(*, source_path, expected_source_sha256, policy,
                                manifest_path, record_path, diff_path):
    paths = tuple(Path(item) for item in (manifest_path, record_path, diff_path))
    require(len(set(map(str, paths))) == 3, "Authorization paths must be distinct")
    claim = Path(str(source_path) + ".authorization-generated.json")
    require(not claim.exists() and not any(path.exists() for path in paths),
            "Authorization already generated or output occupied")
    return validate_pre_authorization(source_path, expected_source_sha256, policy), paths, claim


def generate_authorization(*, source_path, expected_source_sha256, policy,
                           manifest_path, record_path, diff_path, authorized_at,
                           authorization_source, authorization_source_sha256=None):
    raw = authorization_source.encode("utf-8")
    raw_sha = hashlib.sha256(raw).hexdigest()
    require(bool(authorization_source.strip()), "Explicit authorization required")
    if authorization_source_sha256 is not None:
        require(raw_sha == authorization_source_sha256, "Authorization UTF-8 SHA256 mismatch")
    with _LOCK:
        source, paths, claim = validate_generation_request(
            source_path=source_path, expected_source_sha256=expected_source_sha256,
            policy=policy, manifest_path=manifest_path, record_path=record_path, diff_path=diff_path)
        authorization_id = "alfworld-basic-stage-b-" + secrets.token_hex(16)
        _exclusive(claim, _bytes({"state": "GENERATION_CLAIMED", "authorization_id": authorization_id,
                                  "source_manifest_sha256": expected_source_sha256}))
        created = []
        try:
            authorized = json.loads(json.dumps(source))
            authorized.update({"manifest_version": VERSION.replace("-preauthorization", "-authorized"),
                               "status": "AUTHORIZATION_GENERATED",
                               "real_execution_authorized": True,
                               "authorization": {"authorization_id": authorization_id,
                                  "record_path": str(paths[1]), "authorized_at": authorized_at,
                                  "source_manifest_path": str(source_path),
                                  "source_manifest_sha256": expected_source_sha256,
                                  "single_use": True}})
            changed = sorted(k for k in set(source) | set(authorized)
                             if source.get(k) != authorized.get(k))
            require(set(changed) == ALLOWED_CHANGES, "Unauthorized manifest field change")
            manifest_bytes = _bytes(authorized)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            record = {"authorization_id": authorization_id, "state": "AUTHORIZATION_GENERATED",
                      "authorized_at": authorized_at, "authorization_source": authorization_source,
                      "authorization_source_sha256": raw_sha,
                      "authorization_source_utf8_bytes": len(raw),
                      "source_manifest_path": str(source_path),
                      "source_manifest_sha256": expected_source_sha256,
                      "authorized_manifest_path": str(paths[0]),
                      "authorized_manifest_sha256": manifest_sha,
                      "single_use": True, "paid_execution": True, "scope": _scope(source)}
            diff = {"authorization_id": authorization_id,
                    "source_manifest_sha256": expected_source_sha256,
                    "authorized_manifest_sha256": manifest_sha,
                    "changed_top_level_fields": changed}
            for path, payload in ((paths[0], manifest_bytes), (paths[1], _bytes(record)),
                                  (paths[2], _bytes(diff))):
                _exclusive(path, payload); created.append(path)
            return {"authorization_id": authorization_id, "manifest_sha256": manifest_sha,
                    "manifest": str(paths[0]), "record": str(paths[1]), "diff": str(paths[2])}
        except Exception:
            for path in reversed(created):
                try: path.unlink()
                except FileNotFoundError: pass
            try: claim.unlink()
            except FileNotFoundError: pass
            raise


def validate_authorization(manifest_path, record_path, manifest_sha256, authorization_id, policy):
    require(sha256(manifest_path) == manifest_sha256, "Authorized Manifest hash mismatch")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    require(manifest.get("authorization", {}).get("authorization_id") == authorization_id
            and record.get("authorization_id") == authorization_id
            and record.get("authorized_manifest_sha256") == manifest_sha256,
            "Stage B authorization mismatch")
    require(record.get("scope") == _scope(manifest), "Stage B authorization scope mismatch")
    validate_pre_authorization(manifest["authorization"]["source_manifest_path"],
        manifest["authorization"]["source_manifest_sha256"], policy)
    return manifest, record
