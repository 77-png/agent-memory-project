"""Immutable one-time authorization for the ALFWorld Compatibility-Gate ablation."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import secrets
import threading

from csem.schema import require
from .alfworld_authorization import ALLOWED_CHANGES, _bytes, _exclusive, _scope, sha256
from .alfworld_gate_ablation_runner import (
    GATE_ABLATION_METHODS, validate_gate_ablation_plan_before_provider,
)


VERSION = "alfworld-csem-gate-ablation-v2-preauthorization"
_LOCK = threading.Lock()


def _ablation_scope(source):
    scope = _scope(source)
    for key in ("main_candidate_manifest", "sampling_audit", "protocol",
                "memory_initialization", "ablation_definition"):
        scope[key] = source[key]
    return scope


def validate_pre_authorization(path, expected_sha256, policy):
    require(sha256(path) == expected_sha256, "Gate ablation Manifest SHA256 mismatch")
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    require(source.get("manifest_version") == VERSION
            and source.get("status") == "READY_TO_REQUEST_AUTHORIZATION"
            and source.get("real_execution_authorized") is False
            and source.get("authorization") is None,
            "Gate ablation Manifest is not authorization-ready only")
    require(tuple(source.get("methods", ())) == GATE_ABLATION_METHODS,
            "Gate ablation methods changed")
    require(source.get("provider") == "DeepSeek Official API"
            and source.get("model_id") == "deepseek-flash"
            and source.get("thinking_mode") == "disabled"
            and source.get("tool_calling") == "disabled"
            and source.get("automatic_retries") is False,
            "Gate ablation Provider contract drift")
    tasks = validate_gate_ablation_plan_before_provider(source, policy)
    require(len(tasks) == 30 and not Path(source["result_directory"]).exists(),
            "Gate ablation output/task contract invalid")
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
    raw = authorization_source.encode("utf-8"); raw_sha = hashlib.sha256(raw).hexdigest()
    require(bool(authorization_source.strip()), "Explicit authorization required")
    if authorization_source_sha256 is not None:
        require(raw_sha == authorization_source_sha256, "Authorization UTF-8 SHA256 mismatch")
    with _LOCK:
        source, paths, claim = validate_generation_request(
            source_path=source_path, expected_source_sha256=expected_source_sha256,
            policy=policy, manifest_path=manifest_path, record_path=record_path,
            diff_path=diff_path)
        auth_id = "alfworld-gate-ablation-" + secrets.token_hex(16)
        _exclusive(claim, _bytes({"state": "GENERATION_CLAIMED", "authorization_id": auth_id,
                                  "source_manifest_sha256": expected_source_sha256}))
        created = []
        try:
            authorized = json.loads(json.dumps(source))
            authorized.update({"manifest_version": VERSION.replace("-preauthorization", "-authorized"),
                "status": "AUTHORIZATION_GENERATED", "real_execution_authorized": True,
                "authorization": {"authorization_id": auth_id, "record_path": str(paths[1]),
                    "authorized_at": authorized_at, "source_manifest_path": str(source_path),
                    "source_manifest_sha256": expected_source_sha256, "single_use": True}})
            changed = sorted(k for k in set(source) | set(authorized)
                             if source.get(k) != authorized.get(k))
            require(set(changed) == ALLOWED_CHANGES, "Unauthorized Manifest field change")
            manifest_bytes = _bytes(authorized); manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            record = {"authorization_id": auth_id, "state": "AUTHORIZATION_GENERATED",
                "authorized_at": authorized_at, "authorization_source": authorization_source,
                "authorization_source_sha256": raw_sha, "authorization_source_utf8_bytes": len(raw),
                "source_manifest_path": str(source_path), "source_manifest_sha256": expected_source_sha256,
                "authorized_manifest_path": str(paths[0]), "authorized_manifest_sha256": manifest_sha,
                "single_use": True, "paid_execution": True, "scope": _ablation_scope(source)}
            diff = {"authorization_id": auth_id, "source_manifest_sha256": expected_source_sha256,
                    "authorized_manifest_sha256": manifest_sha, "changed_top_level_fields": changed}
            for path, payload in ((paths[0], manifest_bytes), (paths[1], _bytes(record)),
                                  (paths[2], _bytes(diff))):
                _exclusive(path, payload); created.append(path)
            return {"authorization_id": auth_id, "manifest_sha256": manifest_sha,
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
            "Gate ablation authorization mismatch")
    require(record.get("scope") == _ablation_scope(manifest), "Gate ablation authorization scope mismatch")
    validate_pre_authorization(manifest["authorization"]["source_manifest_path"],
        manifest["authorization"]["source_manifest_sha256"], policy)
    return manifest, record
