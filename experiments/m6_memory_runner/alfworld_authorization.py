"""Immutable, single-use authorization contract for ALFWorld paid smoke.

This module never authorizes by itself. Generation requires an explicit caller
statement and produces artifacts only; execution is a separate operation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import threading

from csem.schema import require
from .alfworld_production_runner import METHODS, TaskAccessPolicy, validate_plan_before_provider


ALLOWED_CHANGES = {"manifest_version", "status", "real_execution_authorized", "authorization"}
_LOCK = threading.Lock()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _exclusive(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        os.write(descriptor, payload); os.fsync(descriptor)
    finally:
        os.close(descriptor)


def validate_pre_authorization(path, expected_sha256, policy):
    require(sha256(path) == expected_sha256, "Pre-authorization SHA256 mismatch")
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    version = source.get("manifest_version")
    require(version in {"alfworld-paid-smoke-v2-preauthorization",
                                                "alfworld-paid-smoke-v3-preauthorization",
                                                "alfworld-paid-smoke-v4-preauthorization",
                                                "alfworld-paid-smoke-v5-preauthorization",
                                                "alfworld-paid-smoke-v6-preauthorization",
                                                "alfworld-paid-smoke-v8-preauthorization",
                                                "alfworld-paid-smoke-v9-preauthorization",
                                                "alfworld-paid-smoke-v11-preauthorization",
                                                "alfworld-paid-smoke-v13-preauthorization",
                                                "alfworld-paid-smoke-v14-preauthorization",
                                                "alfworld-positive-transfer-v1-preauthorization",
                                                "alfworld-positive-transfer-v2-preauthorization",
                                                "alfworld-positive-transfer-v3-preauthorization",
                                                "alfworld-positive-transfer-v4-preauthorization",
                                                "alfworld-positive-transfer-64call-stage-a-v1-preauthorization"},
            "Wrong ALFWorld pre-authorization version")
    require(source.get("status") == "READY_TO_REQUEST_AUTHORIZATION"
            and source.get("real_execution_authorized") is False
            and source.get("authorization") is None, "Manifest is not pre-authorized only")
    require(tuple(source.get("methods", ())) == METHODS and source.get("seed") == 0,
            "Method/seed contract drift")
    require(source.get("provider") == "DeepSeek Official API"
            and source.get("api_base_url") == "https://api.deepseek.com"
            and source.get("model_id") == "deepseek-flash"
            and source.get("model_version") == "DeepSeek-V4.1-Flash-1017",
            "Provider/model contract drift")
    require(source.get("python_executable") ==
            "/home/angel/miniconda3/envs/alfworld-env/bin/python",
            "Python runtime drift")
    require(source.get("thinking_mode") == "disabled"
            and source.get("tool_calling") == "disabled"
            and source.get("automatic_retries") is False, "Provider mode/retry drift")
    tasks = validate_plan_before_provider(source, policy)
    limits = source.get("limits") or {}
    if version in {"alfworld-positive-transfer-v1-preauthorization",
                   "alfworld-positive-transfer-v2-preauthorization",
                   "alfworld-positive-transfer-v3-preauthorization",
                   "alfworld-positive-transfer-v4-preauthorization",
                   "alfworld-positive-transfer-64call-stage-a-v1-preauthorization"}:
        require(len(tasks) == 6, "Positive transfer pilot must bind exactly six tasks")
        require(source.get("protocol") == "online_prequential_empty_memory_predict_update_evaluate"
                and source.get("memory_initialization") == "empty_per_method",
                "Positive transfer protocol drift")
        candidate = source.get("transfer_candidate_manifest") or {}
        candidate_path = Path(candidate.get("path", ""))
        require(candidate_path.is_file()
                and sha256(candidate_path) == candidate.get("sha256"),
                "Transfer candidate Manifest mismatch")
        provenance = source.get("design_input_provenance") or {}
        provenance_path = Path(provenance.get("path", ""))
        require(provenance_path.is_file()
                and sha256(provenance_path) == provenance.get("sha256"),
                "Transfer design input provenance mismatch")
        frozen_candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
        require(tuple(frozen_candidates.get("task_order", ())) ==
                tuple(task.task_id for task in tasks), "Transfer task order drift")
        if version == "alfworld-positive-transfer-64call-stage-a-v1-preauthorization":
            expected_calls = (64, 384, 768)
        else:
            expected_calls = (20, 120, 240)
        require(limits.get("max_steps") == expected_calls[0]
                and limits.get("max_output_tokens") == 512
                and limits.get("calls_per_task") == expected_calls[0]
                and limits.get("calls_per_method") == expected_calls[1]
                and limits.get("calls_experiment") == expected_calls[2],
                "Transfer call budget drift")
        require(limits.get("usd_per_task") == .05 and limits.get("usd_per_method") == .30
                and limits.get("usd_experiment") == .60, "Transfer USD budget drift")
    else:
        require(len(tasks) == 4, "Paid smoke must bind exactly four development tasks")
        require(limits.get("max_steps") == 20 and limits.get("max_output_tokens") == 512
                and limits.get("calls_per_task") == 20 and limits.get("calls_per_method") == 80
                and limits.get("calls_experiment") == 160, "Call budget drift")
        require(limits.get("usd_per_task") == .05 and limits.get("usd_per_method") == .20
                and limits.get("usd_experiment") == .40, "USD budget drift")
    require(source.get("memory_injection_tokens") == 4000,
            "Memory injection budget drift")
    require(not Path(source["result_directory"]).exists(), "Output directory already exists")
    return source


def _scope(source):
    keys = (
        "benchmark", "benchmark_version", "python_executable", "provider", "api_base_url",
        "model_id", "model_version", "thinking_mode", "tool_calling", "temperature",
        "prompt_sha256", "methods", "seed", "tasks", "limits", "memory_injection_tokens",
        "automatic_retries", "execution_order", "evaluation_order", "result_directory",
        "held_out_manifest_sha256", "exposure_ledger_sha256", "source_hashes")
    scope = {key: source[key] for key in keys}
    for key in ("protocol", "memory_initialization", "transfer_candidate_manifest",
                "design_input_provenance"):
        if key in source:
            scope[key] = source[key]
    return scope


def validate_generation_request(*, source_path, expected_source_sha256, policy,
                                manifest_path, record_path, diff_path):
    """Validate a proposed grant without creating an ID or writing artifacts.

    Both the dry-run CLI and the real generator use this exact contract.  This
    keeps preview mode side-effect free while preventing it from drifting from
    the generation path.
    """
    paths = tuple(Path(item) for item in (manifest_path, record_path, diff_path))
    require(len(set(map(str, paths))) == 3, "Authorization paths must be distinct")
    claim = Path(str(source_path) + ".authorization-generated.json")
    require(not claim.exists() and not any(path.exists() for path in paths),
            "Authorization already generated or output occupied")
    source = validate_pre_authorization(source_path, expected_source_sha256, policy)
    return source, paths, claim


def generate_authorization(*, source_path, expected_source_sha256, policy,
                           manifest_path, record_path, diff_path, authorized_at,
                           authorization_source, authorization_source_sha256=None):
    require(type(authorization_source) is str and bool(authorization_source.strip()),
            "Explicit user authorization source required")
    authorization_source_bytes = authorization_source.encode("utf-8")
    computed_source_sha256 = hashlib.sha256(authorization_source_bytes).hexdigest()
    if authorization_source_sha256 is not None:
        require(authorization_source_sha256 == computed_source_sha256,
                "Authorization source UTF-8 SHA256 mismatch")
    with _LOCK:
        source, paths, claim = validate_generation_request(
            source_path=source_path, expected_source_sha256=expected_source_sha256,
            policy=policy, manifest_path=manifest_path, record_path=record_path,
            diff_path=diff_path)
        authorization_id = "alfworld-smoke-" + secrets.token_hex(16)
        _exclusive(claim, _bytes({"state": "GENERATION_CLAIMED",
                                  "authorization_id": authorization_id,
                                  "source_manifest_sha256": expected_source_sha256}))
        created = []
        try:
            authorized = json.loads(json.dumps(source))
            authorized_version = source["manifest_version"].replace(
                "-preauthorization", "-authorized")
            authorized.update({"manifest_version": authorized_version,
                               "status": "AUTHORIZATION_GENERATED",
                               "real_execution_authorized": True,
                               "authorization": {"authorization_id": authorization_id,
                                  "record_path": str(paths[1]), "authorized_at": authorized_at,
                                  "source_manifest_path": str(source_path),
                                  "source_manifest_sha256": expected_source_sha256,
                                  "single_use": True}})
            changed = sorted(key for key in set(source) | set(authorized)
                             if source.get(key) != authorized.get(key))
            require(set(changed) == ALLOWED_CHANGES, "Unauthorized manifest field change")
            manifest_bytes = _bytes(authorized)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            record = {"authorization_id": authorization_id, "state": "AUTHORIZATION_GENERATED",
                      "authorized_at": authorized_at, "authorization_source": authorization_source,
                      "authorization_source_sha256": computed_source_sha256,
                      "authorization_source_utf8_bytes": len(authorization_source_bytes),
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
            # The first exclusive claim remains the immutable single-grant marker.
            return {"authorization_id": authorization_id, "manifest_sha256": manifest_sha,
                    "manifest": str(paths[0]), "record": str(paths[1]), "diff": str(paths[2])}
        except Exception:
            for path in reversed(created):
                try: path.unlink()
                except FileNotFoundError: pass
            try: claim.unlink()
            except FileNotFoundError: pass
            raise


def validate_authorization(manifest_path, record_path, manifest_sha256,
                           authorization_id, policy):
    require(sha256(manifest_path) == manifest_sha256, "Authorized Manifest hash mismatch")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    require(manifest.get("real_execution_authorized") is True
            and manifest.get("authorization", {}).get("authorization_id") == authorization_id,
            "Manifest authorization mismatch")
    require(record.get("authorization_id") == authorization_id
            and record.get("authorized_manifest_sha256") == manifest_sha256,
            "Authorization record mismatch")
    require(record.get("scope") == _scope(manifest), "Authorization scope mismatch")
    require(not Path(manifest["result_directory"]).exists(), "Output directory conflict")
    # Revalidate hashes, tasks, budget and deny-list before consumption/provider.
    source_path = manifest["authorization"]["source_manifest_path"]
    validate_pre_authorization(source_path,
        manifest["authorization"]["source_manifest_sha256"], policy)
    return manifest, record


def consume(record_path, authorization_id, manifest_sha256):
    marker = Path(str(record_path) + ".consumed.json")
    _exclusive(marker, _bytes({"authorization_id": authorization_id,
        "manifest_sha256": manifest_sha256, "state": "CONSUMED_FOR_SINGLE_ATTEMPT"}))
    return marker

