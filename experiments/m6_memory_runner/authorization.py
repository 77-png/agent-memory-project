"""One-shot binding of an explicit user authorization to one frozen manifest."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

from csem.schema import require


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_authorization(manifest_path, manifest, record_path, authorization_id,
                           expected_manifest_sha256, appworld_root, output):
    manifest_path, record_path = Path(manifest_path), Path(record_path)
    root, output = Path(appworld_root), Path(output)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    actual_manifest_sha256 = sha256(manifest_path)
    require(actual_manifest_sha256 == expected_manifest_sha256,
            "Manifest SHA256 does not match CLI authorization binding")
    require(record.get("authorization_id") == authorization_id,
            "Authorization ID does not match record")
    require(record.get("authorized_manifest_sha256") == actual_manifest_sha256,
            "Authorization record is bound to another manifest")
    require(record.get("authorized_manifest_path") == str(manifest_path),
            "Authorization record manifest path mismatch")
    authorization = manifest.get("authorization", {})
    require(record.get("source_manifest_sha256") == authorization.get("source_manifest_sha256"),
            "Authorization source manifest mismatch")
    require(manifest.get("real_execution_authorized") is True,
            "Manifest does not authorize real execution")
    require(authorization.get("authorization_id") == authorization_id,
            "Manifest authorization reference mismatch")
    require(authorization.get("record_path") == str(record_path),
            "Manifest authorization record path mismatch")
    require(record.get("single_use") is True and record.get("paid_execution") is True,
            "Authorization is not a one-shot paid-execution record")
    scope = record.get("scope") or {}
    require(scope.get("provider") == "DeepSeek Official API"
            and scope.get("model_id") == manifest["model_id"], "Provider/model scope mismatch")
    if "ReasoningBank-Adapted" in manifest["methods"]:
        require(scope.get("embedding_provider") == manifest["reasoningbank"]["embedding_provider"]
                and scope.get("embedding_model") == manifest["reasoningbank"]["embedding_model"],
                "Embedding Provider/model scope mismatch")
    require(scope.get("task_ids") == manifest["task_ids"]
            and scope.get("methods") == manifest["methods"], "Task/method scope mismatch")
    require(scope.get("max_task_executions") == len(manifest["task_ids"])*len(manifest["methods"]),
            "Execution count scope mismatch")
    mapping = manifest.get("runtime_call_budget_mapping") or {}
    require(scope.get("execution_calls_per_task") == mapping.get("execution_calls_per_task")
            and scope.get("memory_calls_per_task") == mapping.get("memory_calls_per_task")
            and scope.get("task_model_calls") == mapping.get("task_model_calls")
            and scope.get("method_model_calls") == mapping.get("method_model_calls_for_two_tasks"),
            "Runtime call-limit scope mismatch")
    require(scope.get("per_task_usd") == manifest["per_task_usd"]
            and scope.get("per_method_usd") == manifest["per_method_usd"]
            and scope.get("experiment_total_usd") == manifest["experiment_total_usd"],
            "Budget scope mismatch")
    require(scope.get("output") == str(output), "Authorized output path mismatch")
    require(not output.exists(), "Authorized output already exists; no overwrite/retry")
    local_external = {
        "v11_agent.py": root / "experiments/memory_benchmark_v11/agent.py",
        "v11_runner.py": root / "experiments/memory_benchmark_v11/runner.py",
        "v11_learning.py": root / "experiments/memory_benchmark_v11/learning.py",
        "base_provider_llm.py": root / "experiments/memory_benchmark/llm.py",
        "v11_metering.py": root / "experiments/memory_benchmark_v11/metering.py",
    }
    for name, expected in manifest["source_hashes"].items():
        path = local_external.get(name, Path(name))
        require(sha256(path) == expected, "Source hash mismatch: " + name)
    for task_id, expected in manifest["task_spec_hashes"].items():
        require(sha256(root / "data/tasks" / task_id / "specs.json") == expected,
                "Task spec hash mismatch: " + task_id)
    frozen=manifest.get("pilot_config") or manifest.get("smoke_config")
    require(sha256(frozen["path"])==frozen["sha256"], "Frozen experiment config hash mismatch")
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    require(revision == manifest["source_revision"], "AppWorld revision mismatch")
    return record


def consume_authorization(record_path, authorization_id, manifest_sha256):
    """Atomically consume the grant before any provider/world initialization."""
    record_path = Path(record_path)
    marker = record_path.with_suffix(record_path.suffix + ".consumed.json")
    payload = json.dumps({
        "authorization_id": authorization_id,
        "manifest_sha256": manifest_sha256,
        "status": "CONSUMED_FOR_SINGLE_ATTEMPT"
    }, sort_keys=True, indent=2) + "\n"
    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return marker


def validate_credential_environment(manifest):
    """Check presence and endpoint binding without reading or logging the secret."""
    require(bool(os.environ.get("DEEPSEEK_API_KEY")), "DEEPSEEK_API_KEY is missing")
    configured_base = os.environ.get("DEEPSEEK_BASE_URL", manifest["api_base_url"])
    require(configured_base.rstrip("/") == manifest["api_base_url"].rstrip("/"),
            "DEEPSEEK_BASE_URL differs from frozen manifest")
    if ("ReasoningBank-Adapted" in manifest.get("methods",[]) and
        manifest["reasoningbank"]["embedding_provider"] == "Gemini Developer API"):
        require(bool(os.environ.get("GEMINI_API_KEY")),"GEMINI_API_KEY is missing")
    return True
