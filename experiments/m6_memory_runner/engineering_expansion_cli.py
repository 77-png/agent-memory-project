"""Dedicated fail-closed CLI for the M6 60-run engineering expansion."""
import argparse
import json
from pathlib import Path
import sys

from .factories import assert_bundle, bind_production_factories
from .production_glue import audit_frozen_v11


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("static", "config", "world", "mock", "real"), required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--appworld-root", type=Path, required=True)
    p.add_argument("--authorization-id")
    p.add_argument("--authorization-record", type=Path)
    p.add_argument("--manifest-sha256")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    from .engineering_expansion import (validate_expansion_manifest, expansion_mock_preflight,
                                         run_authorized_engineering_expansion)
    repo_root = Path(__file__).resolve().parents[2]
    real = a.mode == "real"
    manifest = validate_expansion_manifest(a.manifest, repo_root=repo_root,
        appworld_root=a.appworld_root, output=a.output if real else None, real=real)
    if sys.executable != manifest["python_executable"]:
        raise SystemExit(f'RUNTIME PYTHON MISMATCH: expected {manifest["python_executable"]}; got {sys.executable}')
    audit = audit_frozen_v11(a.appworld_root)
    if audit.prompt_sha256 != manifest["base_prompt_sha256"]:
        raise SystemExit("EXPANSION EXECUTION BLOCKED: prompt hash mismatch")
    from .runtime_config import validate_all_runtime_configs
    configs = validate_all_runtime_configs(manifest, a.appworld_root)
    if a.mode == "static":
        print(json.dumps({"status": "ENGINEERING_EXPANSION_STATIC_READY", "methods": manifest["methods"],
                          "task_ids": manifest["task_ids"], "paid_calls": 0,
                          "provider_initialized": False}))
        return
    if a.mode == "config":
        print(json.dumps({"status": "ENGINEERING_EXPANSION_CONFIG_READY", "methods": {m: {
            "execution_calls": c.execution_calls, "memory_calls": c.memory_calls,
            "task_model_calls": c.task_model_calls, "max_model_calls": c.max_model_calls,
            "per_task_usd": c.per_task_usd, "overall_usd": c.overall_usd} for m, c in configs.items()},
            "paid_calls": 0, "provider_initialized": False}))
        return
    bundle = bind_production_factories(a.appworld_root, manifest); assert_bundle(bundle)
    if a.mode == "world":
        from .world_preflight import preflight_world_initialization
        print(json.dumps(preflight_world_initialization(manifest, bundle, a.appworld_root)))
        return
    if a.mode == "mock":
        from .token_counting import bind_token_counters
        count = bind_token_counters(bundle.tokenizer_factory(manifest["model_id"])).count_text
        print(json.dumps(expansion_mock_preflight(manifest, appworld_root=a.appworld_root,
                                                  count_tokens=count), ensure_ascii=False))
        return
    if not a.authorization_id or not a.authorization_record or not a.manifest_sha256 or not a.output:
        raise SystemExit("EXPANSION REAL EXECUTION BLOCKED: authorization arguments required")
    from .engineering_expansion_authorization import validate_engineering_expansion_authorization
    validate_engineering_expansion_authorization(a.manifest, manifest, a.authorization_record,
        a.authorization_id, a.manifest_sha256, a.appworld_root, a.output)
    from .world_preflight import preflight_world_initialization
    preflight_world_initialization(manifest, bundle, a.appworld_root)
    from .token_preflight import run_token_contract_preflight
    run_token_contract_preflight(manifest, bundle)
    from .authorization import consume_authorization, validate_credential_environment
    validate_credential_environment(manifest)
    consume_authorization(a.authorization_record, a.authorization_id, a.manifest_sha256)
    run_authorized_engineering_expansion(manifest, bundle, a.output, a.authorization_id, configs)


if __name__ == "__main__":
    main()
