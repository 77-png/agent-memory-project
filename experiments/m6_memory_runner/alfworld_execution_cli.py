"""Single ALFWorld execution controller. Real mode is authorization-gated."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from csem.schema import require
from .alfworld_authorization import consume, validate_authorization
from .alfworld_deepseek import DeepSeekActorProvider
from .alfworld_dry_run import RecordedProvider
from .alfworld_native_binding import NativeALFWorldFactory
from .alfworld_production_runner import (ALFWorldEvaluationBinding, ALFWorldProductionRunner,
    HardBudget, RunnerLimits, TaskAccessPolicy, validate_plan_before_provider)


def _exclusive_directory(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.mkdir(exist_ok=False)
    return path


def _append(path, value):
    payload = json.dumps(value, sort_keys=True) + "\n"
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def openai_transport_factory(manifest):
    require(bool(os.environ.get("DEEPSEEK_API_KEY")), "DEEPSEEK_API_KEY missing")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=manifest["api_base_url"], max_retries=0)
    def transport(**kwargs):
        # Deliberately one attempt. Ambiguous timeout/error is never replayed.
        return client.chat.completions.create(**kwargs).model_dump()
    return transport


def execute_authorized(args, *, provider_factory=openai_transport_factory):
    policy = TaskAccessPolicy(args.held_out_manifest, args.exposure_ledger)
    manifest, record = validate_authorization(args.manifest, args.authorization_record,
        args.manifest_sha256, args.authorization_id, policy)
    source = json.loads(Path(manifest["authorization"]["source_manifest_path"]).read_text())
    tasks = validate_plan_before_provider(source, policy)
    # Authorization is consumed before output claim by contract. If claim fails,
    # the consumed marker is durable and this attempt cannot be replayed.
    marker = consume(args.authorization_record, args.authorization_id, args.manifest_sha256)
    output = _exclusive_directory(manifest["result_directory"])
    _append(output/"execution_audit.jsonl", {"event": "authorization_consumed",
        "marker": str(marker), "authorization_id": args.authorization_id})
    provider = DeepSeekActorProvider(provider_factory(manifest))
    limits = RunnerLimits(**manifest["limits"]); budget = HardBudget(limits)
    worlds = NativeALFWorldFactory(args.cache_root, limits.max_steps, manifest["cache_revision"])
    try:
        for method in manifest["methods"]:
            runner = ALFWorldProductionRunner(method=method, seed=manifest["seed"],
                world_factory=worlds, provider=provider,
                evaluator_binding=ALFWorldEvaluationBinding(simulated=False), task_policy=policy,
                budget=budget, count_tokens=args.count_tokens, model_id=manifest["model_id"],
                max_steps=limits.max_steps, max_output_tokens=limits.max_output_tokens,
                memory_tokens=manifest["memory_injection_tokens"])
            for task in tasks:
                result = runner.run_task(task)
                _append(output/"results.jsonl", result.to_dict())
                _append(output/"world_lifecycle.jsonl", worlds.sessions[-1].lifecycle)
                if result.provenance.get("cost_state_may_be_incomplete"):
                    raise RuntimeError("ALFWorld stopped after unknown Provider usage")
    except BaseException as error:
        try:
            _append(output/"execution_audit.jsonl", {"event": "failed_no_retry",
                "error_type": type(error).__name__, "error": str(error),
                "cost_state_may_be_incomplete": True})
        except BaseException:
            # Durable-journal failure must never replace the original execution
            # exception. The consumed marker remains the non-replay evidence.
            pass
        raise
    _append(output/"execution_audit.jsonl", {"event": "completed",
        "worlds": len(worlds.sessions), "all_worlds_closed": all(x.closed for x in worlds.sessions)})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate-only", "real"), required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--authorization-id")
    parser.add_argument("--authorization-record")
    parser.add_argument("--held-out-manifest", default="configs/alfworld_held_out_freeze_v1.json")
    parser.add_argument("--exposure-ledger", default="artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    parser.add_argument("--cache-root", default="/home/angel/.cache/alfworld/json_2.1.1")
    args = parser.parse_args(argv)
    policy = TaskAccessPolicy(args.held_out_manifest, args.exposure_ledger)
    if args.mode == "validate-only":
        validate_plan_before_provider(json.loads(Path(args.manifest).read_text()), policy)
        print(json.dumps({"status": "PASS", "provider_constructed": False,
                          "authorization_consumed": False}))
        return 0
    require(all((args.manifest_sha256, args.authorization_id, args.authorization_record)),
            "Real mode requires complete authorization binding")
    # Token counting is supplied by the frozen target environment in real mode.
    from litellm import token_counter
    args.count_tokens = lambda text: token_counter(model="deepseek-flash",
        messages=[{"role": "user", "content": text}])
    execute_authorized(args)
    return 0


if __name__ == "__main__": raise SystemExit(main())

