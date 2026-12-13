"""Authorization-gated ALFWorld Compatibility-Gate ablation execution."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from csem.schema import require
from .alfworld_authorization import consume
from .alfworld_deepseek import DeepSeekActorProvider
from .alfworld_execution_cli import _append, _exclusive_directory, openai_transport_factory
from .alfworld_gate_ablation_authorization import validate_authorization
from .alfworld_gate_ablation_runner import (
    GATE_ABLATION_METHODS, validate_gate_ablation_plan_before_provider,
)
from .alfworld_native_binding import NativeALFWorldFactory
from .alfworld_production_runner import (ALFWorldEvaluationBinding, ALFWorldProductionRunner,
    HardBudget, InterruptedTask, RunnerLimits, TaskAccessPolicy)


def execute_authorized(args, provider_factory=openai_transport_factory):
    policy = TaskAccessPolicy(args.held_out_manifest, args.exposure_ledger)
    manifest, _ = validate_authorization(args.manifest, args.authorization_record,
        args.manifest_sha256, args.authorization_id, policy)
    source = json.loads(Path(manifest["authorization"]["source_manifest_path"]).read_text())
    tasks = validate_gate_ablation_plan_before_provider(source, policy)
    marker = consume(args.authorization_record, args.authorization_id, args.manifest_sha256)
    output = _exclusive_directory(manifest["result_directory"])
    _append(output / "execution_audit.jsonl", {"event": "authorization_consumed",
        "marker": str(marker), "authorization_id": args.authorization_id})
    provider = DeepSeekActorProvider(provider_factory(manifest))
    limits = RunnerLimits(**manifest["limits"]); budget = HardBudget(limits)
    budget.settlement_sink = lambda row: _append(output / "usage_settlements.jsonl", row)
    worlds = NativeALFWorldFactory(args.cache_root, limits.max_steps, manifest["cache_revision"])
    try:
        for method in GATE_ABLATION_METHODS:
            runner = ALFWorldProductionRunner(method=method, seed=manifest["seed"],
                world_factory=worlds, provider=provider,
                evaluator_binding=ALFWorldEvaluationBinding(simulated=False), task_policy=policy,
                budget=budget, count_tokens=args.count_tokens, model_id=manifest["model_id"],
                max_steps=limits.max_steps, max_output_tokens=limits.max_output_tokens,
                memory_tokens=manifest["memory_injection_tokens"])
            for task in tasks:
                try:
                    result = runner.run_task(task)
                except InterruptedTask as error:
                    result = error.result
                    result_record = result.to_dict()
                    _append(output / "results.jsonl", result_record)
                    lifecycle = (worlds.sessions[-1].lifecycle if worlds.sessions else [])
                    _append(output / "world_lifecycle.jsonl", lifecycle)
                    _append(output / "execution_audit.jsonl", {
                        "event": "keyboard_interrupt_persisted_no_retry",
                        "task_id": task.task_id, "method": method,
                        "failure_reason": result_record.get("failure_reason"),
                        "cost_state_may_be_incomplete": result_record["provenance"].get(
                            "cost_state_may_be_incomplete"),
                        "world_close_succeeded": result_record["provenance"].get(
                            "world_close_succeeded"),
                        "memory_rollback_verified": result_record["memory_operations"].get(
                            "memory_rollback_verified")})
                    raise
                result_record = result.to_dict()
                _append(output / "results.jsonl", result_record)
                _append(output / "world_lifecycle.jsonl", worlds.sessions[-1].lifecycle)
                if result_record["provenance"].get("cost_state_may_be_incomplete"):
                    raise RuntimeError(
                        "Provider cost could not be settled; stopping experiment without retry")
    except BaseException as error:
        try:
            if not isinstance(error, InterruptedTask):
                _append(output / "execution_audit.jsonl", {"event": "failed_no_retry",
                    "error_type": type(error).__name__, "error": str(error),
                    "cost_state_may_be_incomplete": True})
        except BaseException: pass
        raise
    _append(output / "execution_audit.jsonl", {"event": "completed",
        "worlds": len(worlds.sessions), "all_worlds_closed": all(x.closed for x in worlds.sessions)})
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("validate-only", "real"), required=True)
    p.add_argument("--manifest", required=True); p.add_argument("--manifest-sha256")
    p.add_argument("--authorization-id"); p.add_argument("--authorization-record")
    p.add_argument("--held-out-manifest", default="configs/alfworld_held_out_freeze_v1.json")
    p.add_argument("--exposure-ledger", default="artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    p.add_argument("--cache-root", default="/home/angel/.cache/alfworld/json_2.1.1")
    args = p.parse_args(argv); policy = TaskAccessPolicy(args.held_out_manifest, args.exposure_ledger)
    if args.mode == "validate-only":
        validate_gate_ablation_plan_before_provider(json.loads(Path(args.manifest).read_text()), policy)
        print(json.dumps({"status": "PASS", "provider_constructed": False,
                          "authorization_consumed": False})); return 0
    require(all((args.manifest_sha256, args.authorization_id, args.authorization_record)),
            "Real mode authorization incomplete")
    from litellm import token_counter
    args.count_tokens = lambda text: token_counter(model="deepseek-flash",
        messages=[{"role": "user", "content": text}])
    execute_authorized(args); return 0


if __name__ == "__main__": raise SystemExit(main())
