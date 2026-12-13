"""Authorization-gated Standard50 with compiled-game-only Native bootstrap."""
import argparse
import json
import os
from pathlib import Path

from csem.schema import require
from .alfworld_authorization import consume
from .alfworld_execution_cli import _append, _exclusive_directory, openai_transport_factory
from .alfworld_formal_evaluation import FORMAL_METHODS, FormalTaskSpec
from .alfworld_production_runner import RunnerLimits
from .alfworld_standard50 import run_stream
from .alfworld_standard50_native import Standard50NativeFactory
from tools.m11_e3_native_acceptance import E2, E2_SHA, native_bindings


def validate(self, task):
        require(self.rows.get(task.task_id) == task, "Standard50 task binding mismatch")


def run_stream(plan, tasks, output, worlds, transport, count_tokens, *, simulated=False):
    """Common execution path for recorded and live transport."""
    policy = StandardPolicy(tasks)
    limits = RunnerLimits(**plan["limits"])
    budget = HardBudget(limits)

    def record_usage(name, row):
        _append(output / (name + ".jsonl"), row)
        production_event(name, row)

    budget.settlement_sink = lambda row: record_usage("usage_settlement", row)
    budget.usage_observation_sink = lambda row: record_usage("usage_observation", row)
    provider = DeepSeekActorProvider(transport)
    for method in FORMAL_METHODS:
        cls = ALFWorldBasicStrategyRunner if method == "Basic Strategy Memory" else ALFWorldProductionRunner
        runner = cls(method=method, seed=0, world_factory=worlds, provider=provider,
                     evaluator_binding=ALFWorldEvaluationBinding(simulated=simulated),
                     task_policy=policy, budget=budget, count_tokens=count_tokens,
                     model_id=plan["model_id"], max_steps=limits.max_steps,
                     max_output_tokens=limits.max_output_tokens,
                     memory_tokens=plan["memory_injection_tokens"])
        for position, task in enumerate(tasks, 1):
            with production_task(output / "telemetry.jsonl", {
                "run_id": plan["run_id"], "benchmark": "ALFWorld", "method": method,
                "task_ids": [item.task_id for item in tasks],
            }, task_id=task.task_id, order_index=position, requested_seed=0) as terminal:
                before = len(worlds.sessions)
                partition = runner.partitions[task.category]
                before_bank = partition.adapter.snapshot()
                payload = runner.run_task(task).to_dict()
                payload["provenance"].pop("held_out_manifest_sha256", None)
                payload["provenance"]["standard50_selection_sha256"] = plan.get("selection_sha256")
                payload["provenance"]["provider_network"] = not simulated
                production_bank(before_bank, partition.adapter.snapshot(),
                                partitions=[task.category], outcome=payload["status"])
                terminal["terminal_status"] = payload["status"]
                _append(output / "results.jsonl", payload)
                require(len(worlds.sessions) == before + 1, "Native session creation mismatch")
                session = worlds.sessions[-1]
                _append(output / "world_lifecycle.jsonl", session.lifecycle)
                provenance = payload.get("provenance", {})
                require(session.closed and not provenance.get("cost_state_may_be_incomplete")
                        and not provenance.get("memory_rollback_failure")
                        and provenance.get("failure_class") != "system_integrity_failure"
                        and payload["status"] not in {"budget_stopped", "evaluation_blocked"},
                        "Stop without retry after integrity or budget failure")
    _append(output / "execution_audit.jsonl", {"event": "completed", "worlds": len(worlds.sessions)})


def validate(path, expected, cache):
    from tools.m11_e_audit import sha, FREEZE, EXPECTED
    require(sha(path) == expected and sha(FREEZE) == EXPECTED, "Manifest or method freeze mismatch")
    plan = json.loads(path.read_text(encoding="utf8"))
    require(plan["schema"] == "m11-e3-alfworld-standard50-v1"
            and plan["real_execution_authorized"] is False
            and plan["methods"] == list(FORMAL_METHODS), "Invalid Standard50 plan")
    require(sha(E2) == E2_SHA, "Original Standard50 contract changed")
    previous = json.loads(E2.read_text(encoding="utf8"))
    for field in ("tasks", "selection", "selection_sha256", "limits", "methods",
                  "model_id", "model_version", "api_base_url", "prompt_sha256", "seed",
                  "automatic_retries", "memory_injection_tokens", "memory_initialization",
                  "cache_revision", "result_directory"):
        require(plan[field] == previous[field], "Frozen Standard50 drift: " + field)
    for source, digest in plan["source_hashes"].items():
        require(sha(source) == digest, "Source hash mismatch: " + source)
    selection = json.loads(Path(plan["selection"]).read_text(encoding="utf8"))
    tasks = tuple(FormalTaskSpec(**row) for row in plan["tasks"])
    require(sha(plan["selection"]) == plan["selection_sha256"], "Selection checksum mismatch")
    require(len({t.task_id for t in tasks}) == 50
            and [t.task_id for t in tasks] == selection["task_order"]
            and all(t.split == "valid_unseen" and t.task_id.startswith("valid_unseen/") for t in tasks)
            and sum(t.category == "alf_placement" for t in tasks) == 25, "Frozen selection mismatch")
    limits = RunnerLimits(**plan["limits"])
    require((limits.usd_per_task, limits.usd_per_method, limits.usd_experiment) == (.05, 2.5, 7.5),
            "Budget drift")
    evidence_path = Path(plan["boundary_evidence"])
    require(sha(evidence_path) == plan["boundary_evidence_sha256"], "Boundary evidence mismatch")
    evidence = json.loads(evidence_path.read_text(encoding="utf8"))
    require([row["task_id"] for row in evidence["public_resets"]] == [t.task_id for t in tasks]
            and all(row["closed"] for row in evidence["public_resets"]), "Boundary reset coverage incomplete")
    require(native_bindings() == evidence["native_bindings"], "Native runtime source drift")
    worlds = Standard50NativeFactory(cache, limits.max_steps, plan["cache_revision"], tasks)
    for task in tasks:
        worlds.resolve_task_files(task)  # hash-only, no World constructed
    require(not Path(plan["result_directory"]).exists(), "Output directory occupied")
    return plan, tasks, worlds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "authorize", "real"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--cache", default="/home/angel/.cache/alfworld/json_2.1.1")
    args = parser.parse_args()
    plan, tasks, worlds = validate(args.manifest, args.sha256, args.cache)
    if args.mode == "preflight":
        print("PASS: 50 identities and file hashes; no Native world or provider constructed")
        return
    require(plan["status"] == "READY_TO_REQUEST_AUTHORIZATION", "Manifest blocked")
    require(args.record is not None, "Approval record required")
    identity = {"manifest_sha256": args.sha256, "authorization_id": "standard50-" + args.sha256,
                "budget_usd": 7.5, "output": plan["result_directory"]}
    if args.mode == "authorize":
        require(input("Type APPROVE STANDARD50 " + args.sha256 + " USD 7.50: ")
                == "APPROVE STANDARD50 " + args.sha256 + " USD 7.50", "Approval phrase mismatch")
        with args.record.open("x", encoding="utf8") as stream:
            json.dump(identity, stream)
            stream.flush()
            os.fsync(stream.fileno())
        return
    require(json.loads(args.record.read_text(encoding="utf8")) == identity, "Approval record mismatch")
    from litellm import token_counter
    count = lambda text: token_counter(model=plan["model_id"], messages=[{"role": "user", "content": text}])
    require(not Path(str(args.record) + ".consumed.json").exists(), "Approval already consumed")
    transport = openai_transport_factory(plan)
    output = _exclusive_directory(plan["result_directory"])
    marker = consume(args.record, identity["authorization_id"], args.sha256)
    _append(output / "execution_audit.jsonl", {"event": "authorization_consumed", "marker": str(marker)})
    try:
        run_stream(plan, tasks, output, worlds, transport, count)
    except BaseException as exc:
        _append(output / "execution_audit.jsonl", {"event": "failed_no_retry", "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    main()
