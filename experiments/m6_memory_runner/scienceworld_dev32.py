"""Independent authorization-gated ScienceWorld dev32 controller."""
import argparse
from dataclasses import replace
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

from csem.schema import digest, require
from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
from .alfworld_production_runner import HardBudget, RunnerLimits
from .m10_a4_candidate import ARMS, bind_scienceworld
from .m10_e_logging import EvaluationJournal
from .scienceworld_authorization import sha256
from .scienceworld_deepseek import prompt_sha256
from .scienceworld_execution_cli import _append, _claim, _transport
from .scienceworld_native_binding import NativeScienceWorldFactory

QUALIFICATION = Path("reports/m10_e3/scienceworld_development_candidate.json")
FRESH_SCHEMA = "m10-a9-scienceworld-dev32-v2"
FRESH_OUTPUT = "artifacts/m10_a9_scienceworld_dev32_attempt"
RESPONSE_POLICY = "continue_after_settled_explicit_length_only"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def approval(manifest_hash):
    return f"APPROVE SCIENCEWORLD DEV32 USD 3.20 {manifest_hash}"


def validate(plan):
    require(plan["schema"] == FRESH_SCHEMA
            and plan["result_directory"] == FRESH_OUTPUT
            and plan["response_failure_policy"] == RESPONSE_POLICY
            and plan["real_execution_authorized"] is False and plan["authorization"] is None
            and plan["methods"] == list(ARMS) and plan["episodes"] == 32
            and plan["model_id"] == "deepseek-flash" and plan["api_base_url"] == "https://api.deepseek.com"
            and plan["prompt_sha256"] == prompt_sha256(), "ScienceWorld pilot contract mismatch")
    require(sha256(QUALIFICATION) == plan["qualification_sha256"], "Qualification drift")
    qualification = read(QUALIFICATION)
    require(plan["task_ids"] == qualification["task_order"]
            and len(set(plan["task_ids"])) == 8, "Development order drift")
    for row in qualification["checks"]:
        expected, repeat = row["public_reset_fingerprints"]
        require(expected == repeat == plan["fingerprints"][row["task_id"]]
                and row["status"] == "qualified_development", "Unqualified public initial state")
    for path, expected in plan["source_sha256"].items():
        require(sha256(path) == expected, "Source drift: " + path)
    require(sys.executable == plan["python_executable"] and shutil.which("java")
            and all(version(package) == expected for package, expected in plan["versions"].items()),
            "ScienceWorld WSL runtime drift")
    limits = RunnerLimits(**plan["limits"])
    require((limits.usd_per_task, limits.usd_per_method, limits.usd_experiment) == (0.1, 0.8, 3.2),
            "Approved proposed budget drift")
    require(limits.max_output_tokens == 512, "Output token limit drift")
    return limits


def allow_length_continuation(plan, row, before, after):
    failure = row.get("failed_response", {})
    return (
        plan.get("response_failure_policy") == RESPONSE_POLICY
        and row.get("failure_reason") == "provider_output_length"
        and row.get("termination_reason") == "provider_output_failure"
        and row.get("status") == "failed" and row.get("official_success") is None
        and row.get("usage_settlement_status") == "settled"
        and row.get("api_cost_usd") is not None
        and row.get("usage_uncertain") is False and row.get("world_close") is True
        and row.get("halt_experiment") is False and before == after == row.get("snapshot")
        and failure.get("finish_reason") == "length"
        and failure.get("content_type") == "str"
        and failure.get("output_complete") is False
        and failure.get("native_action_submitted") is False
        and bool(failure.get("request_id")) and bool(failure.get("provider_response_id"))
    )


class QualifiedAdapter(ScienceWorldBenchmarkAdapter):
    def __init__(self, factory, fingerprints):
        super().__init__(factory, seed=0)
        self.fingerprints = fingerprints

    def reset(self, handle):
        observation = super().reset(handle)
        actions = sorted(set(self.admissible_actions(handle)))
        goal = handle.state["goal"]
        expected = self.fingerprints[handle.task_id]
        require(digest([goal, observation, actions]) == expected["initial_public_state_sha256"]
                and handle.owner.native_seed_applied is False, "Public Native reset drift")
        return observation


def execute(plan, limits, output, manifest_hash, identity, transport_factory):
    output = Path(output)
    require(not output.exists(), "Output directory occupied")
    # The fixed paid output and its exclusive sibling claim prevent replay even
    # when an attempt ends before any episodes are durably written.
    with output.with_suffix(".attempt.json").open("x", encoding="utf8") as claim:
        json.dump({"manifest_sha256": manifest_hash, "authorization_id": identity}, claim)
        claim.flush()
        os.fsync(claim.fileno())
    _claim(output)
    budget = HardBudget(limits)
    budget.usage_observation_sink = lambda row: _append(output / "provider_usage.jsonl", row)
    count_tokens = lambda text: len(text.encode("utf8"))
    transport = transport_factory()
    results = []
    for arm in ARMS:
        with (output / "events.jsonl").open("a", encoding="utf8") as stream:
            journal = EvaluationJournal(stream, {"run_id": identity, "method": arm,
                                                  "manifest_sha256": manifest_hash})
            budget.settlement_sink = None
            runner = bind_scienceworld(
                arm, transport=transport, journal=journal, count_tokens=count_tokens, budget=budget,
                adapter_factory=lambda: QualifiedAdapter(NativeScienceWorldFactory(100), plan["fingerprints"]),
                max_steps=limits.max_steps, model_id=plan["model_id"],
                max_output_tokens=limits.max_output_tokens)
            # Distinct labels are also the shared budget's method keys.
            runner.method = arm
            journal.emit("initial_memory", snapshot=runner.memory.snapshot())
            for index, task_id in enumerate(plan["task_ids"]):
                before = runner.memory.snapshot()
                rejections = len(budget.rejections)
                row = journal.run_task(runner, {"task_id": task_id}, order_index=index, attempt_id="1")
                rejected = len(budget.rejections) != rejections
                if rejected:
                    journal.emit("budget_rejected", **budget.rejections[-1])
                snapshot = runner.memory.snapshot()
                if (allow_length_continuation(plan, row, before, snapshot)
                        and budget.rows
                        and budget.rows[-1]["request_id"] == row["failed_response"]["request_id"]):
                    row["failure_class"] = "model_output_failure"
                    journal.emit("settled_length_task_failure", task_id=task_id,
                                 response=row["failed_response"], bank_rolled_back=True,
                                 world_closed=True, official_success=None)
                abnormal = (not row["world_close"] or row["halt_experiment"]
                            or row.get("failure_class") == "system_integrity_failure"
                            or (row["termination_reason"] in ("execution_exception", "memory_update_failed")
                                and not rejected))
                if abnormal or len(snapshot.encode("utf8")) > 262144:
                    runner.memory.restore(before)
                    journal.emit("rollback", task_id=task_id, snapshot=runner.memory.snapshot())
                    row["snapshot"] = runner.memory.snapshot()
                    _append(output / "results.jsonl", row)
                    raise RuntimeError("ScienceWorld pilot stopped after lifecycle or integrity failure")
                _append(output / "results.jsonl", row)
                results.append(row)
    _append(output / "execution_audit.jsonl", {"event": "completed", "episodes": len(results)})
    return results


def recorded(plan, limits, output, manifest_hash):
    from unittest.mock import Mock
    counters = {"calls": 0}
    def transport(**request):
        counters["calls"] += 1
        text = request["messages"][0]["content"]
        action_id = re.search(r"(?m)^(A\d+)\tlook around$", text).group(1)
        return {"id": f"recorded-{counters['calls']}", "usage": {
            "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1},
            "choices": [{"finish_reason": "stop", "message": {"content": "Action-ID: " + action_id}}]}

    one_step = replace(limits, max_steps=1, calls_per_task=1, calls_per_method=8, calls_experiment=32)
    rows = execute(plan, one_step, output, manifest_hash, "recorded", lambda: transport)
    require(len(rows) == counters["calls"] == 32 and all(
        row["world_close"] and row["termination_reason"] == "runner_step_limit" for row in rows),
        "Recorded lifecycle drift")
    require([(row["method"], row["task_id"]) for row in rows] ==
            [(arm, task) for arm in ARMS for task in plan["task_ids"]], "Recorded order drift")
    events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf8").splitlines()]
    reserved = {row["request_id"] for row in events if row["event"] == "request_reserved"}
    settled = {row["settlement"]["request_id"] for row in events if row["event"] == "provider_settlement"}
    require(len(reserved) == 32 and reserved == settled
            and sum(row["event"] == "initial_memory" and json.loads(row["snapshot"]) == []
                    for row in events) == 4, "Recorded settlement or Bank drift")
    unavailable = Mock(side_effect=AssertionError("Replay reached transport"))
    try:
        execute(plan, one_step, output, manifest_hash, "recorded", unavailable)
    except ValueError:
        require(not unavailable.called, "Replay accessed transport")
    else:
        raise AssertionError("Replay accepted")
    def unknown(**request):
        raise RuntimeError("Recorded unknown usage")
    failed = output.with_name(output.name + "_rollback")
    try:
        execute(plan, one_step, failed, manifest_hash, "recorded-rollback", lambda: unknown)
    except RuntimeError as error:
        require(str(error).startswith("ScienceWorld pilot stopped"), "Unexpected fault failure")
    else:
        raise AssertionError("Unknown usage did not stop the run")
    row = json.loads((failed / "results.jsonl").read_text(encoding="utf8"))
    require(row["world_close"] and row["usage_uncertain"] and row["api_cost_usd"] is None
            and json.loads(row["snapshot"]) == [], "Recorded rollback drift")
    print("SCIENCEWORLD_DEV32_RECORDED_OK")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("validate-only", "recorded", "create-authorization", "run"))
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--authorization-record", type=Path)
    cli.add_argument("--recorded-output", type=Path)
    args = cli.parse_args()
    manifest_hash = sha256(args.manifest)
    require(manifest_hash == args.manifest_sha256, "Manifest SHA256 mismatch")
    plan = read(args.manifest)
    limits = validate(plan)
    if args.mode == "validate-only":
        print("SCIENCEWORLD_DEV32_PREFLIGHT_OK")
        return
    if args.mode == "recorded":
        require(args.recorded_output is not None, "Recorded output required")
        recorded(plan, limits, args.recorded_output, manifest_hash)
        return
    require(plan["status"] == "READY_TO_REQUEST_AUTHORIZATION", "Candidate acceptance incomplete")
    require(args.authorization_record is not None, "Separate human approval record required")
    phrase = approval(manifest_hash)
    if args.mode == "create-authorization":
        require(sys.stdin.isatty() and input(phrase + "\n> ") == phrase, "Human approval required")
        with args.authorization_record.open("x", encoding="utf8") as stream:
            json.dump({"manifest_sha256": manifest_hash, "authorization_id": uuid.uuid4().hex,
                       "paid_execution": True, "single_use": True, "approval": phrase}, stream, indent=2)
        return
    record = read(args.authorization_record)
    require(re.fullmatch(r"[a-f0-9]{32}", record.get("authorization_id", ""))
            and record.get("manifest_sha256") == manifest_hash and record.get("approval") == phrase
            and record.get("paid_execution") is True and record.get("single_use") is True,
            "Human authorization record mismatch")
    require(bool(os.environ.get("DEEPSEEK_API_KEY")), "DEEPSEEK_API_KEY missing")
    require(sys.stdin.isatty() and input(phrase + "\n> ") == phrase, "Interactive confirmation required")
    execute(plan, limits, plan["result_directory"], manifest_hash, record["authorization_id"],
            lambda: _transport(plan))


if __name__ == "__main__":
    main()
