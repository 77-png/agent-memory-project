import hashlib
import json
from pathlib import Path

import pytest

from m6_memory_runner import alfworld_execution_cli as cli
from m6_memory_runner.alfworld_authorization import generate_authorization
from m6_memory_runner.alfworld_deepseek import DeepSeekActorProvider
from m6_memory_runner.alfworld_dry_run import RecordedWorldFactory, offline_count_tokens
from m6_memory_runner.alfworld_production_runner import (
    ALFWorldEvaluationBinding, ALFWorldProductionRunner, HardBudget, RunnerLimits,
    TaskAccessPolicy, TaskSpec,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "configs/alfworld_positive_transfer_64call_stage_a_pre_authorization_v1.json"
HELD = ROOT / "configs/alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def response(content, *, prompt=20, completion=5):
    return {"choices": [{"finish_reason": "stop", "message": {
        "content": content, "tool_calls": None, "reasoning_content": None}}],
        "usage": {"prompt_tokens": prompt, "prompt_cache_hit_tokens": 0,
                  "prompt_cache_miss_tokens": prompt, "completion_tokens": completion,
                  "completion_tokens_details": {"reasoning_tokens": 0},
                  "total_tokens": prompt + completion}}


def available_from_prompt(prompt):
    rendered = prompt.split("Available actions:\n", 1)[1].split("\n\nChoose", 1)[0]
    return tuple(line[2:] for line in rendered.splitlines() if line.startswith("- "))


class TwoArmTransport:
    """One illegal response in each method; all other responses are admissible."""
    def __init__(self):
        self.calls = 0

    def __call__(self, **request):
        self.calls += 1
        actions = available_from_prompt(request["messages"][0]["content"])
        # Each recorded Placement task uses two actions and each State task
        # three. Task 2 begins at call 3 in No Memory and call 18 in CSEM.
        action = "take imaginary object 99 from nowhere" if self.calls in (3, 18) else actions[0]
        return response("Thought: choose a public action\nAction: " + action)


class JournalWorldFactory(RecordedWorldFactory):
    @property
    def sessions(self):
        return [world for _, world in self.created]


def test_full_execution_controller_persists_invalid_actions_and_continues(tmp_path, monkeypatch):
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    source["status"] = "READY_TO_REQUEST_AUTHORIZATION"
    source["result_directory"] = str(tmp_path / "results")
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    policy = TaskAccessPolicy(HELD, LEDGER)
    grant = generate_authorization(
        source_path=source_path, expected_source_sha256=digest(source_path), policy=policy,
        manifest_path=tmp_path / "authorized.json", record_path=tmp_path / "record.json",
        diff_path=tmp_path / "diff.json", authorized_at="TEST",
        authorization_source="TEST ONLY; zero-network injected transport")
    worlds = JournalWorldFactory()
    monkeypatch.setattr(cli, "NativeALFWorldFactory", lambda *args, **kwargs: worlds)
    transport = TwoArmTransport()

    class Args:
        manifest = Path(grant["manifest"])
        authorization_record = Path(grant["record"])
        manifest_sha256 = grant["manifest_sha256"]
        authorization_id = grant["authorization_id"]
        held_out_manifest = HELD
        exposure_ledger = LEDGER
        cache_root = tmp_path
        count_tokens = staticmethod(offline_count_tokens)

    output = cli.execute_authorized(Args, provider_factory=lambda manifest: transport)
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    lifecycles = [json.loads(line) for line in
                  (output / "world_lifecycle.jsonl").read_text().splitlines()]
    assert len(rows) == len(lifecycles) == 12
    failed = [row for row in rows if row["failure_reason"] == "provider_action_not_admissible"]
    assert [row["method"] for row in failed] == ["No Memory", "CSEM Full"]
    assert all(row["status"] == "failed" and row["official_success"] is False for row in failed)
    assert all(row["provenance"]["invalid_actions"] == 1 for row in failed)
    assert all(row["provenance"]["role_accounting"]["actor"]["operations"] == 1
               for row in failed)
    assert all(row["steps"] == 0 for row in failed)  # rejected action never reached World.step
    assert all(any(event["event"] == "close_succeeded" for event in lifecycle)
               for lifecycle in lifecycles)
    assert transport.calls == 30  # no retry or extra call after either invalid response
    audit = [json.loads(line) for line in (output / "execution_audit.jsonl").read_text().splitlines()]
    assert audit[-1]["event"] == "completed" and audit[-1]["worlds"] == 12
    assert audit[-1]["all_worlds_closed"] is True


def test_unknown_usage_stops_after_one_response_and_closes_world():
    calls = []
    def malformed_transport(**request):
        calls.append(request)
        value = response("Thought: x\nAction: take current object from current source")
        del value["usage"]["prompt_cache_miss_tokens"]
        return value
    plan = json.loads(SOURCE.read_text(encoding="utf-8"))
    policy = TaskAccessPolicy(HELD, LEDGER)
    task = TaskSpec(**plan["tasks"][0])
    limits = RunnerLimits(**plan["limits"])
    worlds = RecordedWorldFactory()
    runner = ALFWorldProductionRunner(
        method="No Memory", seed=0, world_factory=worlds,
        provider=DeepSeekActorProvider(malformed_transport),
        evaluator_binding=ALFWorldEvaluationBinding(simulated=True), task_policy=policy,
        budget=HardBudget(limits), count_tokens=offline_count_tokens,
        model_id="deepseek-flash", max_steps=limits.max_steps, max_output_tokens=512,
        memory_tokens=4000)
    result = runner.run_task(task).to_dict()
    assert len(calls) == 1
    assert len(worlds.created) == 1 and worlds.created[0][1].closed
    assert result["status"] == "failed"
    assert result["provenance"]["failure_class"] == "system_integrity_failure"
    assert result["provenance"]["cost_state_may_be_incomplete"] is True
    assert result["provenance"]["memory_rollback_verified"] is True
    assert runner.results == []
