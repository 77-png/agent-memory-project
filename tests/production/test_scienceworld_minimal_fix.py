import hashlib
import json
from types import SimpleNamespace

import pytest

from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
from csem.scienceworld_memory import (
    ScienceWorldBasicStrategyMemory, ScienceWorldCSEMMemory, ScienceWorldNoMemory,
)
from experiments.m6_memory_runner.alfworld_production_runner import (
    HardBudget, ProviderUsage, RunnerLimits,
)
from experiments.m6_memory_runner.scienceworld_authorization import (
    generate_authorization, validate_pre_authorization,
)
from experiments.m6_memory_runner.scienceworld_deepseek import (
    ScienceWorldProviderResponseFailure, prompt_sha256,
)
from experiments.m6_memory_runner.scienceworld_production_runner import (
    METHODS, ScienceWorldProductionRunner,
)


TASK = {"task_id": "find-plant:151", "task_name": "find-plant", "variation_id": 151}


def _limits():
    return RunnerLimits(16, 512, 16, 16, 16, .10, .10, .10, .3, .006, 1.2)


class Provider:
    def __init__(self, mode="valid"):
        self.calls = 0
        self.mode = mode

    def complete(self, **kwargs):
        self.calls += 1
        usage = ProviderUsage(100, 5, 0, 0, 0.01)
        if self.mode == "interrupt":
            raise KeyboardInterrupt()
        if self.mode == "transport":
            raise RuntimeError("transport failed")
        if self.mode == "content":
            raise ScienceWorldProviderResponseFailure(
                "provider_response_incomplete", usage=usage,
                provider_response_id="resp-1")
        if self.mode == "missing_usage":
            return {"action": kwargs["actions"][0]}
        return {"action": kwargs["actions"][0], "usage": usage,
                "provider_response_id": "resp-1"}


class World:
    def __init__(self, *, native_invalid=False, close_failure=False):
        self.stage = 0
        self.action_reads = 0
        self.native_invalid = native_invalid
        self.close_failure = close_failure

    def reset(self):
        return "public reset observation", {"taskDesc": "Find a plant.", "score": 0, "moves": 0}

    def taskdescription(self):
        return "Find a plant."

    def get_valid_action_object_combinations(self):
        self.action_reads += 1
        if self.native_invalid and self.action_reads >= 3:
            return ["inventory"]
        return ["focus on fern"] if self.stage == 0 else ["move fern to red box"]

    def step(self, action):
        if self.native_invalid:
            return "No known action matches that input.", 0, False, {
                "score": 0, "moves": 0, "valid": False}
        self.stage += 1
        done = self.stage == 2
        return ("focused" if not done else "completed", 50, done,
                {"score": 100 if done else 50, "moves": self.stage, "valid": True})

    def close(self):
        if self.close_failure:
            raise RuntimeError("close failed")


def _adapter(world):
    return lambda: ScienceWorldBenchmarkAdapter(lambda *_: world, seed=0)


def _memory(method):
    return {"No Memory": ScienceWorldNoMemory,
            "Basic Strategy Memory": ScienceWorldBasicStrategyMemory,
            "CSEM Full": ScienceWorldCSEMMemory}[method]()


def _run(method, world, provider, journal):
    memory = _memory(method)
    runner = ScienceWorldProductionRunner(
        method=method, adapter_factory=_adapter(world), provider=provider,
        memory=memory, budget=HardBudget(_limits()), max_steps=16,
        count_tokens=lambda _: 100, journal=journal.append,
    )
    return runner, memory, runner.run_task(TASK)


@pytest.mark.parametrize("method", METHODS)
def test_success_journal_is_actor_visible_and_equivalent_across_methods(method):
    journal = []
    runner, memory, row = _run(method, World(), Provider(), journal)
    steps = [event for event in journal if event["event"] == "step_executed"]
    assert row["status"] == "completed" and row["official_success"] is True
    assert row["native_score"] == 100 and row["world_close"] is True
    assert len(steps) == 2 and steps[0]["observation_before"] == "public reset observation"
    assert steps[0]["selected_action"] == steps[0]["native_executed_action"]
    assert steps[0]["native_action_valid"] is True
    assert steps[1]["returned_observation"] == "completed"
    assert steps[1]["usage_status"] == "settled" and steps[1]["settled_cost_usd"] > 0
    assert all("oracle" not in json.dumps(event).lower()
               and "gold" not in json.dumps(event).lower() for event in journal)
    assert journal[-1]["event"] == "world_close" and journal[-1]["close_succeeded"]


@pytest.mark.parametrize("method", METHODS)
def test_native_invalid_action_settles_usage_rolls_back_and_closes(method):
    journal = []
    memory = _memory(method)
    before = memory.snapshot()
    runner = ScienceWorldProductionRunner(
        method=method, adapter_factory=_adapter(World(native_invalid=True)),
        provider=Provider(), memory=memory, budget=HardBudget(_limits()),
        max_steps=16, count_tokens=lambda _: 100, journal=journal.append)
    row = runner.run_task(TASK)
    assert row["status"] == "failed" and row["failure_reason"] == "invalid_action"
    assert row["invalid_action_stage"] == "native_step_validation"
    assert row["official_success"] is None and row["native_score"] is None
    assert row["actor_calls"] == 1 and row["submitted_actions"] == 1
    assert row["api_cost_usd"] > 0 and memory.snapshot() == before and row["world_close"]
    step = next(event for event in journal if event["event"] == "step_executed")
    assert step["native_action_valid"] is False and step["usage_status"] == "settled"


def test_billable_content_failure_is_settled_without_native_step():
    journal = []
    runner, memory, row = _run("No Memory", World(), Provider("content"), journal)
    assert row["failure_reason"] == "provider_response_incomplete"
    assert row["actor_calls"] == 1 and row["submitted_actions"] == 0
    assert row["api_cost_usd"] > 0 and row["usage_uncertain"] is False
    event = next(event for event in journal if event["event"] == "step_failed")
    assert event["usage_status"] == "settled" and event["provider_response_id"] == "resp-1"


@pytest.mark.parametrize("mode", ["transport", "missing_usage"])
def test_unknown_usage_halts_experiment_and_preserves_partial_journal(mode):
    journal = []
    runner, memory, row = _run("CSEM Full", World(), Provider(mode), journal)
    assert row["halt_experiment"] is True and row["usage_uncertain"] is True
    assert row["actor_calls"] == 0 and row["api_cost_usd"] is None
    assert row["known_api_cost_usd"] == 0
    assert row["world_close"] is True
    assert any(event["event"] == "request_reserved" for event in journal)
    failure = next(event for event in journal if event["event"] == "step_failed")
    assert failure["usage_status"] == "unknown" and failure["settled_cost_usd"] is None


def test_keyboard_interrupt_rolls_back_closes_and_propagates():
    journal = []
    memory = ScienceWorldCSEMMemory()
    before = memory.snapshot()
    runner = ScienceWorldProductionRunner(
        method="CSEM Full", adapter_factory=_adapter(World()),
        provider=Provider("interrupt"), memory=memory, budget=HardBudget(_limits()),
        max_steps=16, count_tokens=lambda _: 100, journal=journal.append)
    with pytest.raises(KeyboardInterrupt):
        runner.run_task(TASK)
    assert memory.snapshot() == before and runner.results[-1]["world_close"] is True
    assert any(event["event"] == "task_failed" and event["memory_rolled_back"]
               for event in journal)
    assert journal[-1]["event"] == "world_close"


def test_world_close_failure_cannot_remain_successful():
    journal = []
    runner, memory, row = _run("No Memory", World(close_failure=True), Provider(), journal)
    assert row["status"] == "failed" and row["failure_reason"] == "world_close_failed"
    assert row["world_close"] is False and row["close_failure_reason"] == "RuntimeError"
    assert journal[-1]["event"] == "world_close" and not journal[-1]["close_succeeded"]


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _smoke_manifest(tmp_path):
    source = tmp_path / "bound.py"
    source.write_text("BOUND=True\n", encoding="utf-8")
    candidate = tmp_path / "candidate.json"
    candidate_sha = _write(candidate, {"rows": [TASK]})
    ledger = tmp_path / "ledger.json"
    ledger_sha = _write(ledger, {"rows": [{"task_id": TASK["task_id"],
        "classification": "development_exposed_engineering_only"}]})
    return {
        "schema_version": "scienceworld-actor-smoke-v1",
        "manifest_version": "scienceworld-actor-smoke-v1-preauthorization",
        "status": "READY_TO_REQUEST_AUTHORIZATION", "real_execution_authorized": False,
        "authorization": None, "initial_state_protocol_confirmed": True,
        "methods": ["No Memory"], "seed": 0, "prompt_sha256": prompt_sha256(),
        "automatic_retries": False, "held_out_access": False,
        "provider": "DeepSeek Official API", "api_base_url": "https://api.deepseek.com",
        "model_id": "deepseek-flash", "thinking_mode": "disabled", "tool_calling": "disabled",
        "memory_injection_tokens": 4000, "tasks": [TASK],
        "candidate_manifest": {"path": str(candidate), "sha256": candidate_sha},
        "exposure_ledger": {"path": str(ledger), "sha256": ledger_sha},
        "official_success_criterion": "native_score_equals_100",
        "gold_path_access": False, "oracle_access": False, "scripted_solver": False,
        "limits": {"max_steps": 16, "max_output_tokens": 512, "calls_per_task": 16,
            "calls_per_method": 16, "calls_experiment": 16, "usd_per_task": .10,
            "usd_per_method": .10, "usd_experiment": .10,
            "input_usd_per_million": .3, "cached_input_usd_per_million": .006,
            "output_usd_per_million": 1.2},
        "source_hashes": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
        "result_directory": str(tmp_path / "results"),
    }


def test_smoke_authorization_schema_and_approval_are_fail_closed(tmp_path):
    source_path = tmp_path / "pre.json"
    manifest = _smoke_manifest(tmp_path)
    source_sha = _write(source_path, manifest)
    validate_pre_authorization(source_path, source_sha)
    bad_approval = f"approve {source_sha} find-plant:151 16 Provider calls $0.10 global"
    with pytest.raises(Exception, match="approval scope incomplete"):
        generate_authorization(source_path=source_path, expected_sha256=source_sha,
            manifest_path=tmp_path / "authorized.json", record_path=tmp_path / "record.json",
            approval=bad_approval,
            approval_sha256=hashlib.sha256(bad_approval.encode()).hexdigest())
    assert not (tmp_path / "authorized.json").exists()
    assert not (tmp_path / "record.json").exists()
