import json
import re
import sqlite3
from pathlib import Path

import pytest

from baselines.reasoningbank.adapter import ReasoningBankStorageCapacity
from baselines.reasoningbank.prompts import JUDGE_SYSTEM
from reports.m27_b_scienceworld_formal_completion.production import (
    M27ScienceWorldRunner, run_arms,
)
from reports.m27_b_scienceworld_formal_completion.shared_requests import (
    RecoveryMismatch, RequestLedger, RequestSession,
)


def _ledger(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ledger = RequestLedger(path, total_usd=50.0, arm_usd=25.0, task_usd=.5)
    return ledger


def _reply(content, *, output_tokens=2):
    return {
        "id": "recorded-response",
        "usage": {
            "prompt_tokens": 10,
            "prompt_cache_hit_tokens": 4,
            "prompt_cache_miss_tokens": 6,
            "completion_tokens": output_tokens,
            "total_tokens": 10 + output_tokens,
        },
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
    }


def test_request_cache_preserves_discounted_settlement_and_replays(tmp_path):
    ledger = _ledger(tmp_path / "usage.sqlite3")
    sent = []

    def transport(**payload):
        sent.append(payload)
        return _reply("ok")

    payload = dict(model="deepseek-flash", messages=[{"role": "user", "content": "prompt"}],
                   temperature=0, max_tokens=512)
    state = {"observation": "public", "actions": ["look"]}
    first = RequestSession(ledger, "Trajectory Memory", "test-conductivity:725",
                           transport, provider_log=lambda _: None)
    first.set_public_state(state)
    first.request("actor", payload)
    first.verify_complete()

    replay = RequestSession(ledger, "Trajectory Memory", "test-conductivity:725",
                            lambda **_: pytest.fail("cached response made a network call"),
                            provider_log=lambda _: None)
    replay.set_public_state(state)
    assert replay.request("actor", payload)["choices"][0]["message"]["content"] == "ok"
    replay.verify_complete()
    summary = ledger.usage_summary()
    assert len(sent) == 1
    assert summary["rows"] == [{
        "arm": "Trajectory Memory", "role": "actor", "state": "settled",
        "requests": 1, "input_tokens": 10, "cached_input_tokens": 4,
        "output_tokens": 2, "actual_usd": pytest.approx(.000004224),
    }]


def test_recovery_refuses_public_state_or_request_fingerprint_drift(tmp_path):
    ledger = _ledger(tmp_path / "usage.sqlite3")
    state = {"observation": "public", "actions": ["look"]}
    ledger.public_state("Trajectory Memory", "test-conductivity:725", 1, "before", state)
    with pytest.raises(RecoveryMismatch, match="public state differs"):
        ledger.public_state("Trajectory Memory", "test-conductivity:725", 1, "before",
                            {"observation": "different", "actions": ["look"]})

    payload = dict(model="deepseek-flash", messages=[{"role": "user", "content": "prompt"}],
                   temperature=0, max_tokens=512)
    first = RequestSession(ledger, "Trajectory Memory", "test-conductivity:725",
                           lambda **_: _reply("ok"), provider_log=lambda _: None)
    first.set_public_state(state)
    first.request("actor", payload)
    drift = RequestSession(ledger, "Trajectory Memory", "test-conductivity:725",
                           lambda **_: pytest.fail("request drift must fail before transport"),
                           provider_log=lambda _: None)
    drift.set_public_state(state)
    payload["max_tokens"] = 256
    with pytest.raises(RecoveryMismatch, match="request fingerprint differs"):
        drift.request("actor", payload)


def test_typed_reasoningbank_capacity_rejection_rolls_back_and_continues():
    class Memory:
        def __init__(self):
            self.wire = "empty"
            self.calls = 0

        def snapshot(self):
            return self.wire

        def restore(self, wire):
            self.wire = wire

        def update(self, *_):
            self.calls += 1
            if self.calls == 1:
                self.wire = "oversized"
                raise ReasoningBankStorageCapacity(262145, 262144)
            self.wire = "committed"
            return {"formation": 1, "storage_added": 1}

    runner = object.__new__(M27ScienceWorldRunner)
    runner.memory = Memory()
    runner.method = "ReasoningBank-Adapted"
    events = []
    runner._journal = events.append
    row = {"memory": {"formation": 0, "storage_added": 0}}

    runner._update_memory({"task_id": "test-conductivity:725"}, None, row)
    assert runner.memory.snapshot() == "empty"
    assert row["memory"]["formation_eligible"] == 1
    assert row["memory"]["formation_rejected"] == 1
    assert row["memory"]["storage_added"] == 0
    assert events[-1]["formation_result"]["attempted_bytes"] == 262145

    runner._update_memory({"task_id": "test-conductivity:726"}, None, row)
    assert runner.memory.snapshot() == "committed"
    assert row["memory"]["storage_added"] == 1
    assert events[-1]["actual_write"] is True


class RecordedWorld:
    def __init__(self, task_id, interrupt):
        self.task_id = task_id
        self.interrupt = interrupt
        self.actions = ["look"]
        self.goal = "Test conductivity of the supplied material."

    def reset(self):
        return "Your task is to: " + self.goal, {"taskDesc": self.goal, "score": 0.0}

    def taskdescription(self):
        return self.goal

    def get_valid_action_object_combinations(self):
        return self.actions

    def step(self, action):
        assert action == "look"
        if self.interrupt:
            self.interrupt = False
            raise KeyboardInterrupt("recorded interruption after settlement")
        return "The material is visible.", 1.0, True, {
            "score": 100.0, "valid": True, "moves": 1,
        }

    def close(self):
        return None


class RecordedWorldFactory:
    def __init__(self, *, interrupt=False):
        self.interrupt = interrupt
        self.interrupted = False

    def __call__(self, task_id, _seed, run_id):
        inject = (self.interrupt and not self.interrupted
                  and "ReasoningBank-Adapted" in run_id)
        self.interrupted |= inject
        return RecordedWorld(task_id, inject)


class RecordedEmbedding:
    def __call__(self, texts):
        return {
            "vectors": [[1.0] * 1024 for _ in texts],
            "input_tokens": len(texts),
            "peak_device_memory_bytes": 0,
        }


def _recorded_transport(**payload):
    first = payload["messages"][0]
    if first["role"] == "user":
        match = re.search(r"\n(A\d+)\t", first["content"])
        assert match is not None
        content = "Thought: recorded\nAction-ID: " + match.group(1)
    elif first["content"] == JUDGE_SYSTEM:
        content = json.dumps({"status": "success", "rationale": "Recorded fixture."})
    else:
        content = json.dumps([{
            "title": "Check the observation",
            "description": "Use public evidence.",
            "content": "Verify the observed result before concluding.",
        }])
    return _reply(content)


def _test_plan():
    return {
        "seed": 0,
        "tasks": [{
            "task_id": "test-conductivity:725",
            "task_name": "test-conductivity",
            "variation_id": 725,
            "split": "test",
        }],
        "limits": {
            "max_steps": 40,
            "max_output_tokens": 512,
            "calls_per_task": 40,
            "calls_per_method": 2000,
            "calls_experiment": 4000,
            "usd_per_task": .5,
            "usd_per_method": 25.0,
            "usd_experiment": 50.0,
            "input_usd_per_million": .3,
            "cached_input_usd_per_million": .006,
            "output_usd_per_million": 1.2,
        },
        "model_id": "deepseek-flash",
        "model_max_output_tokens": 512,
        "input_usd_per_million": .3,
        "output_usd_per_million": 1.2,
        "context_tokens": 1_000_000,
        "memory_injection_tokens": 4000,
        "memory_usd": .02,
        "reasoningbank": {
            "storage_budget_bytes": 262144,
            "embedding_model": "BAAI/bge-m3",
            "judge_model": "deepseek-flash",
            "extractor_model": "deepseek-flash",
            "embedding_provider": "Local Transformers",
        },
    }


def _run_recorded(output, ledger, *, resume, world_factory):
    plan = _test_plan()
    output.mkdir(exist_ok=True)
    ledger.bind_run("recorded-config", resume=resume)
    ledger.verify_resume() if resume else None
    run_arms(plan, output, ledger, resume=resume, config_sha256="recorded-config",
             count_tokens=lambda text: max(1, len(text.split())),
             count_messages=lambda messages: max(1, sum(
                 len(row["content"].split()) for row in messages)),
             backend=RecordedEmbedding(), transport_factory=lambda: _recorded_transport,
             world_factory=world_factory)


def _outcome(path):
    output = {}
    for arm in ("trajectory_memory", "reasoningbank-adapted"):
        row = json.loads((path / "arms" / arm / "results.jsonl")
                         .read_text(encoding="utf-8").splitlines()[-1])
        output[arm] = {
            "task_id": row["task_id"],
            "status": row["status"],
            "official_success": row["official_success"],
            "actor_calls": row["actor_calls"],
            "memory": {key: row["memory"].get(key) for key in (
                "formation_eligible", "formation_rejected", "formation",
                "storage_added", "retrieval", "injection", "injection_tokens",
            )},
            "snapshot": row["snapshot"],
        }
    return output


def test_two_arm_recorded_interruption_recovers_without_duplicate_requests(tmp_path):
    continuous = tmp_path / "continuous"
    continuous_ledger = _ledger(continuous / "usage.sqlite3")
    _run_recorded(continuous, continuous_ledger, resume=False,
                  world_factory=RecordedWorldFactory())

    restarted = tmp_path / "restarted"
    first_ledger = _ledger(restarted / "usage.sqlite3")
    with pytest.raises(KeyboardInterrupt, match="recorded interruption"):
        _run_recorded(restarted, first_ledger, resume=False,
                      world_factory=RecordedWorldFactory(interrupt=True))

    with sqlite3.connect(restarted / "usage.sqlite3") as db:
        assert db.execute("""SELECT count(*) FROM requests
            WHERE arm='ReasoningBank-Adapted' AND task='test-conductivity:725'
            AND role='actor' AND state='settled'""").fetchone() == (1,)
        assert db.execute("""SELECT count(*) FROM response_cache
            WHERE arm='ReasoningBank-Adapted' AND task='test-conductivity:725'""").fetchone() == (1,)

    resumed_ledger = RequestLedger(restarted / "usage.sqlite3",
        total_usd=50.0, arm_usd=25.0, task_usd=.5)
    _run_recorded(restarted, resumed_ledger, resume=True,
                  world_factory=RecordedWorldFactory())
    assert _outcome(restarted) == _outcome(continuous)
    with sqlite3.connect(restarted / "usage.sqlite3") as db:
        roles = db.execute("""SELECT role,count(*) FROM requests
            WHERE state='settled' GROUP BY role ORDER BY role""").fetchall()
    assert roles == [("actor", 2), ("extractor", 1), ("judge", 1)]
