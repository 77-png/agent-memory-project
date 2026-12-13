"""Current-source ALFWorld lifecycle contract, independent of frozen manifests."""
from __future__ import annotations

import sys
import types
import json
from pathlib import Path

import pytest

from experiments.m6_memory_runner import alfworld_execution_cli
from experiments.m6_memory_runner.alfworld_basic_strategy_runner import ALFWorldBasicStrategyRunner
from experiments.m6_memory_runner.alfworld_dry_run import RecordedWorldFactory, offline_count_tokens
from experiments.m6_memory_runner.alfworld_production_runner import (
    ALFWorldEvaluationBinding, ALFWorldProductionRunner, HardBudget,
    InvalidProviderAction, ProviderUsage, RunnerLimits, TaskAccessPolicy, TaskSpec,
)

ROOT = Path(__file__).resolve().parents[2]


class InvalidProvider:
    network = True
    def complete(self, **request):
        raise InvalidProviderAction(raw_content="Thought: x\nAction: impossible",
            parsed_action="impossible", available_actions=request["available_actions"],
            usage=ProviderUsage(10, 4, 0, 0, 0.01))


def test_openai_transport_explicitly_disables_sdk_retry(monkeypatch):
    captured = {}

    class Completions:
        def create(self, **request):
            return types.SimpleNamespace(model_dump=lambda: {"request": request})

    class OpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only-not-a-real-key")
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    transport = alfworld_execution_cli.openai_transport_factory(
        {"api_base_url": "https://invalid.test"})
    assert captured == {"api_key": "test-only-not-a-real-key",
                        "base_url": "https://invalid.test", "max_retries": 0}
    assert transport(model="x")["request"] == {"model": "x"}


@pytest.mark.parametrize("method", ["No Memory", "Basic Strategy Memory", "CSEM Full"])
def test_current_source_invalid_action_rolls_back_and_persists_contract(method):
    plan = json.loads((ROOT / "configs/alfworld_paid_smoke_pre_authorization_v14.json")
                      .read_text(encoding="utf-8"))
    policy = TaskAccessPolicy(ROOT / "configs/alfworld_held_out_freeze_v1.json",
        ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    limits = RunnerLimits(**plan["limits"])
    worlds = RecordedWorldFactory()
    runner_cls = ALFWorldBasicStrategyRunner if method == "Basic Strategy Memory" else ALFWorldProductionRunner
    runner = runner_cls(method=method, seed=0, world_factory=worlds,
        provider=InvalidProvider(), evaluator_binding=ALFWorldEvaluationBinding(simulated=True),
        task_policy=policy, budget=HardBudget(limits), count_tokens=offline_count_tokens,
        model_id="deepseek-flash", max_steps=20, max_output_tokens=512,
        memory_tokens=4000)
    result = runner.run_task(TaskSpec(**plan["tasks"][0])).to_dict()
    assert result["status"] == "failed"
    assert result["provenance"]["invalid_actions"] == 1
    assert result["provenance"]["memory_rollback_verified"] is True
    assert result["provenance"]["world_close_succeeded"] is True
    assert len(worlds.created) == 1 and worlds.created[0][1].closed
