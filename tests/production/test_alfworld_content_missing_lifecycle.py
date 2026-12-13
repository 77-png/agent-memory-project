import json
from pathlib import Path

import pytest

import m6_memory_runner.alfworld_deepseek as deepseek_module
from m6_memory_runner.alfworld_deepseek import DeepSeekActorProvider
from m6_memory_runner.alfworld_dry_run import RecordedWorldFactory, offline_count_tokens
from m6_memory_runner.alfworld_production_runner import (
    ALFWorldEvaluationBinding, ALFWorldProductionRunner, HardBudget,
    ProviderUsage, RunnerLimits, TaskAccessPolicy, TaskSpec,
)


ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "configs/alfworld_csem_gate_ablation_pre_authorization_v1.json"


class DevelopmentOnlyPolicy(TaskAccessPolicy):
    def __init__(self, task_id):
        self.task_id = task_id

    def validate(self, task):
        assert task.task_id == self.task_id


def _response(content):
    return {
        "choices": [{"finish_reason": "stop", "message": {
            "content": content, "tool_calls": None, "reasoning_content": None}}],
        "usage": {"prompt_tokens": 10, "prompt_cache_hit_tokens": 2,
                  "prompt_cache_miss_tokens": 8, "completion_tokens": 4,
                  "completion_tokens_details": {"reasoning_tokens": 0},
                  "total_tokens": 14},
    }


@pytest.mark.parametrize("method", ("CSEM Full", "CSEM without Compatibility Gate"))
def test_content_missing_settles_once_rolls_back_and_records_world_close(monkeypatch, method):
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    task = TaskSpec(**plan["tasks"][0])
    persisted = []
    provider = DeepSeekActorProvider(lambda **_: _response(None))
    limits = RunnerLimits(**plan["limits"])
    budget = HardBudget(limits)
    budget.settlement_sink = lambda row: persisted.append(dict(row))
    parse_content = deepseek_module._message

    def assert_usage_persisted_before_content(response):
        assert len(persisted) == len(budget.rows) == 1
        return parse_content(response)

    monkeypatch.setattr(deepseek_module, "_message", assert_usage_persisted_before_content)
    worlds = RecordedWorldFactory()
    runner = ALFWorldProductionRunner(
        method=method, seed=0, world_factory=worlds, provider=provider,
        evaluator_binding=ALFWorldEvaluationBinding(simulated=True),
        task_policy=DevelopmentOnlyPolicy(task.task_id), budget=budget,
        count_tokens=offline_count_tokens, model_id="deepseek-flash",
        max_steps=64, max_output_tokens=512, memory_tokens=4000)

    result = runner.run_task(task).to_dict()

    assert result["status"] == "failed"
    assert result["failure_reason"] == "provider_content_missing"
    assert result["provenance"]["failure_class"] == "model_output_failure"
    assert result["provenance"]["cost_state_may_be_incomplete"] is False
    assert result["memory_operations"]["memory_rollback_verified"] is True
    assert result["provenance"]["world_close_succeeded"] is True
    assert [row["event"] for row in result["provenance"]["world_lifecycle"]][-2:] == [
        "close_attempted", "close_succeeded"]
    assert len(persisted) == len(budget.rows) == 1
    assert result["input_tokens"] == 10 and result["output_tokens"] == 4
    assert result["api_cost_usd"] == budget.rows[0]["actual_usd"]
    with pytest.raises(Exception, match="already settled"):
        budget.settle(
            {key: value for key, value in budget.rows[0].items()
             if key in {"request_id", "task_id", "method", "input_tokens",
                        "reserved_usd", "checks"}},
            ProviderUsage(10, 4, 2, 0, 0.0))
