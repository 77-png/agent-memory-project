import json
from pathlib import Path

from m6_memory_runner.alfworld_dry_run import RecordedWorldFactory, offline_count_tokens
from m6_memory_runner.alfworld_production_runner import (
    ALFWorldEvaluationBinding, ALFWorldProductionRunner, HardBudget,
    InvalidProviderAction, ProviderUsage, RunnerLimits, TaskAccessPolicy, TaskSpec,
)


ROOT = Path(__file__).resolve().parents[2]


class PaidInvalidProvider:
    network = True
    def __init__(self):
        self.calls = 0
    def complete(self, **request):
        self.calls += 1
        raise InvalidProviderAction(raw_content="Thought: x\nAction: impossible action",
            parsed_action="impossible action", available_actions=request["available_actions"],
            usage=ProviderUsage(10, 4, 0, 0, 0.02))


def test_paid_invalid_action_becomes_accounted_task_failure_and_world_closes():
    plan = json.loads((ROOT / "configs/alfworld_paid_smoke_pre_authorization_v14.json")
                      .read_text(encoding="utf-8"))
    policy = TaskAccessPolicy(ROOT / "configs/alfworld_held_out_freeze_v1.json",
        ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    task = TaskSpec(**plan["tasks"][0])
    limits = RunnerLimits(**plan["limits"])
    budget = HardBudget(limits)
    worlds = RecordedWorldFactory()
    provider = PaidInvalidProvider()
    runner = ALFWorldProductionRunner(method="No Memory", seed=0,
        world_factory=worlds, provider=provider,
        evaluator_binding=ALFWorldEvaluationBinding(simulated=True), task_policy=policy,
        budget=budget, count_tokens=offline_count_tokens, model_id="deepseek-flash",
        max_steps=20, max_output_tokens=512, memory_tokens=4000)
    result = runner.run_task(task).to_dict()
    assert result["status"] == "failed"
    assert result["failure_reason"] == "provider_action_not_admissible"
    assert result["provenance"]["invalid_actions"] == 1
    diagnostic = result["provenance"]["invalid_action_diagnostic"]
    assert diagnostic["step"] == 1 and diagnostic["parsed_action"] == "impossible action"
    assert len(budget.rows) == provider.calls == 1
    assert budget.rows[0]["output_tokens"] == 4
    assert len(worlds.created) == 1 and worlds.created[0][1].closed
    assert result["official_success"] is None
