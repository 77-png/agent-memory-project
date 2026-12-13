import json

import pytest

from m6_memory_runner.metering import BudgetLedger
from m6_memory_runner.reasoningbank_glue import RB_METHOD, bind_embodied_reasoningbank_factory
from tests.production import test_alfworld_invalid_action_e2e as alf
from tests.production import test_scienceworld_production_chain as sw
from tests.production.test_trajectory_memory import deny_network


def factory(mode="valid", binder=bind_embodied_reasoningbank_factory):
    requests = []

    def transport(**kwargs):
        text = json.dumps(kwargs["messages"])
        assert "hidden-never-returned" not in text
        assert '"official_success"' not in text
        requests.append(kwargs)
        judge = kwargs["temperature"] == 0
        content = ('{"status":"success","rationale":"public feedback"}' if judge else
                   '[{"title":"Proceed","description":"Public goal","content":"Use the observed action."}]')
        response = {"choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20}}
        if len(requests) == 3:
            if mode == "missing_usage":
                del response["usage"]
            if mode == "invalid_output":
                response["choices"] = []
        return response

    manifest = dict(model_id="deepseek-flash", model_max_output_tokens=512,
                    input_usd_per_million=.30, output_usd_per_million=1.20,
                    memory_injection_tokens=4000, memory_usd=.01,
                    reasoningbank=dict(embedding_provider="Local Transformers",
                        judge_model="deepseek-flash", extractor_model="deepseek-flash",
                        embedding_model="BAAI/bge-m3", storage_budget_bytes=262144))

    def backend(texts):
        return dict(vectors=[[1.0] + [0.0] * 1023], input_tokens=10,
                    peak_device_memory_bytes=0)

    return binder(
        manifest, chat_transport=transport, count_messages=lambda messages: 400,
        count_text=lambda text: len(text.split()), ledger=BudgetLedger(.03, .10, .42),
        local_embedding_backend=backend), requests


@pytest.mark.parametrize("mode", ["valid", "invalid_output", "missing_usage"])
def test_scienceworld_reasoningbank(mode):
    from experiments.m6_memory_runner.reasoningbank_glue import (
        bind_embodied_reasoningbank_factory as bind_scienceworld,
    )

    make, calls = factory(mode, bind_scienceworld)
    memory = make("scienceworld")
    runner = sw.ScienceWorldProductionRunner(
        method=RB_METHOD, adapter_factory=sw.adapter, provider=sw.Provider(),
        memory=memory, budget=sw.HardBudget(sw.limits()))
    first, second = [runner.run_task(task) for task in sw.TASKS[:2]]
    assert first["world_close"] and second["world_close"]
    assert first["memory"]["storage_added"] == 1
    assert second["memory"]["injection"] == 1
    usage = first["memory_provider_events"]
    assert {x["role"] for x in usage if x["actual_usd"] > 0} == {"Judge", "Extractor"}
    if mode != "valid":
        assert second["snapshot"] == first["snapshot"]
        assert len(calls) == 3
    if mode == "missing_usage":
        assert second["usage_uncertain"] and second["halt_experiment"]
        with pytest.raises(RuntimeError, match="unknown usage"):
            runner.run_task(sw.TASKS[2])
    else:
        assert second["status"] == "completed"
        assert not second["usage_uncertain"]


@pytest.mark.parametrize("mode", ["valid", "missing_usage"])
def test_alfworld_reasoningbank(mode):
    from m6_memory_runner.alfworld_dry_run import RecordedProvider

    make, calls = factory(mode)
    plan = json.loads(alf.SOURCE.read_text(encoding="utf-8"))
    limits = alf.RunnerLimits(**plan["limits"])
    worlds = alf.RecordedWorldFactory()
    runner = alf.ALFWorldProductionRunner(
        method=RB_METHOD, seed=0, world_factory=worlds, provider=RecordedProvider(),
        evaluator_binding=alf.ALFWorldEvaluationBinding(simulated=True),
        task_policy=alf.TaskAccessPolicy(alf.HELD, alf.LEDGER),
        budget=alf.HardBudget(limits), count_tokens=alf.offline_count_tokens,
        model_id="recorded", max_steps=limits.max_steps,
        max_output_tokens=limits.max_output_tokens, reasoningbank_factory=make)
    tasks = [task for task in plan["tasks"] if task["category"] == plan["tasks"][0]["category"]]
    first, second = [runner.run_task(alf.TaskSpec(**task)).to_dict() for task in tasks[:2]]
    assert first["status"] == "completed", first
    assert first["memory_operations"]["formation_added"] == 1
    if mode == "valid":
        assert second["status"] == "completed", second
        assert second["memory_operations"]["injection_count"] == 1
        assert len(calls) == 4
    else:
        assert second["provenance"]["cost_state_may_be_incomplete"]
        assert second["memory_operations"]["memory_rollback_verified"]
        with pytest.raises(RuntimeError, match="unknown usage"):
            runner.run_task(alf.TaskSpec(**tasks[0]))
    assert all(world.closed for _, world in worlds.created)


def test_shared_global_budget_blocks_actor_after_memory_spend():
    from m6_memory_runner.metering import Usage

    limits = alf.RunnerLimits(
        64, 512, 64, 384, 1152, .05, .30, .90, .30, .006, 1.20)
    budget = alf.HardBudget(limits)
    ledger = BudgetLedger(.05, .30, .001)
    budget.bind_shared_ledger(ledger)
    ledger.record(Usage("judge", "source", RB_METHOD, usd=.0005))
    with pytest.raises(ValueError, match="Experiment USD reservation exceeded"):
        budget.reserve("target", "No Memory", 20)
    assert not budget.rows


def test_actor_spend_is_visible_to_extractor_reservation():
    limits = alf.RunnerLimits(
        64, 512, 64, 384, 1152, .05, .30, .90, .30, .006, 1.20)
    budget = alf.HardBudget(limits)
    ledger = BudgetLedger(.05, .30, .001)
    budget.bind_shared_ledger(ledger)
    request = budget.reserve("source", RB_METHOD, 20)
    from m6_memory_runner.alfworld_production_runner import ProviderUsage
    budget.settle(request, ProviderUsage(20, 512, 0, 0, 0.0))
    with pytest.raises(ValueError, match="Experiment USD reservation exceeded"):
        ledger.reserve("source", RB_METHOD, .0005)
