import hashlib
import json
import socket

import pytest

from baselines.trajectory_memory import METHOD, TrajectoryMemory
from experiments.m6_memory_runner.metering import BudgetLedger
from experiments.m6_memory_runner.production_glue import ProductionMemoryHook
from tests.csem.test_trajectory import envelope
from tests.production import test_scienceworld_production_chain as sw


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Unexpected network request")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def test_appworld_hook_privacy_budget_and_restore():
    hook = ProductionMemoryHook("appworld", METHOD, len, BudgetLedger(0., 0., 0.))
    empty = hook.adapter.snapshot()
    legacy = envelope()
    episode = legacy["episode"]
    episode["trajectory"][0]["code"] = "apis.spotify.follow_artist(private_argument)"
    record = {key: episode[key] for key in ("instruction", "trajectory", "termination")}
    legacy["audit"]["record_sha256"] = hashlib.sha256(
        json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert hook.retrieve_audited(episode["instruction"])[0] == ""
    formation, _ = hook.update_actor_view(legacy, "appworld", "historical")
    assert formation["added"] == 1
    context, audit = hook.retrieve_audited(episode["instruction"])
    assert audit["embedding_operations"] == audit["accepted"] == 1
    assert "apis.spotify.follow_artist" in context
    assert "private_argument" not in context and "not evidence" not in context
    hook.adapter.memory_tokens = 1
    assert hook.retrieve_audited(episode["instruction"])[0] == ""
    hook.adapter.restore(empty)
    assert hook.adapter.snapshot() == empty


def test_scienceworld_runner_online_update_and_close():
    memory = TrajectoryMemory("scienceworld", len, 4000)
    runner = sw.ScienceWorldProductionRunner(
        method=METHOD, adapter_factory=sw.adapter, provider=sw.Provider(),
        memory=memory, budget=sw.HardBudget(sw.limits()))
    first, second = [runner.run_task(task) for task in sw.TASKS[:2]]
    assert first["world_close"] and second["world_close"]
    assert first["memory"]["storage_added"] == 1
    assert second["memory"]["injection"] == 1
    assert second["memory"]["embedding_operations"] == 1
    assert not TrajectoryMemory("other", len, 4000).rows


def test_scienceworld_capacity_does_not_commit():
    memory = TrajectoryMemory("scienceworld", len, 4000, capacity_bytes=150)
    before = memory.snapshot()
    runner = sw.ScienceWorldProductionRunner(
        method=METHOD, adapter_factory=sw.adapter, provider=sw.Provider(),
        memory=memory, budget=sw.HardBudget(sw.limits()))
    result = runner.run_task(sw.TASKS[0])
    assert result["world_close"] and result["memory"]["storage_added"] == 0
    assert memory.snapshot() == before


def test_alfworld_runner_online_update_and_close():
    from tests.production import test_alfworld_invalid_action_e2e as alf
    from m6_memory_runner.alfworld_dry_run import RecordedProvider

    plan = json.loads(alf.SOURCE.read_text(encoding="utf-8"))
    limits = alf.RunnerLimits(**plan["limits"])
    worlds = alf.RecordedWorldFactory()
    runner = alf.ALFWorldProductionRunner(
        method=METHOD, seed=0, world_factory=worlds, provider=RecordedProvider(),
        evaluator_binding=alf.ALFWorldEvaluationBinding(simulated=True),
        task_policy=alf.TaskAccessPolicy(alf.HELD, alf.LEDGER),
        budget=alf.HardBudget(limits), count_tokens=alf.offline_count_tokens,
        model_id="recorded", max_steps=limits.max_steps,
        max_output_tokens=limits.max_output_tokens)
    tasks = [task for task in plan["tasks"] if task["category"] == plan["tasks"][0]["category"]]
    first, second = [runner.run_task(alf.TaskSpec(**task)).to_dict() for task in tasks[:2]]
    assert first["memory_operations"].get("formation_added") == 1, json.dumps(first["provenance"])
    assert second["memory_operations"]["injection_count"] == 1
    assert second["provenance"]["role_accounting"]["embedding"]["operations"] == 2
    assert all(world.closed for _, world in worlds.created)




