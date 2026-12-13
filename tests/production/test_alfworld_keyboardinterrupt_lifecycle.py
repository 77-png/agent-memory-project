import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from m6_memory_runner import alfworld_gate_ablation_execution_cli as gate_cli
from m6_memory_runner.alfworld_dry_run import (
    RecordedProvider, RecordedWorldFactory, offline_count_tokens,
)
from m6_memory_runner.alfworld_production_runner import (
    ALFWorldEvaluationBinding, ALFWorldProductionRunner, ActorWorldSession,
    HardBudget, InterruptedTask, ProviderUsage, RunnerLimits, TaskAccessPolicy,
    TaskSpec,
)


ROOT = Path(__file__).resolve().parents[2]
PLAN = json.loads((ROOT / "configs/alfworld_csem_gate_ablation_pre_authorization_v1.json")
                  .read_text(encoding="utf-8"))


class DevelopmentOnlyPolicy(TaskAccessPolicy):
    def __init__(self, task_id):
        self.task_id = task_id

    def validate(self, task):
        assert task.task_id == self.task_id


def runner(provider, worlds=None, evaluator=None):
    task = TaskSpec(**PLAN["tasks"][0])
    limits = RunnerLimits(**PLAN["limits"])
    worlds = worlds or RecordedWorldFactory()
    instance = ALFWorldProductionRunner(
        method="CSEM Full", seed=0, world_factory=worlds, provider=provider,
        evaluator_binding=evaluator or ALFWorldEvaluationBinding(simulated=True),
        task_policy=DevelopmentOnlyPolicy(task.task_id), budget=HardBudget(limits),
        count_tokens=offline_count_tokens, model_id="deepseek-flash",
        max_steps=64, max_output_tokens=512, memory_tokens=4000)
    return task, instance, worlds


class SettledInterruptProvider:
    network = True
    supports_usage_callback = True

    def __init__(self):
        self.calls = 0

    def complete(self, **request):
        self.calls += 1
        request["usage_callback"](ProviderUsage(10, 3, 2, 0, 0.1))
        raise KeyboardInterrupt("provider interrupted after usage")


def test_provider_keyboardinterrupt_persists_settled_usage_rolls_back_and_closes():
    provider = SettledInterruptProvider()
    task, instance, worlds = runner(provider)
    before = instance.partitions[task.category].adapter.snapshot_hash()

    with pytest.raises(InterruptedTask) as raised:
        instance.run_task(task)

    result = raised.value.result.to_dict()
    assert result["status"] == "failed"
    assert result["failure_reason"] == "keyboard_interrupt"
    assert result["provenance"]["interrupted"] is True
    assert result["provenance"]["cost_state_may_be_incomplete"] is False
    assert result["memory_operations"]["memory_rollback_verified"] is True
    assert instance.partitions[task.category].adapter.snapshot_hash() == before
    assert len(result["provenance"]["settled_usage"]) == provider.calls == 1
    assert result["provenance"]["world_close_succeeded"] is True
    assert worlds.created[0][1].closed is True
    assert len(instance.results) == 1


class ResetInterruptNative:
    def __init__(self):
        self.closed = False

    def reset(self):
        raise KeyboardInterrupt("reset interrupted")

    def close(self):
        self.closed = True


class ResetInterruptFactory:
    def __init__(self):
        self.sessions = []

    def __call__(self, _task):
        session = ActorWorldSession(ResetInterruptNative())
        self.sessions.append(session)
        return session


class UnsettledInterruptProvider:
    network = True

    def complete(self, **_):
        raise KeyboardInterrupt("provider interrupted before usage")


class CloseFailureNative:
    def __init__(self):
        self.position = 0

    def reset(self):
        return ("Your task is to: put a pillow in arm chair.",
                {"admissible_commands": ["look"], "won": False,
                 "score": 0, "max_score": 1})

    def close(self):
        raise RuntimeError("close failed")


class CloseFailureFactory:
    def __init__(self):
        self.sessions = []

    def __call__(self, _task):
        session = ActorWorldSession(CloseFailureNative())
        self.sessions.append(session)
        return session


def test_reset_keyboardinterrupt_closes_existing_session_and_records_actual_lifecycle():
    worlds = ResetInterruptFactory()
    task, instance, _ = runner(RecordedProvider(), worlds=worlds)
    with pytest.raises(InterruptedTask) as raised:
        instance.run_task(task)
    result = raised.value.result.to_dict()
    assert result["provenance"]["world_close_succeeded"] is True
    assert [row["event"] for row in result["provenance"]["world_lifecycle"]] == [
        "created", "reset_attempted", "close_attempted", "close_succeeded"]
    assert result["memory_operations"]["actor_usage_rows"] == 0


def test_unsettled_provider_interrupt_marks_cost_unknown_and_cleanup_failure_is_not_hidden():
    worlds = CloseFailureFactory()
    task, instance, _ = runner(UnsettledInterruptProvider(), worlds=worlds)
    with pytest.raises(InterruptedTask) as raised:
        instance.run_task(task)
    result = raised.value.result.to_dict()
    assert result["provenance"]["cost_state_may_be_incomplete"] is True
    assert result["api_cost_usd"] is None
    assert result["provenance"]["world_close_succeeded"] is False
    assert result["provenance"]["cleanup_failure"] == {
        "error_type": "RuntimeError", "error": "close failed"}
    assert [row["event"] for row in result["provenance"]["world_lifecycle"]][-2:] == [
        "close_attempted", "close_failed"]


def test_world_factory_interrupt_is_persistable_without_fabricated_close():
    class Factory:
        def __call__(self, _task):
            raise KeyboardInterrupt("factory interrupted")

    task, instance, _ = runner(RecordedProvider(), worlds=Factory())
    with pytest.raises(InterruptedTask) as raised:
        instance.run_task(task)
    result = raised.value.result.to_dict()
    assert result["provenance"]["world_close_succeeded"] is False
    assert result["provenance"]["world_lifecycle"] == []
    assert result["memory_operations"]["memory_rollback_verified"] is True


def test_rollback_handler_failure_is_recorded_without_suppressing_interrupt(monkeypatch):
    task, instance, _ = runner(SettledInterruptProvider())
    partition = instance.partitions[task.category]
    monkeypatch.setattr(partition, "rollback",
                        lambda *_: (_ for _ in ()).throw(RuntimeError("rollback failed")))
    with pytest.raises(InterruptedTask) as raised:
        instance.run_task(task)
    result = raised.value.result.to_dict()
    assert result["failure_reason"] == "keyboard_interrupt"
    assert result["memory_operations"]["memory_rollback_attempted"] is True
    assert result["memory_operations"]["memory_rollback_verified"] is False
    assert result["memory_operations"]["memory_rollback_failure"] == {
        "error_type": "RuntimeError", "error": "rollback failed"}


@pytest.mark.parametrize("stage", ("formation", "evaluation"))
def test_post_actor_keyboardinterrupt_rolls_back_and_preserves_usage(monkeypatch, stage):
    evaluator = ALFWorldEvaluationBinding(simulated=True)
    task, instance, worlds = runner(RecordedProvider(), evaluator=evaluator)
    partition = instance.partitions[task.category]
    before = partition.adapter.snapshot_hash()
    if stage == "formation":
        monkeypatch.setattr(partition.adapter, "update",
                            lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("formation")))
    else:
        monkeypatch.setattr(evaluator, "evaluate_after_update",
                            lambda *_, **__: (_ for _ in ()).throw(KeyboardInterrupt("evaluation")))

    with pytest.raises(InterruptedTask) as raised:
        instance.run_task(task)

    result = raised.value.result.to_dict()
    assert result["failure_reason"] == "keyboard_interrupt"
    assert result["memory_operations"]["memory_rollback_verified"] is True
    assert partition.adapter.snapshot_hash() == before
    assert result["memory_operations"]["actor_usage_rows"] > 0
    assert result["provenance"]["world_close_succeeded"] is True
    assert worlds.created[0][1].closed is True


def test_normal_recorded_execution_is_unchanged():
    task, instance, worlds = runner(RecordedProvider())
    result = instance.run_task(task).to_dict()
    assert result["status"] == "completed"
    assert result["failure_reason"] is None
    assert result["provenance"]["evaluation_simulated"] is True
    assert result["memory_operations"]["formation_added"] >= 0
    assert worlds.created[0][1].closed is True


def test_gate_controller_persists_interrupted_result_once_then_propagates(
        tmp_path, monkeypatch):
    source = dict(PLAN)
    source["result_directory"] = str(tmp_path / "result")
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    manifest = dict(source)
    manifest["authorization"] = {"source_manifest_path": str(source_path)}
    task = SimpleNamespace(task_id="development/task")
    lifecycle = [{"event": "created"}, {"event": "close_attempted"},
                 {"event": "close_succeeded"}]
    result = SimpleNamespace(to_dict=lambda: {
        "status": "failed", "failure_reason": "keyboard_interrupt",
        "provenance": {"cost_state_may_be_incomplete": False,
                       "world_close_succeeded": True},
        "memory_operations": {"memory_rollback_verified": True}})

    class FakeRunner:
        def __init__(self, **_):
            pass

        def run_task(self, _task):
            raise InterruptedTask(result, KeyboardInterrupt("test"))

    fake_worlds = SimpleNamespace(sessions=[SimpleNamespace(lifecycle=lifecycle)])
    monkeypatch.setattr(gate_cli, "TaskAccessPolicy", lambda *_: object())
    monkeypatch.setattr(gate_cli, "validate_authorization", lambda *_: (manifest, {}))
    monkeypatch.setattr(gate_cli, "validate_gate_ablation_plan_before_provider",
                        lambda *_: (task,))
    monkeypatch.setattr(gate_cli, "consume", lambda *_: tmp_path / "consumed.json")
    monkeypatch.setattr(gate_cli, "NativeALFWorldFactory", lambda *_: fake_worlds)
    monkeypatch.setattr(gate_cli, "ALFWorldProductionRunner", FakeRunner)
    monkeypatch.setattr(gate_cli, "GATE_ABLATION_METHODS", ("CSEM Full",))
    args = SimpleNamespace(
        held_out_manifest="held.json", exposure_ledger="ledger.json",
        manifest="authorized.json", authorization_record="record.json",
        manifest_sha256="a" * 64, authorization_id="test-id", cache_root=tmp_path,
        count_tokens=offline_count_tokens)

    with pytest.raises(InterruptedTask):
        gate_cli.execute_authorized(args, provider_factory=lambda _: lambda **__: None)

    output = Path(source["result_directory"])
    assert len((output / "results.jsonl").read_text().splitlines()) == 1
    assert len((output / "world_lifecycle.jsonl").read_text().splitlines()) == 1
    audit = [json.loads(line) for line in (output / "execution_audit.jsonl").read_text().splitlines()]
    assert [row["event"] for row in audit] == [
        "authorization_consumed", "keyboard_interrupt_persisted_no_retry"]

