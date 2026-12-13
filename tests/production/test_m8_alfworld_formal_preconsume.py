import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from csem.schema import SchemaError
from experiments.m6_memory_runner import alfworld_formal_execution_cli as cli
from experiments.m6_memory_runner.alfworld_formal_authorization import validate_authorization
from experiments.m6_memory_runner.alfworld_formal_evaluation import (
    FORMAL_METHODS, FormalTaskAccessPolicy, validate_formal_plan,
)
from experiments.m6_memory_runner.alfworld_production_runner import (
    ALFWorldEvaluationBinding, HardBudget, RunnerLimits,
)
from experiments.m6_memory_runner.alfworld_dry_run import offline_count_tokens


@pytest.fixture
def deny_socket_network(monkeypatch):
    attempts = []

    def denied(name):
        def fail(*args, **kwargs):
            attempts.append(name)
            raise AssertionError("socket operation blocked in pre-consumption test")
        return fail

    for name in ("connect", "connect_ex", "send", "sendto"):
        monkeypatch.setattr(socket.socket, name, denied("socket." + name))
    monkeypatch.setattr(socket, "create_connection", denied("socket.create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", denied("socket.getaddrinfo"))
    return attempts


def _execution_context(tmp_path, monkeypatch, *, evaluator_factory=None):
    policy = FormalTaskAccessPolicy.__new__(FormalTaskAccessPolicy)
    limits = {
        "max_steps": 64, "max_output_tokens": 512, "calls_per_task": 64,
        "calls_per_method": 6400, "calls_experiment": 19200,
        "usd_per_task": 0.05, "usd_per_method": 5.0, "usd_experiment": 15.0,
        "input_usd_per_million": 0.3, "cached_input_usd_per_million": 0.006,
        "output_usd_per_million": 1.2,
    }
    manifest = {
        "result_directory": str(tmp_path / "formal-output"),
        "limits": limits, "cache_revision": "2.1.1",
        "methods": list(FORMAL_METHODS), "seed": 0, "model_id": "deepseek-flash",
        "memory_injection_tokens": 4000,
    }
    args = SimpleNamespace(
        held_out_manifest=tmp_path / "synthetic-freeze-placeholder.json",
        held_out_manifest_sha256="0" * 64, manifest=tmp_path / "synthetic-authorized.json",
        authorization_record=tmp_path / "synthetic-record.json", manifest_sha256="1" * 64,
        authorization_id="synthetic-only", repo_root=tmp_path,
        cache_root=tmp_path / "unused-cache", count_tokens=offline_count_tokens,
    )
    consume_calls = []
    provider_factory_calls = []
    monkeypatch.setattr(cli, "FormalTaskAccessPolicy", lambda *_: policy)
    monkeypatch.setattr(cli, "validate_authorization", lambda *_, **__: (manifest, {}))
    monkeypatch.setattr(cli, "validate_formal_plan", lambda *_, **__: [object()])
    monkeypatch.setattr(cli, "consume", lambda *args: consume_calls.append(args))
    if evaluator_factory is None:
        evaluator_factory = lambda: ALFWorldEvaluationBinding(simulated=True)
    provider_factory = lambda _manifest: provider_factory_calls.append(_manifest)
    return args, manifest, evaluator_factory, provider_factory, provider_factory_calls, consume_calls


def _execute(args, evaluator_factory, provider_factory):
    return cli.execute_authorized(
        args, provider_factory=provider_factory,
        world_factory_builder=lambda *_: (lambda _task: None),
        evaluator_factory=evaluator_factory,
    )


def test_existing_output_directory_fails_before_consumption(
        tmp_path, monkeypatch, deny_socket_network):
    args, manifest, evaluator_factory, provider_factory, provider_calls, consume_calls = (
        _execution_context(tmp_path, monkeypatch))
    Path(manifest["result_directory"]).mkdir()

    with pytest.raises(SchemaError, match="Formal output already exists"):
        _execute(args, evaluator_factory, provider_factory)

    assert consume_calls == []
    assert provider_calls == []
    assert deny_socket_network == []


def test_missing_key_fails_before_consumption_and_releases_output_claim(
        tmp_path, monkeypatch, deny_socket_network):
    args, manifest, evaluator_factory, provider_factory, provider_calls, consume_calls = (
        _execution_context(tmp_path, monkeypatch))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(SchemaError, match="DEEPSEEK_API_KEY missing"):
        _execute(args, evaluator_factory, provider_factory)

    assert consume_calls == []
    assert provider_calls == []
    assert not Path(manifest["result_directory"]).exists()
    assert deny_socket_network == []


def test_invalid_runner_binding_fails_before_consumption_and_releases_claim(
        tmp_path, monkeypatch, deny_socket_network):
    args, manifest, _, provider_factory, provider_calls, consume_calls = (
        _execution_context(tmp_path, monkeypatch, evaluator_factory=lambda: object()))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-presence-only")

    with pytest.raises(SchemaError, match="Invalid formal evaluator binding"):
        _execute(args, lambda: object(), provider_factory)

    assert consume_calls == []
    assert provider_calls == []
    assert not Path(manifest["result_directory"]).exists()
    assert deny_socket_network == []


def test_all_three_runner_bindings_preflight_without_provider_or_network(
        tmp_path, monkeypatch, deny_socket_network):
    _, manifest, _, _, _, _ = _execution_context(tmp_path, monkeypatch)
    policy = FormalTaskAccessPolicy.__new__(FormalTaskAccessPolicy)
    budget = HardBudget(RunnerLimits(**manifest["limits"]))
    evaluators = [ALFWorldEvaluationBinding(simulated=True) for _ in FORMAL_METHODS]

    cli._validate_runner_bindings(
        manifest=manifest, worlds=lambda _task: None, policy=policy, budget=budget,
        count_tokens=offline_count_tokens, evaluators=evaluators,
    )

    assert deny_socket_network == []


def test_manifest_hash_mismatch_fails_before_consumption(
        tmp_path, monkeypatch, deny_socket_network):
    args, manifest, evaluator_factory, provider_factory, provider_calls, consume_calls = (
        _execution_context(tmp_path, monkeypatch))
    args.manifest = tmp_path / "not-a-manifest.txt"
    args.manifest.write_text("synthetic hash mismatch", encoding="utf-8")
    monkeypatch.setattr(cli, "validate_authorization", validate_authorization)

    with pytest.raises(SchemaError, match="Authorized Manifest hash mismatch"):
        _execute(args, evaluator_factory, provider_factory)

    assert consume_calls == []
    assert provider_calls == []
    assert not Path(manifest["result_directory"]).exists()
    assert deny_socket_network == []


def test_source_hash_mismatch_fails_before_consumption(
        tmp_path, monkeypatch, deny_socket_network):
    args, manifest, evaluator_factory, provider_factory, provider_calls, consume_calls = (
        _execution_context(tmp_path, monkeypatch))
    policy = cli.FormalTaskAccessPolicy()
    policy.manifest_sha256 = "synthetic-freeze"
    tasks = [
        SimpleNamespace(task_id=f"synthetic-{index}", category=(
            "alf_placement" if index < 50 else "alf_state_transform"))
        for index in range(100)
    ]
    policy.tasks = lambda: tasks
    source = tmp_path / "synthetic-source.txt"
    source.write_text("source hash mismatch", encoding="utf-8")
    manifest.update({
        "automatic_retries": False,
        "protocol": "sequential_online_prequential_predict_update_evaluate",
        "memory_initialization": "independent_empty_store_per_method",
        "held_out_manifest": {"sha256": policy.manifest_sha256},
        "task_order": [task.task_id for task in tasks],
        "source_hashes": {source.name: "0" * 64},
    })
    monkeypatch.setattr(cli, "validate_formal_plan", validate_formal_plan)

    with pytest.raises(SchemaError, match="Formal source mismatch"):
        _execute(args, evaluator_factory, provider_factory)

    assert consume_calls == []
    assert provider_calls == []
    assert not Path(manifest["result_directory"]).exists()
    assert deny_socket_network == []


def test_successful_preflight_constructs_provider_before_consuming_once(
        tmp_path, monkeypatch, deny_socket_network):
    args, manifest, evaluator_factory, _, provider_calls, consume_calls = (
        _execution_context(tmp_path, monkeypatch))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-presence-only")
    events = []
    monkeypatch.setattr(cli, "consume", lambda *args: (
        consume_calls.append(args), events.append("consume"), "synthetic-marker")[-1])
    monkeypatch.setattr(cli, "_append", lambda path, row: events.append(row["event"]))
    monkeypatch.setattr(cli, "DeepSeekActorProvider", lambda transport: transport)

    class SyntheticWorlds:
        sessions = ()

        def __call__(self, task):
            raise AssertionError("No task execution in preflight test")

    class SyntheticProvider:
        def complete(self, **request):
            raise AssertionError("No actor request in preflight test")

    def provider_factory(config):
        assert not consume_calls
        provider_calls.append(config)
        events.append("injected-provider")
        return SyntheticProvider()

    output = cli.execute_authorized(
        args, provider_factory=provider_factory,
        world_factory_builder=lambda *_: SyntheticWorlds(),
        evaluator_factory=evaluator_factory, task_limit=0,
    )

    assert output == Path(manifest["result_directory"])
    assert len(consume_calls) == 1
    assert len(provider_calls) == 1
    assert events == ["injected-provider", "consume", "authorization_consumed", "completed"]
    assert deny_socket_network == []


def test_probe_and_execution_use_the_same_manifest_limits(
        tmp_path, monkeypatch, deny_socket_network):
    args, manifest, evaluator_factory, _, _, _ = _execution_context(tmp_path, monkeypatch)
    manifest["limits"]["max_steps"] = 7
    manifest["limits"]["max_output_tokens"] = 123
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-only")
    seen = []
    for cls in (cli.ALFWorldProductionRunner, cli.ALFWorldBasicStrategyRunner):
        original = cls.__init__

        def capture(instance, *args, _original=original, **kwargs):
            _original(instance, *args, **kwargs)
            seen.append((instance.method, isinstance(kwargs["provider"], cli._BindingProbeProvider),
                         instance.max_steps, instance.max_output_tokens))

        monkeypatch.setattr(cls, "__init__", capture)

    class SyntheticWorlds:
        sessions = ()

        def __call__(self, task):
            raise AssertionError("No task execution in preflight test")

    cli.execute_authorized(
        args, provider_factory=lambda _: (lambda **_: None),
        world_factory_builder=lambda *_: SyntheticWorlds(),
        evaluator_factory=evaluator_factory, task_limit=0,
    )
    assert len(seen) == 6
    assert all((steps, tokens) == (7, 123) for _, _, steps, tokens in seen)
    assert [method for method, probe, _, _ in seen if probe] == list(FORMAL_METHODS)
    assert [method for method, probe, _, _ in seen if not probe] == list(FORMAL_METHODS)
    assert deny_socket_network == []


def test_validate_only_does_not_consume_or_construct_provider(
        tmp_path, monkeypatch, capsys, deny_socket_network):
    manifest_path = tmp_path / "synthetic-preauthorization.json"
    manifest_path.write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    consume_calls = []
    provider_constructions = []
    policy = object()
    monkeypatch.setattr(cli, "FormalTaskAccessPolicy", lambda *_: policy)
    monkeypatch.setattr(cli, "validate_formal_plan", lambda *_: [])
    monkeypatch.setattr(cli, "consume", lambda *args: consume_calls.append(args))
    monkeypatch.setattr(cli, "DeepSeekActorProvider",
                        lambda *args: provider_constructions.append(args))

    result = cli.main([
        "--mode", "validate-only", "--manifest", str(manifest_path),
        "--held-out-manifest", str(tmp_path / "synthetic-freeze-placeholder.json"),
        "--held-out-manifest-sha256", "0" * 64, "--repo-root", str(tmp_path),
    ])

    assert result == 0
    assert json.loads(capsys.readouterr().out) == {
        "status": "PASS", "provider_constructed": False, "authorization_consumed": False,
    }
    assert consume_calls == []
    assert provider_constructions == []
    assert deny_socket_network == []
