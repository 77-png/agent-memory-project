import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from csem.schema import SchemaError
from experiments.m6_memory_runner import alfworld_formal_execution_cli as cli
from experiments.m6_memory_runner.alfworld_dry_run import (
    RecordedNativeWorld, offline_count_tokens,
)
from experiments.m6_memory_runner.alfworld_formal_authorization import (
    generate_authorization, validate_authorization,
)
from experiments.m6_memory_runner.alfworld_authorization import consume
from experiments.m6_memory_runner.alfworld_formal_evaluation import (
    FORMAL_METHODS, FormalTaskAccessPolicy,
)
from experiments.m6_memory_runner.alfworld_native_binding import NativeALFWorldFactory
from experiments.m6_memory_runner.alfworld_production_runner import (
    ALFWorldEvaluationBinding, ALFWorldProductionRunner, ActorWorldSession,
    HardBudget, RunnerLimits, TaskAccessPolicy, TaskSpec,
)


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "configs" / "m8_alfworld_formal_main_pre_authorization_v4.json"
V2_PLAN = ROOT / "configs" / "m8_alfworld_formal_main_pre_authorization_v2.json"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return _sha(path)


def _test_contract(tmp_path):
    rows = []
    for i in range(100):
        state = i >= 50
        family = "pick_clean_then_place_in_recep" if state else "pick_and_place_simple"
        rows.append({
            "canonical_id": f"valid_seen/{family}-Apple-None-Box-{i}/trial_synthetic/game.tw-pddl",
            "split": "valid_seen", "task_family": family,
            "category": "alf_state_transform" if state else "alf_placement",
            "gamefile_sha256": "1" * 64, "trajectory_sha256": "2" * 64,
            "initial_state_sha256": "3" * 64, "seed": 0,
        })
    frozen = {"status": "FROZEN_NOT_AUTHORIZED", "real_execution_authorized": False,
              "task_count": 100, "task_order": [row["canonical_id"] for row in rows],
              "tasks": rows}
    held = tmp_path / "synthetic_freeze.json"
    held_sha = _write(held, frozen)
    policy = FormalTaskAccessPolicy(held, held_sha)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    plan["held_out_manifest"] = {"path": str(held), "sha256": held_sha}
    plan["task_order"] = frozen["task_order"]
    plan["result_directory"] = str(tmp_path / "results")
    plan["source_hashes"] = {
        path: _sha(ROOT / path) for path in plan["source_hashes"]
    }
    source = tmp_path / "test_pre_authorization.json"
    source_sha = _write(source, plan)
    authorized = tmp_path / "test_authorized.json"
    record = tmp_path / "test_record.json"
    grant = generate_authorization(
        source_path=source, expected_source_sha256=source_sha, policy=policy,
        manifest_path=authorized, record_path=record, diff_path=tmp_path / "test_diff.json",
        authorized_at="TEST", authorization_source="TEST ONLY - ZERO NETWORK",
        repo_root=ROOT,
    )
    args = SimpleNamespace(
        held_out_manifest=held, held_out_manifest_sha256=held_sha,
        manifest=authorized, authorization_record=record,
        manifest_sha256=grant["manifest_sha256"], authorization_id=grant["authorization_id"],
        repo_root=ROOT, cache_root=tmp_path / "unused_cache", count_tokens=offline_count_tokens,
    )
    validate_authorization(authorized, record, args.manifest_sha256, args.authorization_id,
                           policy, ROOT)
    return args, policy


class SyntheticWorldFactory:
    def __init__(self):
        self.sessions = []

    def __call__(self, task):
        assert task.task_id.endswith("/trial_synthetic/game.tw-pddl")
        world = RecordedNativeWorld("put an apple in box.", ("take apple from table",))
        session = ActorWorldSession(world)
        self.sessions.append(session)
        return session


def _response(action, include_usage=True):
    response = {
        "id": "test-response", "object": "chat.completion", "created": 1,
        "model": "deepseek-flash",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": f"Thought: test\nAction: {action}"}}],
    }
    if include_usage:
        response["usage"] = {
            "prompt_tokens": 10, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 10,
            "completion_tokens": 3, "total_tokens": 13,
        }
    return response


def _run_cli(tmp_path, monkeypatch, mode):
    args, policy = _test_contract(tmp_path)
    attempts, options = [], []
    claims = []
    original_claim = cli._exclusive_directory

    def claim(path):
        claims.append(path)
        return original_claim(path)

    monkeypatch.setattr(cli, "_exclusive_directory", claim)
    worlds = SyntheticWorldFactory()
    real_openai = openai.OpenAI
    runners = []
    probes = []
    for cls in (cli.ALFWorldProductionRunner, cli.ALFWorldBasicStrategyRunner):
        original_init = cls.__init__

        def capture(instance, *positional, _original=original_init, **kwargs):
            _original(instance, *positional, **kwargs)
            entry = (instance, {
                category: partition.adapter.snapshot()
                for category, partition in instance.partitions.items()
            })
            (probes if isinstance(kwargs["provider"], cli._BindingProbeProvider)
             else runners).append(entry)

        monkeypatch.setattr(cls, "__init__", capture)

    def handle(request):
        attempts.append(json.loads(request.content))
        if mode == "timeout":
            raise httpx.ReadTimeout("fixture timeout", request=request)
        if mode in {"http_429", "http_500"}:
            status = 429 if mode == "http_429" else 500
            return httpx.Response(status, json={"error": {"message": "fixture"}}, request=request)
        action = "invalid action" if mode == "invalid" else "take apple from table"
        response = _response(action, mode != "missing_usage")
        if mode == "missing_content":
            response["choices"][0]["message"]["content"] = None
        return httpx.Response(200, json=response, request=request)

    http_client = httpx.Client(transport=httpx.MockTransport(handle))

    def client_factory(**kwargs):
        assert not Path(str(args.authorization_record) + ".consumed.json").exists()
        assert not attempts
        options.append(dict(kwargs))
        return real_openai(**kwargs, http_client=http_client)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    monkeypatch.setattr(openai, "OpenAI", client_factory)
    try:
        if mode in {"missing_usage", "http_429", "http_500", "timeout"}:
            with pytest.raises(RuntimeError, match="unknown Provider usage"):
                cli.execute_authorized(args, world_factory_builder=lambda *_: worlds,
                                       evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
                                       task_limit=1)
        else:
            cli.execute_authorized(args, world_factory_builder=lambda *_: worlds,
                                   evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
                                   task_limit=1)
    finally:
        http_client.close()
    assert tuple(runner.method for runner, _ in probes) == FORMAL_METHODS
    for actual, _ in runners:
        probe = next(runner for runner, _ in probes if runner.method == actual.method)
        assert (probe.max_steps, probe.max_output_tokens) == (
            actual.max_steps, actual.max_output_tokens)
    assert claims == [str(tmp_path / "results")]
    return args, policy, worlds, attempts, options, runners


@pytest.mark.parametrize("mode", ["success", "invalid", "missing_content", "missing_usage",
                                  "http_429", "http_500", "timeout"])
def test_formal_cli_zero_network_lifecycle(tmp_path, monkeypatch, mode):
    args, policy, worlds, attempts, options, runners = _run_cli(tmp_path, monkeypatch, mode)
    output = tmp_path / "results"
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    lifecycle = [json.loads(line) for line in (output / "world_lifecycle.jsonl").read_text().splitlines()]
    audit = [json.loads(line) for line in (output / "execution_audit.jsonl").read_text().splitlines()]
    assert Path(str(args.authorization_record) + ".consumed.json").is_file()
    with pytest.raises(FileExistsError):
        consume(args.authorization_record, args.authorization_id, args.manifest_sha256)
    assert options[0]["max_retries"] == 0
    expected_count = 1 if mode in {"missing_usage", "http_429", "http_500", "timeout"} else 3
    assert len(attempts) == len(rows) == len(lifecycle) == len(worlds.sessions) == expected_count
    assert all(session.closed for session in worlds.sessions)
    assert all(events[-1]["event"] == "close_succeeded" for events in lifecycle)
    assert all(request["model"] == "deepseek-flash" and request["max_tokens"] == 512
               for request in attempts)
    assert all("take apple from table" in request["messages"][0]["content"] for request in attempts)
    assert audit[0]["event"] == "authorization_consumed"
    assert audit[-1]["event"] == ("failed_no_retry" if expected_count == 1 else "completed")
    if expected_count == 3:
        assert tuple(row["method"] for row in rows) == FORMAL_METHODS
        assert tuple(runner.method for runner, _ in runners) == FORMAL_METHODS
        assert len({id(runner.partitions["alf_placement"].adapter)
                    for runner, _ in runners}) == 3
        assert len({runner.owner for runner, _ in runners}) == 3
        settlements = [json.loads(line) for line in (output / "usage_settlements.jsonl").read_text().splitlines()]
        assert len(settlements) == 3
        assert all(item["actual_usd"] <= item["reserved_usd"] for item in settlements)
        if mode == "success":
            assert all(row["status"] == "completed" for row in rows)
            assert all(row["provenance"]["evaluation_phase"] == "after_memory_update" for row in rows)
            assert all(row["memory_operations"]["retrieval_count"] == 0 for row in rows)
        else:
            expected_reason = ("provider_content_missing" if mode == "missing_content"
                               else "provider_action_not_admissible")
            assert all(row["failure_reason"] == expected_reason for row in rows)
            assert all(row["memory_operations"]["memory_rollback_verified"] for row in rows)
            assert all(runner.partitions["alf_placement"].adapter.snapshot() == initial["alf_placement"]
                       for runner, initial in runners)
    else:
        assert rows[0]["provenance"]["cost_state_may_be_incomplete"] is True
        assert rows[0]["api_cost_usd"] is None
        assert rows[0]["memory_operations"]["memory_rollback_verified"] is True
        assert not (output / "usage_settlements.jsonl").exists()


def test_formal_policy_rejects_nonformal_and_development_policy_rejects_formal(tmp_path):
    args, policy = _test_contract(tmp_path)
    formal_task = policy.tasks()[0]
    assert isinstance(policy, TaskAccessPolicy)
    assert isinstance(formal_task, TaskSpec)
    with pytest.raises(SchemaError):
        policy.validate(TaskSpec(task_id="train/example", split="train",
                                 task_family=formal_task.task_family, category=formal_task.category,
                                 gamefile_sha256="1" * 64, trajectory_sha256="2" * 64,
                                 initial_state_sha256="3" * 64, seed=0))
    task_policy = TaskAccessPolicy.__new__(TaskAccessPolicy)
    task_policy.held_out_ids = frozenset([formal_task.task_id])
    task_policy.ledger = {}
    with pytest.raises(SchemaError):
        task_policy.validate(formal_task)


def test_original_compound_binding_rejects_non_policy(tmp_path):
    args, policy = _test_contract(tmp_path)
    limits = RunnerLimits(**json.loads(PLAN.read_text())["limits"])
    kwargs = dict(method="No Memory", seed=0, world_factory=SyntheticWorldFactory(),
                  provider=SimpleNamespace(complete=lambda **_: None),
                  evaluator_binding=ALFWorldEvaluationBinding(simulated=True),
                  task_policy=policy, budget=HardBudget(limits), count_tokens=offline_count_tokens,
                  model_id="deepseek-flash", max_steps=64)
    assert ALFWorldProductionRunner(**kwargs).task_policy is policy
    for key in ("evaluator_binding", "task_policy", "budget"):
        bad = {**kwargs, key: object()}
        with pytest.raises(SchemaError, match="Invalid runner bindings"):
            ALFWorldProductionRunner(**bad)


def test_native_factory_constructs_without_opening_a_world(tmp_path):
    worlds = NativeALFWorldFactory(tmp_path, 64, "2.1.1")
    assert callable(worlds)
    assert worlds.sessions == []


def test_hash_verified_v2_policy_reproduces_runner_binding_failure(tmp_path):
    args, current_policy = _test_contract(tmp_path)
    path = ROOT / "experiments" / "m6_memory_runner" / "alfworld_formal_evaluation.py"
    source = path.read_bytes()
    substitutions = (
        (b", TaskAccessPolicy, TaskSpec,", b", TaskSpec,"),
        (b"class FormalTaskAccessPolicy(TaskAccessPolicy):", b"class FormalTaskAccessPolicy:"),
        (b'    """Narrow TaskAccessPolicy subtype bound only to the immutable formal set."""\n', b""),
    )
    for current, frozen in substitutions:
        assert source.count(current) == 1
        source = source.replace(current, frozen)
    plan = json.loads(V2_PLAN.read_text(encoding="utf-8"))
    assert hashlib.sha256(source).hexdigest() == plan["source_hashes"][
        "experiments/m6_memory_runner/alfworld_formal_evaluation.py"]
    name = "experiments.m6_memory_runner._test_frozen_formal_evaluation"
    module = types.ModuleType(name)
    module.__package__ = "experiments.m6_memory_runner"
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
        old_policy = module.FormalTaskAccessPolicy(
            args.held_out_manifest, args.held_out_manifest_sha256)
        old_task = old_policy.tasks()[0]
        assert old_policy.validate(old_task)
        assert isinstance(old_task, TaskSpec)
        evaluator = ALFWorldEvaluationBinding(simulated=True)
        budget = HardBudget(RunnerLimits(**plan["limits"]))
        assert isinstance(evaluator, ALFWorldEvaluationBinding)
        assert isinstance(budget, HardBudget)
        assert not isinstance(old_policy, TaskAccessPolicy)
        kwargs = dict(method="No Memory", seed=0, world_factory=SyntheticWorldFactory(),
                      provider=SimpleNamespace(complete=lambda **_: None),
                      evaluator_binding=evaluator, task_policy=old_policy, budget=budget,
                      count_tokens=offline_count_tokens, model_id="deepseek-flash", max_steps=64)
        with pytest.raises(SchemaError, match="Invalid runner bindings"):
            ALFWorldProductionRunner(**kwargs)
        kwargs["task_policy"] = current_policy
        assert ALFWorldProductionRunner(**kwargs).task_policy is current_policy
    finally:
        del sys.modules[name]


def test_real_v4_frozen_identity_binding_read_only():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    held = ROOT / "configs" / "alfworld_held_out_freeze_v1.json"
    policy = FormalTaskAccessPolicy(held, plan["held_out_manifest"]["sha256"])
    tasks = policy.tasks()
    assert tuple(task.task_id for task in tasks) == tuple(plan["task_order"])
    assert len(tasks) == 100
    assert sum(task.category == "alf_placement" for task in tasks) == 50
    assert sum(task.category == "alf_state_transform" for task in tasks) == 50
    assert all(task.seed == 0 and policy.validate(task) for task in tasks)


@pytest.mark.parametrize("failure", [
    "budget", "over_reservation", "interrupt", "factory", "first_audit",
])
def test_v4_controller_failure_evidence_with_synthetic_authorization(
        tmp_path, monkeypatch, failure):
    args, _ = _test_contract(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-only")
    worlds = SyntheticWorldFactory()
    attempts = []

    def transport(**request):
        attempts.append(request)
        if failure == "interrupt":
            raise KeyboardInterrupt("synthetic interrupt")
        response = _response("take apple from table")
        if failure == "over_reservation":
            response["usage"].update(prompt_tokens=1_000_000,
                                     prompt_cache_miss_tokens=1_000_000,
                                     total_tokens=1_000_003)
        return response

    def provider_factory(_manifest):
        if failure == "factory":
            raise RuntimeError("synthetic factory failure")
        return transport

    if failure == "budget":
        args.count_tokens = lambda _: 10**9
    if failure == "first_audit":
        original_append = cli._append

        def fail_first_audit(path, row):
            if row.get("event") == "authorization_consumed":
                raise OSError("synthetic audit failure")
            return original_append(path, row)

        monkeypatch.setattr(cli, "_append", fail_first_audit)

    kwargs = dict(provider_factory=provider_factory,
                  world_factory_builder=lambda *_: worlds,
                  evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
                  task_limit=1)
    if failure == "budget":
        with pytest.raises(RuntimeError, match="system integrity failure"):
            cli.execute_authorized(args, **kwargs)
    elif failure == "over_reservation":
        with pytest.raises(RuntimeError, match="unknown Provider usage"):
            cli.execute_authorized(args, **kwargs)
    elif failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            cli.execute_authorized(args, **kwargs)
    elif failure == "factory":
        with pytest.raises(RuntimeError, match="synthetic factory failure"):
            cli.execute_authorized(args, **kwargs)
    else:
        with pytest.raises(OSError, match="synthetic audit failure"):
            cli.execute_authorized(args, **kwargs)

    output = tmp_path / "results"
    marker = Path(str(args.authorization_record) + ".consumed.json")
    if failure == "factory":
        assert not marker.exists()
        assert not output.exists()
        assert not worlds.sessions and not attempts
        return
    assert marker.is_file()
    assert output.is_dir()
    audit_path = output / "execution_audit.jsonl"
    results_path = output / "results.jsonl"
    lifecycle_path = output / "world_lifecycle.jsonl"
    if failure == "first_audit":
        audit = [json.loads(line) for line in audit_path.read_text().splitlines()]
        assert [row["event"] for row in audit] == ["failed_no_retry"]
        assert not results_path.exists() and not lifecycle_path.exists()
    else:
        audit = [json.loads(line) for line in audit_path.read_text().splitlines()]
        assert audit[0]["event"] == "authorization_consumed"
        if failure == "budget":
            assert audit[-1]["event"] == "failed_no_retry"
            results = [json.loads(line) for line in results_path.read_text().splitlines()]
            assert len(results) == 1 and all(row["status"] == "failed" for row in results)
            assert all(row["failure_reason"] == "system_integrity_failure:RuntimeError"
                       for row in results)
            assert all(world.closed for world in worlds.sessions)
            assert lifecycle_path.is_file()
            assert not attempts
        elif failure == "over_reservation":
            assert audit[-1]["event"] == "failed_no_retry"
            results = [json.loads(line) for line in results_path.read_text().splitlines()]
            assert len(results) == 1
            assert results[0]["provenance"]["cost_state_may_be_incomplete"] is True
            assert results[0]["api_cost_usd"] is None
            assert not (output / "usage_settlements.jsonl").exists()
            assert lifecycle_path.is_file() and worlds.sessions[0].closed
            assert len(attempts) == 1
        elif failure == "interrupt":
            assert audit[-1]["event"] == "failed_no_retry"
            assert len(attempts) == 1 and worlds.sessions[0].closed
            assert not results_path.exists() and not lifecycle_path.exists()
        else:
            assert len(audit) == 1
            assert not results_path.exists() and not lifecycle_path.exists()
            assert not attempts


def test_empty_key_blocks_before_factory_and_authorization_consumption(
        tmp_path, monkeypatch):
    args, _ = _test_contract(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    worlds = SyntheticWorldFactory()
    factory_calls = []

    def reject_empty(_manifest):
        factory_calls.append(True)
        raise AssertionError("factory must not run")

    with pytest.raises(SchemaError, match="DEEPSEEK_API_KEY missing"):
        cli.execute_authorized(args, provider_factory=reject_empty,
                               world_factory_builder=lambda *_: worlds,
                               evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
                               task_limit=1)
    assert factory_calls == []
    assert not Path(str(args.authorization_record) + ".consumed.json").exists()
    assert not (tmp_path / "results").exists()
    assert not worlds.sessions


def test_known_usage_runner_exception_stops_before_next_task(tmp_path, monkeypatch):
    args, _ = _test_contract(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-only")
    worlds = SyntheticWorldFactory()
    attempts = []

    def transport(**request):
        attempts.append(request)
        return _response("take apple from table")

    def fail_step(*_args):
        raise RuntimeError("synthetic native step failure")

    monkeypatch.setattr(RecordedNativeWorld, "step", fail_step)
    with pytest.raises(RuntimeError, match="system integrity failure"):
        cli.execute_authorized(
            args, provider_factory=lambda _: transport,
            world_factory_builder=lambda *_: worlds,
            evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True), task_limit=1,
        )
    output = tmp_path / "results"
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    audit = [json.loads(line) for line in (output / "execution_audit.jsonl").read_text().splitlines()]
    assert len(rows) == len(attempts) == len(worlds.sessions) == 1
    assert rows[0]["provenance"]["failure_class"] == "system_integrity_failure"
    assert rows[0]["provenance"]["cost_state_may_be_incomplete"] is False
    assert audit[-1]["event"] == "failed_no_retry"
    assert worlds.sessions[0].closed
