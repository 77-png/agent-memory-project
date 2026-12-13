import ipaddress
import json
import socket
from pathlib import Path

import pytest

from experiments.m6_memory_runner.alfworld_dry_run import offline_count_tokens
from experiments.m6_memory_runner.alfworld_native_binding import NativeALFWorldFactory
from experiments.m6_memory_runner.alfworld_production_runner import (
    ALFWorldEvaluationBinding,
    ALFWorldProductionRunner,
    ActorResponse,
    HardBudget,
    ProviderUsage,
    RunnerLimits,
    TaskAccessPolicy,
    TaskSpec,
)

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("/home/angel/.cache/alfworld/json_2.1.1")
DEV_PLAN = ROOT / "configs" / "alfworld_paid_smoke_pre_authorization_v14.json"
HELD_IDENTITY = ROOT / "configs" / "alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts" / "alfworld_phase2c_a_20261121" / "exposure_ledger.json"
V4 = ROOT / "configs" / "m8_alfworld_formal_main_pre_authorization_v4.json"


@pytest.fixture
def deny_external_network(monkeypatch):
    attempts = []

    def deny(operation, host):
        if host is None:
            return
        if isinstance(host, bytes):
            host = host.decode("ascii", "ignore")
        host = str(host).split("%", 1)[0].lower().rstrip(".")
        if host in ("localhost", "ip6-localhost"):
            return
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local:
            attempts.append(operation)
            raise AssertionError("External socket operation blocked: " + operation)

    for name in ("connect", "connect_ex"):
        original = getattr(socket.socket, name)

        def guarded(self, address, *args, _original=original, _name=name, **kwargs):
            host = address[0] if isinstance(address, tuple) and address else None
            deny(_name, host)
            return _original(self, address, *args, **kwargs)

        monkeypatch.setattr(socket.socket, name, guarded)

    original_sendto = socket.socket.sendto

    def sendto(sock, data, *args):
        address = args[-1] if args else None
        host = address[0] if isinstance(address, tuple) and address else None
        deny("sendto", host)
        return original_sendto(sock, data, *args)

    original_create = socket.create_connection

    def create_connection(address, *args, **kwargs):
        deny("create_connection", address[0])
        return original_create(address, *args, **kwargs)

    original_dns = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        deny("getaddrinfo", host)
        return original_dns(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "sendto", sendto)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return attempts


@pytest.fixture
def development_task():
    if not CACHE.is_dir():
        pytest.skip("Approved WSL ALFWorld development cache is unavailable")
    task = TaskSpec(**json.loads(DEV_PLAN.read_text(encoding="utf-8"))["tasks"][0])
    assert task.split == "train"
    return task


def test_native_development_reset_and_close(development_task, deny_external_network):
    world = NativeALFWorldFactory(CACHE, 64, "2.1.1")(development_task)
    try:
        assert world.reset()
        assert world.actor_actions
    finally:
        world.close()
    assert world.closed
    assert [row["event"] for row in world.lifecycle] == [
        "created", "reset_attempted", "reset_succeeded", "close_attempted", "close_succeeded"
    ]
    assert not deny_external_network


def test_native_development_one_step_through_runner(development_task, deny_external_network):
    plan = json.loads(V4.read_text(encoding="utf-8"))
    limits = RunnerLimits(**{**plan["limits"], "max_steps": 1})
    policy = TaskAccessPolicy(HELD_IDENTITY, LEDGER)
    policy.validate(development_task)
    worlds = NativeALFWorldFactory(CACHE, limits.max_steps, plan["cache_revision"])

    class FixedMockProvider:
        network = False

        def __init__(self):
            self.calls = 0

        def complete(self, **request):
            self.calls += 1
            assert "look" in request["available_actions"]
            return ActorResponse("Inspect the room.", "look", ProviderUsage(1, 1, 0, 0, 0.0))

    provider = FixedMockProvider()
    runner = ALFWorldProductionRunner(
        method="No Memory", seed=plan["seed"], world_factory=worlds,
        provider=provider, evaluator_binding=ALFWorldEvaluationBinding(simulated=True),
        task_policy=policy, budget=HardBudget(limits), count_tokens=offline_count_tokens,
        model_id=plan["model_id"], max_steps=limits.max_steps,
        max_output_tokens=limits.max_output_tokens,
        memory_tokens=plan["memory_injection_tokens"],
    )
    result = runner.run_task(development_task)

    assert result.status == "completed", result.failure_reason
    assert provider.calls == 1
    assert len(worlds.sessions) == 1 and worlds.sessions[0].closed
    events = [row["event"] for row in worlds.sessions[0].lifecycle]
    assert events.count("step_succeeded") == 1
    assert events[-1] == "close_succeeded"
    assert not deny_external_network
