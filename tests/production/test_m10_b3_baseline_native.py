"""Opt-in Native tests for development tasks, with recorded providers only."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import uuid

import pytest

from baselines.trajectory_memory import METHOD, TrajectoryMemory
from tests.production.test_embodied_reasoningbank import factory
from tests.production.test_m8_alfworld_v4_native_development import deny_external_network
import socket

ROOT = Path(__file__).resolve().parents[2]
RB = "ReasoningBank-Adapted"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


@pytest.mark.skipif(os.getenv("M10_B3_NATIVE") != "alfworld", reason="opt-in Native ALFWorld")
@pytest.mark.parametrize("method", [METHOD, RB])
def test_alfworld_baseline_native(method, deny_external_network):
    from m6_memory_runner import alfworld_production_runner as runner
    from m6_memory_runner.alfworld_native_binding import NativeALFWorldFactory

    candidate = read("configs/m10_b3_alfworld_native_acceptance.json")
    tasks = [runner.TaskSpec(**row) for row in candidate["tasks"]]
    assert all(task.split == "train" for task in tasks)
    worlds = NativeALFWorldFactory("/home/angel/.cache/alfworld/json_2.1.1", 2)
    limits = runner.RunnerLimits(2, 512, 2, 8, 16, .05, .30, .42, .30, .006, 1.20)
    memory_factory, _ = factory()
    prompts = []

    class Provider:
        network = False
        fail = False

        def complete(self, **request):
            prompts.append(request["prompt"])
            assert "look" in request["available_actions"]
            return runner.ActorResponse("Inspect.", "invalid acceptance action" if self.fail else "look",
                                        runner.ProviderUsage(20, 2, 0, 0, 0.0))

    provider = Provider()
    production = runner.ALFWorldProductionRunner(
        method=method, seed=0, world_factory=worlds, provider=provider,
        evaluator_binding=runner.ALFWorldEvaluationBinding(simulated=True),
        task_policy=runner.TaskAccessPolicy(
            ROOT / "configs/alfworld_held_out_freeze_v1.json",
            ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"),
        budget=runner.HardBudget(limits), count_tokens=lambda text: len(text.split()),
        model_id="recorded", max_steps=2, reasoningbank_factory=memory_factory)
    first, second = [production.run_task(task).to_dict() for task in tasks]
    assert first["status"] == second["status"] == "completed", (first, second)
    assert first["memory_operations"]["formation_added"] == 1
    assert first["memory_operations"]["injection_count"] == 0
    assert second["memory_operations"]["injection_count"] == 1
    assert ("Use the observed action." if method == RB else '"events"') in prompts[2]
    provider.fail = True
    failure = production.run_task(tasks[-1]).to_dict()
    assert failure["status"] == "failed" and failure["memory_operations"]["memory_rollback_verified"]
    assert all(session.closed for session in worlds.sessions)
    assert not deny_external_network


@pytest.mark.skipif(os.getenv("M10_B3_NATIVE") != "scienceworld", reason="opt-in Native ScienceWorld")
@pytest.mark.parametrize("method", [METHOD, RB])
def test_scienceworld_baseline_native(method, deny_external_network):
    from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
    from experiments.m6_memory_runner import scienceworld_production_runner as runner
    from experiments.m6_memory_runner.alfworld_production_runner import HardBudget, ProviderUsage, RunnerLimits
    from experiments.m6_memory_runner.reasoningbank_glue import bind_embodied_reasoningbank_factory
    from experiments.m6_memory_runner.scienceworld_native_binding import NativeScienceWorldFactory

    class DevelopmentRunner(runner.ScienceWorldProductionRunner):
        # Exercise the production update on a capped diagnostic episode.
        _extended_update = True

    limits = RunnerLimits(2, 512, 2, 8, 16, .05, .30, .42, .30, .006, 1.20)
    make, _ = factory(binder=bind_embodied_reasoningbank_factory)
    memory = make("scienceworld") if method == RB else TrajectoryMemory(
        "scienceworld", lambda text: len(text.split()), 4000)
    prompts = []

    class Provider:
        network = False
        fail = False

        def complete(self, **request):
            prompts.append(request["prompt"])
            assert "look around" in request["actions"]
            return dict(action="invalid acceptance action" if self.fail else "look around",
                        usage=ProviderUsage(20, 2, 0, 0, 0.0))

    provider = Provider()
    production = DevelopmentRunner(
        method=method, adapter_factory=lambda: ScienceWorldBenchmarkAdapter(NativeScienceWorldFactory(10)),
        provider=provider, memory=memory, budget=HardBudget(limits), max_steps=2)
    first, second = [production.run_task(dict(task_id=f"test-conductivity:{i}", split="dev"))
                     for i in (457, 574)]
    assert first["world_close"] and second["world_close"]
    assert first["memory"]["storage_added"] == 1, first
    assert first["memory"]["injection"] == 0 and second["memory"]["injection"] > 0, second
    assert ("Use the observed action." if method == RB else '"events"') in prompts[2]
    provider.fail = True
    failure = production.run_task(dict(task_id="test-conductivity:574", split="dev"))
    assert failure["status"] == "failed" and failure["world_close"]
    assert failure["snapshot"] == second["snapshot"]


@pytest.mark.skipif(os.getenv("M10_B3_NATIVE") != "appworld", reason="opt-in Native AppWorld")
def test_appworld_trajectory_native(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Unexpected network request")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    from appworld_csem_extension_v1 import production as entry

    plan = read("artifacts/m8_appworld_formal50_v2/manifest.json")
    root = Path(plan["appworld_root"])
    entry.bind_environment(plan, root)
    from experiments.memory_benchmark_v11.metering import LLM, Ledger
    from m6_memory_runner.factories import bind_production_factories
    from m6_memory_runner.metering import BudgetLedger
    from m6_memory_runner.production_glue import ProductionMemoryHook
    from m6_memory_runner.runtime_config import build_v11_config
    from m6_memory_runner.token_counting import bind_token_counters

    chain = read("configs/m10_a1_appworld_native_candidate.json")["chains"][0]
    ids = [chain["source"], chain["transfer"]]
    assert set(ids) <= set((root / "data/datasets/dev.txt").read_text().splitlines())
    plan = dict(plan, task_ids=ids, max_react_rounds=4, generator_max_calls=4, seeds=[0])
    bundle = bind_production_factories(root, plan)
    cfg = build_v11_config(plan, METHOD, root)
    counters = bind_token_counters(bundle.tokenizer_factory(plan["model_id"]))
    hook = ProductionMemoryHook("native-trajectory", METHOD, counters.count_text,
                                BudgetLedger(0., 0., 0.), plan["memory_injection_tokens"])
    for position, task in enumerate(ids):
        prompts = []
        endpoint = chain["endpoint"]
        scripts = [f"print(apis.api_docs.show_api_doc(app_name='spotify', api_name={endpoint!r}))",
                   f"print(apis.spotify.{endpoint}(access_token='invalid-pilot-token'))",
                   "print(0)"]

        def transport(**kwargs):
            prompts.append(kwargs["messages"])
            code = scripts[min(len(prompts) - 1, len(scripts) - 1)]
            return dict(id="recorded", usage=dict(prompt_tokens=1, completion_tokens=1,
                        prompt_cache_hit_tokens=0), choices=[dict(message=dict(content=f"```python\n{code}\n```"))])

        ledger = Ledger(cfg, sink=lambda row: None)
        ledger.task_id, ledger.phase = task, "execution"
        llm = LLM(cfg, ledger, transport, counters.count_messages, lambda *_: None)
        run = "m10_b3_" + uuid.uuid4().hex
        with bundle.world_factory(task, run) as world:
            assert hashlib.sha256(world.task.instruction.encode()).hexdigest() == chain["public_instruction_sha256"][task]
            episode, _ = bundle.standard_react(world, hook, llm, cfg)
        assert prompts
        assert ('"events"' in json.dumps(prompts[0]).replace('\\"', '"')) == bool(position)
        view, audit = bundle.learning_view(episode, llm.actor_messages, hook.adapter.owner)
        formation, _ = hook.update_actor_view(dict(episode=asdict(view), audit=audit),
                                              hook.adapter.owner, task)
        assert formation["added"] == 1
        bundle.official_evaluator(task, run)
