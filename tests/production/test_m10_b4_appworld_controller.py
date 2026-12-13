"""Exercise the AppWorld paid controller with credential-free dependencies."""
from contextlib import contextmanager
import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from m6_memory_runner import six_method_runtime as runtime
from tests.csem.test_trajectory import envelope
from tests.production.test_reasoningbank_six_method_preflight import _ProbeBackend
from tests.production.test_trajectory_memory import deny_network


@pytest.mark.parametrize("method", ["Trajectory Memory", "ReasoningBank-Adapted"])
def test_paid_controller_two_arm_dispatch(tmp_path, monkeypatch, method):
    module = ModuleType("experiments.memory_benchmark_v11.metering")

    class Ledger:
        def __init__(self, cfg, sink):
            self.events = []

    class LLM:
        def __init__(self, cfg, ledger, transport, counter, journal):
            self.transport = transport

    module.LLM, module.Ledger = LLM, Ledger
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(runtime, "TransformersBGEBackend", lambda _: _ProbeBackend())
    snapshots, contexts, closed, evaluated = [], [], [], []

    def transport(**kw):
        first = kw["messages"][0]["content"]
        if first == "actor":
            content = "recorded"
        elif kw["temperature"] == 0:
            content = '{"status":"success","rationale":"public feedback"}'
        else:
            content = '[{"title":"Proceed","description":"Public context","content":"Inspect first."}]'
        return dict(usage=dict(prompt_tokens=20, completion_tokens=5),
                    choices=[dict(message=dict(content=content))])

    @contextmanager
    def world(task, experiment):
        try:
            yield task
        finally:
            closed.append(task)

    def react(task, hook, llm, cfg):
        snapshots.append(hook.adapter.snapshot())
        context, audit = hook.retrieve_audited("Public task")
        contexts.append(context)
        llm.transport(messages=[dict(role="user", content="actor")])
        return SimpleNamespace(trajectory=[1], termination="trace_end", memory_audit=audit), None

    def view(episode, messages, owner):
        i = len(closed)
        legacy = envelope(f"Public task {i}")
        record = legacy["episode"]
        record["task_id"] = legacy["audit"]["task_id"] = closed[-1]
        record["trajectory"][0]["code"] = "apis.spotify.follow_artist(private_argument)"
        payload = {k: record[k] for k in ("instruction", "trajectory", "termination")}
        legacy["audit"]["record_sha256"] = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        return LedgerView(**record), legacy["audit"]

    from dataclasses import make_dataclass
    LedgerView = make_dataclass("LedgerView", ["task_id", "memory_audit", "instruction",
                                                "trajectory", "termination"])

    def evaluate(task, experiment):
        assert closed[-1] == task
        evaluated.append(task)
        return SimpleNamespace(success=True, pass_count=1, fail_count=0, num_tests=1), None

    bundle = SimpleNamespace(provider_factory=lambda: transport, tokenizer_factory=lambda model: lambda messages: 20,
                             world_factory=world, standard_react=react, learning_view=view,
                             official_evaluator=evaluate)
    methods = ("No Memory", method)
    manifest = dict(real_execution_authorized=False, methods=list(methods), task_ids=["t1", "t2"],
                    manifest_version="test", per_task_usd=.12, per_method_usd=.24,
                    experiment_total_usd=.48, memory_injection_tokens=4000, model_id="recorded",
                    model_max_output_tokens=512, input_usd_per_million=.30,
                    output_usd_per_million=1.20, cached_input_usd_per_million=.006,
                    memory_usd=.02, memory_operation_max_calls=4,
                    reasoningbank=dict(judge_model="recorded", extractor_model="recorded",
                        embedding_provider="Local Transformers", embedding_model="BAAI/bge-m3",
                        embedding_snapshot_path="stub"))
    output = tmp_path / "controller"
    with pytest.raises(ValueError, match="not authorized"):
        runtime.run_authorized_six_method_pilot(manifest, bundle, output, "synthetic", {},
                                               methods, strong_baseline_pilot=True)
    assert not output.exists()
    rows = runtime.run_authorized_six_method_pilot(
        dict(manifest, real_execution_authorized=True), bundle, output, "synthetic",
        dict.fromkeys(methods), methods, strong_baseline_pilot=True)
    assert len(rows) == len(evaluated) == 4
    assert [bool(context) for context in contexts] == [False, False, False, True]
    assert snapshots[0] != snapshots[2]
    roles = {usage["role"] for usage in rows[-1]["usage"]}
    assert {"actor", "embedding"} <= roles
    if method == "ReasoningBank-Adapted":
        assert {"judge", "extractor"} <= roles



@pytest.mark.parametrize("method", ["Trajectory Memory", "ReasoningBank-Adapted"])
def test_native_paid_controller_recorded_transport(tmp_path, monkeypatch, method):
    import os
    from dataclasses import replace
    from pathlib import Path

    if os.getenv("M10_B4_APPWORLD") != "1":
        pytest.skip("target WSL opt-in")
    from appworld_csem_extension_v1 import production as entry
    from m6_memory_runner.factories import bind_production_factories
    from m6_memory_runner.runtime_config import build_v11_config

    plan = entry.read(Path("artifacts/m8_appworld_formal50_v2/manifest.json"))
    root = Path(plan["appworld_root"])
    entry.bind_environment(plan, root)
    case = json.loads(Path("configs/m10_a1_appworld_native_candidate.json").read_text())["chains"][0]
    ids = [case["source"], case["transfer"]]
    assert set(ids) <= set((root / "data/datasets/dev.txt").read_text().splitlines())
    pair = ("No Memory", method)
    plan.update(task_ids=ids, methods=list(pair), seeds=[0], generator_max_calls=4,
                max_react_rounds=4, memory_operation_max_calls=4, memory_usd=.02,
                per_task_usd=.12, per_method_usd=.24, experiment_total_usd=.44,
                real_execution_authorized=True,
                reasoningbank=dict(judge_model=plan["model_id"], extractor_model=plan["model_id"],
                    embedding_provider="Local Transformers", embedding_model="BAAI/bge-m3",
                    embedding_snapshot_path="recorded-only"))
    native = bind_production_factories(root, plan)
    monkeypatch.setattr(runtime, "TransformersBGEBackend", lambda _: _ProbeBackend())
    in_actor = False
    index = 0
    endpoint = case["endpoint"]
    scripts = [f"print(apis.api_docs.show_api_doc(app_name='spotify', api_name={endpoint!r}))",
               f"print(apis.spotify.{endpoint}(access_token='invalid-pilot-token'))",
               "print(0)"]
    actor_prompts = []

    def solve(*args):
        nonlocal in_actor, index
        in_actor, index = True, 0
        try:
            return native.standard_react(*args)
        finally:
            in_actor = False

    def transport(**request):
        nonlocal index
        if in_actor:
            actor_prompts.append(json.dumps(request["messages"], ensure_ascii=False))
            code = scripts[min(index, len(scripts) - 1)]
            index += 1
            content = " ```python\n" + code + "\n```"
        elif request["temperature"] == 0:
            content = '{"status":"success","rationale":"public feedback"}'
        else:
            content = '[{"title":"Recorded lesson","description":"Public context","content":"Inspect first."}]'
        return dict(id="recorded", usage=dict(prompt_tokens=20, completion_tokens=5,
                    prompt_cache_hit_tokens=0), choices=[dict(message=dict(content=content))])

    stubbed = replace(native, provider_factory=lambda: transport, standard_react=solve)
    configs = {arm: build_v11_config(plan, arm, root) for arm in pair}
    rows = runtime.run_authorized_six_method_pilot(
        plan, stubbed, tmp_path / "native_controller", "fixture-only", configs, pair,
        strong_baseline_pilot=True)
    assert [row["task_id"] for row in rows] == ids * 2
    assert all(row["retrieval_adaptation"] is not None for row in rows)
    if method == "ReasoningBank-Adapted":
        assert rows[-1]["retrieval_adaptation"]["injected_items"] > 0
        assert {"judge", "extractor"} <= {row["role"] for row in rows[-1]["usage"]}
        assert any("Recorded lesson" in prompt for prompt in actor_prompts)
    else:
        assert rows[-1]["retrieval_adaptation"]["accepted"] > 0
        assert any('events' in prompt and 'private_argument' not in prompt for prompt in actor_prompts)
