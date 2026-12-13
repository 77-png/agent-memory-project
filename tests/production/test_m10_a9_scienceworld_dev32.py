"""Exercise the actual Dev32 controller with an injected provider."""
import json
import os
from pathlib import Path
import re
from dataclasses import replace
import socket

import pytest

from csem.schema import digest
from csem.scienceworld_memory import ScienceWorldNoMemory
from experiments.m6_memory_runner import scienceworld_dev32 as entry
from experiments.m6_memory_runner.alfworld_production_runner import RunnerLimits
from tests.production.test_scienceworld_minimal_fix import World


MANIFEST = Path("configs/m10_a9_scienceworld_dev32.json")


def fake_transport(kind, calls):
    def send(**request):
        calls.append(request)
        action_id = re.search(r"(?m)^(A\d+)\t", request["messages"][0]["content"])[1]
        usage = dict(prompt_tokens=30, completion_tokens=512, total_tokens=542,
                     prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=30)
        finish, content = "stop", "Action-ID: " + action_id
        if len(calls) == 1:
            if kind == "unknown":
                usage = {}
            elif kind == "missing":
                finish = None
            elif kind == "other_finish":
                finish = "content_filter"
            elif kind == "empty":
                content = ""
            elif kind == "unknown_structure":
                content = {"unexpected": True}
            else:
                finish, content = "length", "incomplete text"
        return dict(id=f"recorded-{len(calls)}", usage=usage,
                    choices=[dict(finish_reason=finish, message=dict(content=content))])
    return send


def records(folder, name):
    return [json.loads(line) for line in (folder / name).read_text().splitlines()]


@pytest.mark.parametrize("condition", ["length", "missing", "other_finish", "empty",
                                       "unknown_structure", "unknown", "close", "rollback"])
def test_dev32_classification(tmp_path, monkeypatch, condition):
    class RecordedWorld(World):
        native_seed_applied = False

        def step(self, action):
            super().step(action)
            return "completed", 1, True, {"score":100,"moves":1,"valid":True}

    monkeypatch.setattr(entry, "NativeScienceWorldFactory",
                        lambda _: lambda *_: RecordedWorld(close_failure=condition == "close"))
    if condition == "rollback":
        def fail_restore(*_):
            raise RuntimeError("recorded restore failure")
        monkeypatch.setattr(ScienceWorldNoMemory, "restore", fail_restore)
    tasks = ["find-plant:151", "find-plant:150"]
    plan = dict(task_ids=tasks, model_id="deepseek-flash", response_failure_policy=entry.RESPONSE_POLICY,
                fingerprints={t:{"initial_public_state_sha256":digest(
                    ["Find a plant.", "public reset observation", ["focus on fern"]])} for t in tasks})
    budget = RunnerLimits(1,512,1,8,32,.10,.80,3.20,.3,.006,1.2)
    calls = []
    out = tmp_path / "attempt"
    run = lambda: entry.execute(plan,budget,out,"offline","recorded",lambda:fake_transport(condition,calls))
    if condition == "length":
        results = run()
        first = results[0]
        assert (first["failure_class"],first["official_success"],first["snapshot"]) == (
            "model_output_failure",None,"[]")
        assert first["failed_response"]["native_action_submitted"] is False
        assert first["usage_settlement_status"] == "settled" and first["world_close"]
        assert results[1]["official_success"] is True
        assert len(results) == len(calls) == 8
    else:
        with pytest.raises(RuntimeError):
            run()
        assert len(calls) == 1
        events = records(out,"events.jsonl")
        assert not any(e["event"]=="settled_length_task_failure" for e in events)
        assert any(e["event"]=="world_close" for e in events)
        if condition != "rollback":
            first = records(out,"results.jsonl")[0]
            assert first["failure_class"]=="system_integrity_failure"
            if condition=="unknown":
                assert first["api_cost_usd"] is None and first["usage_uncertain"]


@pytest.mark.skipif(os.environ.get("M10_A9_SW_NATIVE") != "1", reason="opt-in Native fixture")
def test_native_dev32_continues_after_settled_length(tmp_path, monkeypatch):
    original = socket.socket.connect

    def loopback_only(sock, address):
        assert isinstance(address, tuple) and address[0] in ("127.0.0.1","::1","localhost")
        return original(sock,address)

    monkeypatch.setattr(socket.socket,"connect",loopback_only)
    plan = entry.read(MANIFEST)
    limits = replace(entry.validate(plan),max_steps=1,calls_per_task=1,
                     calls_per_method=8,calls_experiment=32)
    raw_calls = []
    transport = fake_transport("length",raw_calls)
    results = entry.execute(plan,limits,tmp_path/"native","offline","recorded",lambda:transport)
    assert len(results)==len(raw_calls)==32
    assert results[0]["failure_class"]=="model_output_failure"
    assert results[0]["world_steps"]==0 and results[0]["official_success"] is None
    assert results[1]["world_steps"]==1
    assert all(r["world_close"] for r in results)
    events = records(tmp_path/"native","events.jsonl")
    assert sum(x["event"]=="initial_memory" and x["snapshot"]=="[]" for x in events)==4
    assert sum(x["event"]=="settled_length_task_failure" for x in events)==1
    assert sum(x["event"]=="provider_settlement" for x in events)==32
