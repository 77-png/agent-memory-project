import json
import socket
from test_m8_alfworld_v4_native_development import CACHE, development_task, deny_external_network
from contextlib import nullcontext

from experiments.m6_memory_runner import alfworld_standard50 as entry
from experiments.m6_memory_runner.alfworld_dry_run import RecordedNativeWorld, offline_count_tokens
from experiments.m6_memory_runner.alfworld_formal_evaluation import FORMAL_METHODS, FormalTaskSpec
from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession


def test_recorded_three_arm_stream_with_logging_differential(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("network disabled")

    monkeypatch.setattr(socket, "socket", deny)
    tasks = tuple(FormalTaskSpec(
        task_id=f"valid_unseen/{family}-Apple-None-Box-{i}/trial_synthetic/game.tw-pddl",
        split="valid_unseen", task_family=family,
        category="alf_placement" if i < 25 else "alf_state_transform",
        gamefile_sha256="1"*64, trajectory_sha256="2"*64, initial_state_sha256="3"*64, seed=0,
    ) for i, family in enumerate(["pick_and_place_simple"]*25 + ["pick_clean_then_place_in_recep"]*25))

    class Factory:
        def __init__(self):
            self.sessions = []

        def __call__(self, task):
            session = ActorWorldSession(RecordedNativeWorld(
                "put an apple in box.", ["take apple from table"]), session_id=task.task_id)
            self.sessions.append(session)
            return session

    original = json.load(open("configs/m8_alfworld_formal_main_pre_authorization_v5.json"))
    original["run_id"] = "fixture"
    original["limits"].update(usd_experiment=7.5, usd_per_method=2.5,
                              calls_experiment=9600, calls_per_method=3200)

    def run(label):
        output = tmp_path / label
        output.mkdir()
        requests = []
        worlds = Factory()

        def transport(**request):
            requests.append(request)
            return {"id": str(len(requests)), "choices": [{
                "message": {"content": "Thought: recorded\nAction: take apple from table"},
                "finish_reason": "stop",
            }], "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                           "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 10}}

        entry.run_stream(original, tasks, output, worlds, transport, offline_count_tokens, simulated=True)
        rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
        assert len(rows) == 150 and all(s.closed for s in worlds.sessions)
        assert [(r["method"], r["task_id"]) for r in rows] == [
            (m, t.task_id) for m in FORMAL_METHODS for t in tasks]
        return requests, [{
            k: row[k] for k in ("status", "official_success", "steps", "api_cost_usd",
                                "parser_gate", "memory_operations")
        } for row in rows]

    measured = run("measured")
    monkeypatch.setattr(entry, "production_task", lambda *a, **k: nullcontext({}))
    assert run("unmeasured") == measured



def test_standard_controller_native_development_lifecycle(tmp_path, development_task, deny_external_network):
    plan = json.load(open("configs/m8_alfworld_formal_main_pre_authorization_v5.json"))
    plan["run_id"] = "native-development-fixture"
    plan["limits"]["max_steps"] = 1
    worlds = entry.NativeALFWorldFactory(CACHE, 1)
    requests = []

    def transport(**request):
        requests.append(request)
        return {"id": str(len(requests)), "choices": [{
            "message": {"content": "Thought: inspect\nAction: look"}, "finish_reason": "stop",
        }], "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                       "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 10}}

    entry.run_stream(plan, (development_task,), tmp_path, worlds, transport,
                     offline_count_tokens, simulated=True)
    assert len(requests) == len(worlds.sessions) == 3
    assert all(world.closed for world in worlds.sessions)
    assert not deny_external_network
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [row["method"] for row in rows] == list(FORMAL_METHODS)
    assert all(row["status"] == "completed" and row["steps"] == 1 for row in rows)
