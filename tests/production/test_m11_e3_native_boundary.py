"""Verify that private Native info stays outside Actor and formation inputs."""
import json

from csem.alfworld_benchmark import ALFWorldBenchmarkAdapter
from experiments.m6_memory_runner import alfworld_standard50 as entry
from experiments.m6_memory_runner.alfworld_dry_run import RecordedNativeWorld, offline_count_tokens
from experiments.m6_memory_runner.alfworld_formal_evaluation import FormalTaskSpec
from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession


def test_private_native_info_is_not_transmitted(tmp_path, monkeypatch):
    marker = "M11_PRIVATE_ANSWER_CANARY"
    task = FormalTaskSpec(
        task_id="valid_unseen/pick_and_place_simple-Apple-None-Box-1/trial_synthetic/game.tw-pddl",
        split="valid_unseen", task_family="pick_and_place_simple", category="alf_placement",
        gamefile_sha256="1"*64, trajectory_sha256="2"*64, initial_state_sha256="3"*64, seed=0,
    )

    class Native(RecordedNativeWorld):
        def _info(self):
            return {**super()._info(), "expert_plan": [marker], "answer": marker}

    class Factory:
        def __init__(self):
            self.sessions = []

        def __call__(self, task):
            session = ActorWorldSession(Native("put an apple in box.", ["take apple from table"]))
            self.sessions.append(session)
            return session

    original_envelope = ALFWorldBenchmarkAdapter.to_episode_envelope
    envelopes = []

    def envelope(self, handle, goal):
        result = original_envelope(self, handle, goal)
        envelopes.append(result)
        assert marker not in json.dumps(result.to_dict())
        return result

    monkeypatch.setattr(ALFWorldBenchmarkAdapter, "to_episode_envelope", envelope)
    requests = []

    def transport(**request):
        requests.append(request)
        assert marker not in json.dumps(request)
        return {"id": str(len(requests)), "choices": [{
            "message": {"content": "Thought: recorded\nAction: take apple from table"}, "finish_reason": "stop",
        }], "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                       "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 10}}

    with open("configs/m8_alfworld_formal_main_pre_authorization_v5.json") as stream:
        plan = json.load(stream)
    plan["run_id"] = "boundary-canary"
    worlds = Factory()
    entry.run_stream(plan, (task,), tmp_path, worlds, transport, offline_count_tokens, simulated=True)
    assert len(envelopes) == len(requests) == len(worlds.sessions) == 3
    assert all(world.closed for world in worlds.sessions)
