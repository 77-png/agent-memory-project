import json

import pytest

from csem.scienceworld_local_memory import SELF_POUR, SELF_POUR_ERROR
from experiments.m6_memory_runner.scienceworld_local_runner import ARMS
from tools.m10_a2_scienceworld_pilot import JOIN, ProviderUsage, Script, run_case

GOAL = "Your task is to determine if paper clip is electrically conductive."
CONFIRMED = "anode on battery is now connected to cathode on green light bulb"


class DemoWorld:
    def __init__(self, response, done=False, close_failure=False):
        self.response = response
        self.done = done
        self.close_failure = close_failure

    def reset(self):
        return "Workshop", {"taskDesc": GOAL}

    def get_valid_action_object_combinations(self):
        return [JOIN, "look around"]

    def step(self, action):
        return self.response if action == JOIN else "Workshop", 0, self.done, {}

    def close(self):
        if self.close_failure:
            raise RuntimeError("close failed")


def test_native_rejection_cannot_confirm_an_admissible_connection():
    from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
    from csem.scienceworld_local_memory import local_events

    class RejectingWorld(DemoWorld):
        def step(self, action):
            return CONFIRMED, 0, False, {"valid": False}

    task_id = "test-conductivity:457"
    adapter = ScienceWorldBenchmarkAdapter(lambda *_: RejectingWorld(CONFIRMED), seed=0)
    handle = adapter.open_task(task_id, 0, "native-valid-regression")
    try:
        adapter.reset(handle)
        assert adapter.step(handle, JOIN).valid is False
        envelope = adapter.to_episode_envelope(handle)
        assert envelope.metadata["executed_public_actions"][0]["admissible_before_execution"]
        assert local_events(dict(task_id=task_id, task_name="test-conductivity",
                                 public_goal=GOAL), envelope) == ()
    finally:
        adapter.close(handle)


@pytest.mark.parametrize("arm,updated,stored", zip(ARMS, [False, True, True], [0, 0, 1]))
def test_ablation_and_frozen_transfer(monkeypatch, tmp_path, arm, updated, stored):
    monkeypatch.setattr("tools.m10_a2_scienceworld_pilot.NativeScienceWorldFactory",
                        lambda _: lambda *args: DemoWorld(CONFIRMED))
    source = dict(task_id="test-conductivity:457", steps=1, commands=[JOIN])
    path = tmp_path / "source.jsonl"
    row = run_case(source, arm, path)
    assert row["termination_reason"] == "runner_step_limit"
    assert ('"event": "memory_update"' in path.read_text()) is updated
    assert row["memory"]["storage_added"] == stored
    target = dict(source, task_id="test-conductivity:574")
    transfer = run_case(target, arm, tmp_path / "target.jsonl", row["snapshot"])
    assert transfer["memory"]["injection"] == stored
    assert transfer["snapshot"] == row["snapshot"]
    monkeypatch.setattr(DemoWorld, "get_valid_action_object_combinations", lambda _: ["look around"])
    unavailable = dict(target, commands=[])
    negative = run_case(unavailable, arm, tmp_path / "negative.jsonl", row["snapshot"])
    assert negative["memory"]["injection"] == 0
    assert negative["snapshot"] == row["snapshot"]


@pytest.mark.parametrize("response,commands,done,close_failure,stored", [
    (CONFIRMED, [JOIN], True, False, 1),
    (CONFIRMED, [JOIN], False, True, 0),
    (CONFIRMED, [JOIN, "unmapped"], False, False, 0),
    (CONFIRMED, ["look around", "look around"], False, False, 0),
    ("The terminals are already connected.", [JOIN], False, False, 0),
    ("anode on battery is now connected to anode on green light bulb", [JOIN], False, False, 0),
    (CONFIRMED, [JOIN, JOIN], False, False, 1),
])
def test_lifecycle_and_evidence_controls(monkeypatch, tmp_path, response, commands,
                                         done, close_failure, stored):
    monkeypatch.setattr("tools.m10_a2_scienceworld_pilot.NativeScienceWorldFactory",
                        lambda _: lambda *args: DemoWorld(response, done, close_failure))
    case = dict(task_id="test-conductivity:457", steps=len(commands), commands=commands)
    row = run_case(case, "extended_local", tmp_path / "result.jsonl")
    assert row["memory"]["formation"] == stored
    assert row["memory"]["storage_added"] == stored
    if close_failure:
        assert row["world_close"] is False
    if "unmapped" in commands:
        assert row["usage_uncertain"] and row["api_cost_usd"] is None


@pytest.mark.parametrize("feedback,stored", [(SELF_POUR_ERROR, 1), ("Cannot pour.", 0)])
def test_correction_needs_native_self_target_feedback(monkeypatch, tmp_path, feedback, stored):
    monkeypatch.setattr(DemoWorld, "get_valid_action_object_combinations", lambda _: [SELF_POUR])
    monkeypatch.setattr(DemoWorld, "step", lambda self, action: (feedback, 0, False, {}))
    monkeypatch.setattr("tools.m10_a2_scienceworld_pilot.NativeScienceWorldFactory",
                        lambda _: lambda *args: DemoWorld(feedback))
    case = dict(task_id="test-conductivity:576", steps=1, commands=[SELF_POUR])
    result = run_case(case, "extended_local", tmp_path / "correction.jsonl")
    assert result["memory"]["storage_added"] == stored
    assert [unit["kind"] for unit in json.loads(result["snapshot"])] == ["corrective"] * stored


def test_mapping_rejection_rolls_back_prior_verified_event(monkeypatch, tmp_path):
    commands = iter([JOIN, SELF_POUR])
    monkeypatch.setattr(Script, "complete", lambda self, **kwargs: {
        "action": next(commands), "usage": ProviderUsage(0, 0, 0, 0, 0.0),
    })
    monkeypatch.setattr("tools.m10_a2_scienceworld_pilot.NativeScienceWorldFactory",
                        lambda _: lambda *args: DemoWorld(CONFIRMED))
    case = dict(task_id="test-conductivity:457", steps=2, commands=[])
    result = run_case(case, "extended_local", tmp_path / "rejected.jsonl")
    assert result["termination_reason"] == "provider_action_failure"
    assert result["world_steps"] == 1
    assert json.loads(result["snapshot"]) == []
