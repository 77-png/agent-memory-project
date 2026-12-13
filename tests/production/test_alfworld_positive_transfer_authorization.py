import hashlib
import json
from pathlib import Path

import pytest

from m6_memory_runner.alfworld_authorization import validate_pre_authorization
from m6_memory_runner.alfworld_authorization_cli import main as authorization_main
from m6_memory_runner.alfworld_dry_run import RecordedProvider, offline_count_tokens, run_dry_preflight
from m6_memory_runner.alfworld_production_runner import (
    ActorWorldSession, ALFWorldEvaluationBinding, TaskAccessPolicy,
    build_runners_after_validation,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "configs/alfworld_positive_transfer_64call_stage_a_pre_authorization_v1.json"
HELD = ROOT / "configs/alfworld_held_out_freeze_v1.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy():
    return TaskAccessPolicy(HELD, LEDGER)


def temporary_source(tmp_path, mutate=None):
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    data["result_directory"] = str(tmp_path / "result")
    if mutate:
        mutate(data)
    path = tmp_path / "source.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_frozen_positive_transfer_contract_and_zero_network_lifecycle():
    source = validate_pre_authorization(SOURCE, digest(SOURCE), policy())
    assert len(source["tasks"]) == 6
    expected_limits = {
        "calls_per_task": 64, "calls_per_method": 384, "calls_experiment": 768,
        "usd_per_task": .05, "usd_per_method": .30, "usd_experiment": .60,
    }
    assert {key: source["limits"][key] for key in expected_limits} == expected_limits
    assert source["limits"]["max_steps"] == 64
    evidence = run_dry_preflight(source, policy())
    assert evidence["status"] == "PASS"
    assert len(evidence["lifecycle"]["results"]) == 12
    assert evidence["lifecycle"]["provider"]["network_calls"] == 0
    assert evidence["lifecycle"]["held_out_tasks_used"] == 0
    assert evidence["lifecycle"]["all_worlds_closed"] is True


def test_validate_only_and_dry_run_are_side_effect_free(tmp_path):
    source = temporary_source(tmp_path)
    common = ["--source-manifest", str(source), "--expected-source-sha256", digest(source),
              "--held-out-manifest", str(HELD), "--exposure-ledger", str(LEDGER)]
    assert authorization_main(["--mode", "validate-only", *common]) == 0
    outputs = [tmp_path / "authorized.json", tmp_path / "record.json", tmp_path / "diff.json"]
    assert authorization_main(["--mode", "dry-run", *common,
        "--authorized-manifest", str(outputs[0]), "--authorization-record", str(outputs[1]),
        "--field-diff", str(outputs[2])]) == 0
    assert not any(path.exists() for path in outputs)
    assert not Path(str(source) + ".authorization-generated.json").exists()


def test_64_step_limit_reaches_64_without_old_20_cutoff():
    plan = json.loads(SOURCE.read_text(encoding="utf-8"))
    provider = RecordedProvider()
    worlds = []

    class LongPublicWorld:
        def __init__(self):
            self.steps = 0
            self.closed = False
        def _info(self):
            return {"admissible_commands": ["look"], "won": False, "score": 0,
                    "max_score": 1, "expert_plan": ["hidden"]}
        def reset(self):
            return "Your task is to: put an alarmclock in desk.", self._info()
        def step(self, action):
            assert action == "look"
            self.steps += 1
            return "Public unchanged room.", 0, False, self._info()
        def close(self):
            self.closed = True

    def world_factory(_task):
        world = LongPublicWorld()
        worlds.append(world)
        return ActorWorldSession(world)

    tasks, runners, budget = build_runners_after_validation(
        plan, policy(), world_factory=world_factory, provider_factory=lambda: provider,
        evaluator_factory=lambda: ALFWorldEvaluationBinding(simulated=True),
        count_tokens=offline_count_tokens)
    result = runners["No Memory"].run_task(tasks[0])
    assert result.steps == 64
    assert len(provider.calls) == len(budget.rows) == 64
    assert worlds[0].steps == 64 and worlds[0].closed


@pytest.mark.parametrize("mutate", [
    lambda data: data["tasks"].reverse(),
    lambda data: data["limits"].__setitem__("calls_experiment", 241),
    lambda data: data["limits"].__setitem__("usd_experiment", .61),
    lambda data: data.__setitem__("methods", ["No Memory"]),
    lambda data: data.__setitem__("memory_initialization", "preloaded"),
    lambda data: data["transfer_candidate_manifest"].__setitem__("sha256", "0" * 64),
    lambda data: data["design_input_provenance"].__setitem__("sha256", "0" * 64),
])
def test_positive_transfer_contract_tampering_fails_closed(tmp_path, mutate):
    source = temporary_source(tmp_path, mutate)
    with pytest.raises(Exception):
        validate_pre_authorization(source, digest(source), policy())

