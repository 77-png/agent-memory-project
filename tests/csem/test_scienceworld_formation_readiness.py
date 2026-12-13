import json

import pytest

from csem.benchmark import EnvelopeAction, EpisodeEnvelope, EnvelopeEvidence
from csem.evidence import Source
from csem.schema import digest
from csem.scienceworld_contract import (
    compare_scienceworld_contracts, parse_scienceworld_contract,
)
from csem.scienceworld_memory import ScienceWorldCSEMMemory


def _envelope(actions=("focus", "move")):
    goal = Source("goal", "boil:1", "public_task", "Boil the water.", 0)
    evidence = [EnvelopeEvidence.from_source(goal, "reset.taskDesc")]
    episode_actions = []
    for step, verb in enumerate(actions, 1):
        observation = Source(f"obs{step}", "boil:1", "public_observation",
                             f"public result {step}", step)
        evidence.append(EnvelopeEvidence.from_source(observation, f"steps[{step-1}].observation"))
        episode_actions.append(EnvelopeAction(
            step, (f"apis.scienceworld.{verb}",), f"steps[{step-1}].action",
            digest(verb), "attempt_only", True,
        ))
    return EpisodeEnvelope(
        "csem-episode-envelope-v1", "scienceworld", "scienceworld-1.2.3",
        "boil:1", goal.content, goal.id, tuple(evidence), tuple(episode_actions), (),
        tuple(evidence[1:]), digest("record"), {"source_policy": "actor-visible"},
    )


def test_success_and_two_productive_actions_are_required_for_formation():
    task = {"task_id": "boil:1", "task_name": "boil", "public_goal": "Boil the water."}
    memory = ScienceWorldCSEMMemory()
    assert memory.update(task, _envelope(), False)["reason"] == "actor_visible_action_arguments_unverifiable"
    assert memory.update(task, _envelope(("focus",)), True)["reason"] == "insufficient_task_progress_evidence"
    assert memory.update(task, _envelope(), True) == memory.update(task, _envelope(), False)
    assert memory.update(task, _envelope(), True)["formation"] == 0


def test_snapshot_is_evidence_bound_but_does_not_encode_typed_science_fields():
    import runpy
    from pathlib import Path
    fixture=runpy.run_path(str(Path(__file__).with_name('test_m8_scienceworld_phase8i_formation.py')))['native_envelope']
    task,envelope=fixture('m8_scienceworld_phase8i_native_reverse')
    memory = ScienceWorldCSEMMemory()
    assert memory.update(task, envelope, True)['formation']==1
    row = json.loads(memory.snapshot())[0]
    assert row["evidence_hashes"] and row['applicability_goal']==task['public_goal']
    # These absent fields document the current binding boundary; they are not
    # silently inferred from the public goal or simulator state.
    for missing in ("objects", "entity_types", "tool_preconditions",
                    "operation_order", "required_observations"):
        assert missing not in row
    row["evidence_hashes"][0] = "0" * 64
    with pytest.raises(Exception, match="hash mismatch"):
        memory.restore(json.dumps([row]))


def test_current_contract_is_family_level_not_directional_ground_truth():
    boil = parse_scienceworld_contract("boil", "Boil the water.")
    freeze = parse_scienceworld_contract("freeze", "Freeze the water.")
    conductivity = parse_scienceworld_contract("test-conductivity", "Test the material.")
    # This is a documented limitation: boil and freeze collapse to the same
    # family/operation and therefore cannot express a directional conflict.
    assert compare_scienceworld_contracts(
        boil, freeze, evidence_status="source_supported").status == "Compatible"
    assert compare_scienceworld_contracts(
        boil, conductivity, evidence_status="source_supported").status == "Conflict"
    assert compare_scienceworld_contracts(
        boil, freeze, evidence_status="unknown").status == "Unknown"
