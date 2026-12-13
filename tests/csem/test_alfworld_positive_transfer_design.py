import json
from pathlib import Path

from csem.alfworld_benchmark import ALFWorldBenchmarkAdapter
from csem.alfworld_memory import make_alfworld_placement_memory
from csem.alfworld_state_memory import (
    StateToolEvidence, make_alfworld_state_memory, public_protocol_text,
)
from csem.appworld_adapter import RuntimeConfig
from csem.evidence import ActorView, Source


ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = ROOT / "artifacts/alfworld_positive_transfer_design_20261123/candidate_manifest.json"
LEDGER = ROOT / "artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"
HELD = ROOT / "configs/alfworld_held_out_freeze_v1.json"


class PublicWorld:
    def __init__(self):
        self.closed = False
    def reset(self):
        return "Public room observation.", {"expert_plan": ["hidden"], "won": False}
    def step(self, action):
        return "Public observation after: " + action, 0, False, {
            "expert_plan": ["hidden"], "won": False}
    def close(self):
        self.closed = True


def trajectory(task_id, goal, actions):
    world = PublicWorld()
    adapter = ALFWorldBenchmarkAdapter(lambda *_: world,
        lambda *_: (_ for _ in ()).throw(AssertionError("No evaluator in formation")), seed=0)
    handle = adapter.open_task(task_id, 0, "offline-" + task_id)
    adapter.reset(handle)
    for action in actions:
        adapter.step(handle, action)
    result = adapter.to_episode_envelope(handle, goal).to_bridged()
    adapter.close(handle)
    assert world.closed
    return result


def evidence(tool_type):
    source = Source("public_tool_protocol", "current", "public_documentation",
                    public_protocol_text(tool_type), 0)
    return StateToolEvidence(ActorView((source,), frozenset({source.id})), source.id)


def test_candidate_inventory_is_development_only_unique_and_not_held_out():
    design = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    ledger = {row["canonical_id"]: row for row in json.loads(LEDGER.read_text(encoding="utf-8"))}
    held = set(json.loads(HELD.read_text(encoding="utf-8"))["task_order"])
    ids = design["task_order"]
    assert len(ids) == len(set(ids)) == 6
    for task in design["tasks"]:
        row = ledger[task["task_id"]]
        assert row["classification"] == task["classification"] == "development_exposed"
        assert task["task_id"] not in held
        assert not row["missing_required_files"]
        for key in ("gamefile_sha256", "trajectory_sha256", "initial_state_sha256"):
            assert task[key] == row[key]


def test_placement_positive_pair_forms_rebinds_and_injects_whole_unit():
    memory = make_alfworld_placement_memory(
        "placement-positive", RuntimeConfig("CSEM Full"), len)
    source = trajectory("P-S", "Put an alarmclock in the desk.",
        ("take alarmclock from table", "put alarmclock in desk"))
    formed = memory.update(source)
    before = memory.snapshot_hash()
    context, audit = memory.retrieve_audited("Put a book in the desk.")
    assert formed["added"] >= 1
    assert audit["accepted"] >= 1 and context
    assert all(item["status"] == "Compatible" for item in audit["decisions"])
    assert "alarmclock" not in context.lower()
    assert memory.snapshot_hash() == before


def test_clean_positive_heat_negative_and_heat_positive_use_unchanged_gate():
    memory = make_alfworld_state_memory("state-stream", RuntimeConfig("CSEM Full"), len)
    clean = trajectory("C-S", "Clean some bowl and put it in shelf.",
        ("take bowl 1 from table 1", "clean bowl 1 with sinkbasin 1",
         "move bowl 1 to shelf 1"))
    clean_formation = memory.update(clean)
    clean_context, clean_audit = memory.retrieve_audited(
        "Clean some cloth and put it in drawer.",
        adaptation_context=evidence("cleaning_appliance"))
    conflict_context, conflict_audit = memory.retrieve_audited(
        "Heat some apple and put it in fridge.",
        adaptation_context=evidence("heating_appliance"))
    assert clean_formation["added"] == 1
    assert clean_audit["accepted"] == 1 and clean_context
    assert clean_audit["decisions"][0]["status"] == "Compatible"
    assert conflict_context == ""
    assert conflict_audit["decisions"][0]["status"] == "Conflict"
    assert "required_state_conflict" in conflict_audit["decisions"][0]["reasons"]

    heat = trajectory("H-S", "Heat some apple and put it in fridge.",
        ("take apple 1 from table 1", "heat apple 1 with microwave 1",
         "move apple 1 to fridge 1"))
    heat_formation = memory.update(heat)
    heat_context, heat_audit = memory.retrieve_audited(
        "Heat some cup and put it in shelf.",
        adaptation_context=evidence("heating_appliance"))
    statuses = {item["strategy_id"]: item["status"] for item in heat_audit["decisions"]}
    assert heat_formation["added"] == 1
    assert "Compatible" in statuses.values() and "Conflict" in statuses.values()
    assert heat_audit["accepted"] == 1 and heat_context
    assert "apple" not in heat_context.lower() and "fridge" not in heat_context.lower()


def test_missing_public_tool_evidence_remains_unknown_and_does_not_inject():
    memory = make_alfworld_state_memory("evidence-unknown", RuntimeConfig("CSEM Full"), len)
    memory.update(trajectory("C-S", "Clean some bowl and put it in shelf.",
        ("take bowl 1 from table 1", "clean bowl 1 with sinkbasin 1",
         "move bowl 1 to shelf 1")))
    context, audit = memory.retrieve_audited("Clean some cloth and put it in drawer.")
    assert context == "" and audit["accepted"] == 0
    assert audit["decisions"][0]["status"] == "Unknown"
    assert "current_tool_precondition_unconfirmed" in audit["decisions"][0]["reasons"]
