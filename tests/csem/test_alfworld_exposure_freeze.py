import json
from pathlib import Path

from tools.alfworld_exposure_freeze import run_audit


def _task(cache, split, directory, trial, content):
    root = cache / split / directory / trial
    root.mkdir(parents=True)
    (root / "game.tw-pddl").write_text(content, encoding="utf-8")
    (root / "traj_data.json").write_text("{}", encoding="utf-8")
    (root / "initial_state.pddl").write_text("(state)", encoding="utf-8")
    return f"{split}/{directory}/{trial}/game.tw-pddl"


def test_audit_excludes_exact_and_directory_template_but_records_semantic_overlap(tmp_path):
    repo = tmp_path / "repo"
    cache = tmp_path / "json_2.1.1"
    repo.mkdir()
    exposed = _task(cache, "valid_seen", "pick_and_place_simple-Mug-None-Desk-1",
                    "trial_a", "exposed")
    sibling = _task(cache, "valid_seen", "pick_and_place_simple-Mug-None-Desk-1",
                    "trial_b", "sibling")
    semantic = _task(cache, "valid_unseen", "pick_and_place_simple-Mug-None-Desk-2",
                     "trial_c", "semantic")
    historical = repo / "logs" / "run.json"
    historical.parent.mkdir()
    historical.write_text(json.dumps({"gamefile": "/cache/json_2.1.1/" + exposed}), encoding="utf-8")
    for index in range(4):
        _task(cache, "valid_unseen", f"pick_and_place_simple-Book-None-Shelf-{index}",
              f"trial_p{index}", f"placement-{index}")
        family = ("pick_clean_then_place_in_recep" if index % 3 == 0 else
                  "pick_cool_then_place_in_recep" if index % 3 == 1 else
                  "pick_heat_then_place_in_recep")
        _task(cache, "valid_unseen", f"{family}-Plate-None-CounterTop-{index}",
              f"trial_s{index}", f"state-{index}")
    output = repo / "artifact"
    manifest = repo / "manifest.json"
    result = run_audit(repo, cache, output, manifest, freeze_per_category=2, seed=0,
                       created_at_utc="20261121T000000Z")
    assert result["status"] == "FROZEN"
    ledger = json.loads((output / "exposure_ledger.json").read_text())
    by_id = {row["canonical_id"]: row for row in ledger}
    assert by_id[exposed]["classification"] == "historically_exposed"
    assert by_id[sibling]["classification"] == "uncertain"
    assert by_id[semantic]["classification"] == "held_out_candidate"
    assert by_id[semantic]["cross_contamination_flags"] == [
        "family_object_target_semantic_overlap_with_exposed"]
    frozen = json.loads(manifest.read_text())
    assert frozen["real_execution_authorized"] is False
    assert frozen["task_count"] == 4
    assert {row["category"] for row in frozen["tasks"]} == {
        "alf_placement", "alf_state_transform"}


def test_insufficient_candidates_fail_without_manifest(tmp_path):
    repo = tmp_path / "repo"
    cache = tmp_path / "json_2.1.1"
    repo.mkdir()
    _task(cache, "valid_unseen", "pick_and_place_simple-Book-None-Shelf-1",
          "trial_one", "one")
    result = run_audit(repo, cache, repo / "artifact", repo / "manifest.json",
                       freeze_per_category=2, seed=0, created_at_utc="20261121T000000Z")
    assert result["status"] == "BLOCKED_INSUFFICIENT_CANDIDATES"
    assert not (repo / "manifest.json").exists()

