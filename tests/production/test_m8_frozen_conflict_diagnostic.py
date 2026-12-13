import csv
import json

from tools.build_m8_frozen_conflict_diagnostic import (
    CASES, STRATEGY_FIELDS, build_bundle, find_complete_strategies,
)


def _strategy(strategy_id):
    return {
        "id": strategy_id,
        "rule": "read_before_mutation",
        "text": "complete unit",
        "applicability": {"tool": "alfworld", "operation_class": "mutation"},
        "premises": ["gf_a", "gf_b"],
        "source_task_id": "source",
        "source_record_hash": "a" * 64,
        "abstraction_status": "rule_supported",
        "limitations": [],
        "version": 1,
    }


def test_complete_record_requires_every_strategy_field(tmp_path):
    root = tmp_path / "records"
    root.mkdir()
    complete = _strategy(next(iter(CASES.values())))
    (root / "complete.json").write_text(json.dumps(complete), encoding="utf-8")
    incomplete = dict(_strategy("sr_9f5599b79b4e38663e06b313"))
    incomplete.pop("premises")
    (root / "incomplete.json").write_text(json.dumps(incomplete), encoding="utf-8")
    found, _ = find_complete_strategies([root])
    assert complete["id"] in found
    assert incomplete["id"] not in found
    assert set(found[complete["id"]]["record"]) == STRATEGY_FIELDS


def test_missing_historical_records_fail_closed_without_reconstruction(tmp_path):
    decisions = tmp_path / "decisions.csv"
    cases = tmp_path / "cases.csv"
    results = tmp_path / "results.jsonl"
    with decisions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "target_task_id", "strategy_id", "method", "explicit_conflict_bypass",
            "status", "rendered_text",
        ])
        writer.writeheader()
        for index, strategy_id in CASES.items():
            writer.writerow({"target_task_id": f"target-{index}", "strategy_id": strategy_id,
                "method": "CSEM without Compatibility Gate", "explicit_conflict_bypass": "True",
                "status": "Conflict", "rendered_text": "not a record"})
    with cases.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task_index", "task_id", "task_short", "paired_outcome"])
        writer.writeheader()
        for index in CASES:
            writer.writerow({"task_index": index, "task_id": f"target-{index}",
                             "task_short": str(index), "paired_outcome": "w/o Gate only"})
    results.write_text("{}\n", encoding="utf-8")
    bundle = build_bundle(decisions_csv=decisions, cases_csv=cases, results_jsonl=results,
                          search_roots=[tmp_path])
    assert bundle["status"] == "BLOCKED_MISSING_HISTORICAL_EVIDENCE"
    assert bundle["counterfactual_decisions_constructed"] is False
    assert bundle["network_calls"] == {"provider": 0, "world": 0, "evaluator": 0}
    assert len([x for x in bundle["missing_evidence"]
                if x["kind"] == "complete_original_strategy_record"]) == 3
    assert all("record" not in case for case in bundle["cases"])
