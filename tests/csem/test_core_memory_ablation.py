import json
from pathlib import Path
import unittest

from tools.m6_core_memory_ablation import FIXTURE_DIR, run


class CoreMemoryAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run()
        cls.labels = {x["id"]: x for x in json.loads(
            (FIXTURE_DIR / "review_labels.json").read_text(encoding="utf-8"))}

    def rows(self, case_id):
        return [r for r in self.result["rows"] if r["case_id"] == case_id and r["method"] != "No Memory"]

    def test_runtime_inputs_do_not_contain_labels(self):
        wire = (FIXTURE_DIR / "scenarios.json").read_text(encoding="utf-8")
        self.assertNotIn("expected_status", wire)
        self.assertNotIn("expected_accept", wire)

    def test_all_reviewed_decisions(self):
        for case_id, label in self.labels.items():
            with self.subTest(case=case_id):
                rows = self.rows(case_id)
                self.assertEqual({r["decision_status"] for r in rows}, {label["expected_status"]})
                self.assertEqual({r["method"]: r["accepted"] for r in rows}, label["expected_accept"])

    def test_optional_evidence_gate_is_isolated(self):
        rows = {r["method"]: r for r in self.rows("dev_evidence_unknown")}
        self.assertFalse(rows["CSEM Full"]["accepted"])
        self.assertTrue(rows["CSEM without Evidence Validation"]["accepted"])
        self.assertFalse(rows["CSEM without Compatibility Gate"]["accepted"])
        self.assertIn("insufficient_historical_evidence", rows["CSEM without Evidence Validation"]["audit_reasons"])

    def test_optional_compatibility_gate_is_isolated(self):
        rows = {r["method"]: r for r in self.rows("dev_explicit_conflict")}
        self.assertFalse(rows["CSEM Full"]["accepted"])
        self.assertFalse(rows["CSEM without Evidence Validation"]["accepted"])
        self.assertTrue(rows["CSEM without Compatibility Gate"]["accepted"])
        self.assertTrue(any(x.startswith("constraint_conflict:") for x in rows["CSEM without Compatibility Gate"]["audit_reasons"]))

    def test_hard_stop_cannot_be_ablated(self):
        rows = self.rows("dev_unparsed_hard_stop")
        self.assertTrue(all(not r["accepted"] for r in rows))
        self.assertTrue(all("current_task_not_visible_or_unparsed" in r["audit_reasons"] for r in rows))

    def test_no_memory_reference_never_injects(self):
        rows = [r for r in self.result["rows"] if r["method"] == "No Memory"]
        self.assertTrue(rows)
        self.assertTrue(all(r["injection_count"] == 0 for r in rows))

    def test_fixture_is_not_claimed_as_task_success(self):
        self.assertFalse(self.result["task_success_measured"])
        self.assertFalse(self.result["official_evaluator_run"])
        self.assertFalse(self.result["fixtures_are_unseen_appworld_evidence"])
        self.assertTrue(self.result["effective_component_isolation"])


if __name__ == "__main__":
    unittest.main()
