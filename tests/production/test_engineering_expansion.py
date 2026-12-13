import json
from pathlib import Path
import tempfile
import unittest

from csem.schema import SchemaError
from m6_memory_runner.engineering_expansion import TASK_IDS, TASK_STREAMS, PROTOCOL_ID
from m6_memory_runner.engineering_expansion_authorization import validate_pre_authorization_contract
from m6_memory_runner.runtime_config import BASELINE_METHODS


ROOT = Path(__file__).resolve().parents[2]


def source_manifest():
    source = json.loads((ROOT / "configs/m6_unified_baseline_pre_authorization_v3.json").read_text(encoding="utf-8"))
    source.update({
        "manifest_version": "m6-engineering-expansion-v2-preauthorization",
        "protocol_id": PROTOCOL_ID, "status": "READY_TO_REQUEST_AUTHORIZATION",
        "real_execution_authorized": False, "authorization": None,
        "methods": list(BASELINE_METHODS), "task_ids": list(TASK_IDS),
        "task_streams": [list(x) for x in TASK_STREAMS], "seeds": [0],
        "task_execution_cap": 60, "experiment_actor_call_cap": 1440,
        "experiment_aggregate_call_cap": 1680, "per_task_usd": .03,
        "per_method_usd": .60, "experiment_total_usd": 1.80,
        "automatic_retry": False,
    })
    return source


class EngineeringExpansionTests(unittest.TestCase):
    def test_frozen_matrix(self):
        self.assertEqual(len(TASK_IDS), 20)
        self.assertEqual(len(TASK_STREAMS), 7)
        self.assertEqual(len(TASK_IDS) * len(BASELINE_METHODS), 60)
        self.assertEqual(len(set(TASK_IDS)), 20)

    def test_contract_accepts_exact_scope(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "source.json"
            path.write_text(json.dumps(source_manifest()), encoding="utf-8")
            import hashlib
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(validate_pre_authorization_contract(path, digest)["task_execution_cap"], 60)

    def test_budget_increase_rejected(self):
        for key, value in (("experiment_total_usd", 1.81), ("per_method_usd", .61),
                           ("task_execution_cap", 61), ("experiment_actor_call_cap", 1441)):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as td:
                data = source_manifest(); data[key] = value
                path = Path(td) / "source.json"; path.write_text(json.dumps(data), encoding="utf-8")
                import hashlib
                with self.assertRaises(SchemaError):
                    validate_pre_authorization_contract(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_task_or_method_drift_rejected(self):
        for key, value in (("task_ids", list(reversed(TASK_IDS))),
                           ("methods", ["No Memory", "CSEM Full"])):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as td:
                data = source_manifest(); data[key] = value
                path = Path(td) / "source.json"; path.write_text(json.dumps(data), encoding="utf-8")
                import hashlib
                with self.assertRaises(SchemaError):
                    validate_pre_authorization_contract(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_no_retry_and_single_seed(self):
        data = source_manifest()
        self.assertFalse(data["automatic_retry"])
        self.assertEqual(data["seeds"], [0])


if __name__ == "__main__":
    unittest.main()
