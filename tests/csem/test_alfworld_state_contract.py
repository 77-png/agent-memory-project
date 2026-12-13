import json
from pathlib import Path
import unittest

from csem.alfworld_state_contract import (
    ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY,
    compare_state_contracts,
    parse_state_transformation_public,
)
from csem.schema import SchemaError


class StateTransformationContractTests(unittest.TestCase):
    def test_fixture_is_development_actor_visible_only(self):
        data = json.loads(Path("fixtures/alfworld_state_transform_v1/cpu_cases.json").read_text())
        self.assertTrue(data["development_only"])
        self.assertTrue(data["actor_visible_only"])
        self.assertEqual(len(data["cases"]), 7)

    def test_clean_cool_heat_verb_forms(self):
        cases = (
            ("Clean some knife and put it in diningtable.", "clean", "clean"),
            ("Cool some mug and put it in coffeemachine.", "cool", "cool"),
            ("Heat some plate and put it in fridge.", "hot", "heat"),
        )
        for text, state, operation in cases:
            with self.subTest(text=text):
                parsed = parse_state_transformation_public(text)
                self.assertFalse(parsed.issues)
                self.assertEqual(parsed.get("transformation.required_state").value, state)
                self.assertEqual(parsed.get("transformation.operation").value, operation)
                self.assertEqual(parsed.get("placement.required_count").value, 1)

    def test_required_state_surface_form(self):
        parsed = parse_state_transformation_public("Put a hot bread in diningtable.")
        self.assertFalse(parsed.issues)
        self.assertEqual(parsed.get("transformation.operation").value, "heat")
        self.assertEqual(parsed.get("transformation.tool_type").value, "heating_appliance")

    def test_unknown_goal_does_not_guess_state(self):
        self.assertTrue(parse_state_transformation_public("Make a plate ready and store it.").issues)
        self.assertTrue(parse_state_transformation_public("Put a plate in fridge.").issues)

    def test_state_mismatch_is_conflict(self):
        old = parse_state_transformation_public("Heat some plate and put it in fridge.")
        now = parse_state_transformation_public("Cool some mug and put it in coffeemachine.")
        result = compare_state_contracts(old, now, precondition_evidence_status="source_supported")
        self.assertEqual(result.status, "Conflict")
        self.assertEqual(result.reasons, ("required_state_conflict",))

    def test_missing_public_precondition_is_unknown_not_compatible(self):
        old = parse_state_transformation_public("Clean some knife and put it in diningtable.")
        now = parse_state_transformation_public("Clean some ladle and put it in countertop.")
        result = compare_state_contracts(old, now, precondition_evidence_status="unknown")
        self.assertEqual(result.status, "Unknown")
        self.assertIn("current_tool_precondition_unconfirmed", result.reasons)

    def test_hidden_or_invalid_precondition_evidence_cannot_enable_transfer(self):
        old = parse_state_transformation_public("Heat some plate and put it in fridge.")
        now = parse_state_transformation_public("Heat some apple and put it in fridge.")
        invalid = compare_state_contracts(old, now, precondition_evidence_status="invalid")
        supported = compare_state_contracts(old, now, precondition_evidence_status="source_supported")
        self.assertEqual(invalid.status, "Unknown")
        self.assertEqual(supported.status, "Compatible")

    def test_registry_is_independent_and_versioned(self):
        parser = ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY.get("alfworld")
        self.assertEqual(parser.parser_id, "alfworld-state-transformation-contract-v1")
        self.assertFalse(parser.parse_public("Cool some mug and put it in coffeemachine.").issues)
        with self.assertRaises(SchemaError):
            ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY.parse("appworld", "public goal")


if __name__ == "__main__":
    unittest.main()
