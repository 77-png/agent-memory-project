import json
from pathlib import Path
import unittest

from tools.alfworld_runtime_preflight import (
    HIDDEN_SENTINEL_KEY,
    choose_safe_action,
    extract_public_goal,
    public_info_summary,
    select_development_tasks,
)


class ALFWorldRuntimePreflightToolTests(unittest.TestCase):
    def test_extracts_only_printed_goal(self):
        observation = "Room description.\n\nYour task is to: put some candle on toilet.\n"
        self.assertEqual(extract_public_goal(observation), "put some candle on toilet.")
        self.assertIsNone(extract_public_goal({"hidden": "goal"}))

    def test_safe_probe_never_falls_back_to_arbitrary_mutation(self):
        self.assertEqual(choose_safe_action(["take book", "inventory", "look"]), "look")
        self.assertEqual(choose_safe_action(["take book", "inventory"]), "inventory")
        self.assertIsNone(choose_safe_action(["take book", "put book in desk"]))

    def test_info_summary_does_not_serialize_values(self):
        info = {"admissible_commands": ["look"], "expert_plan": ["secret"],
                HIDDEN_SENTINEL_KEY: "secret-sentinel"}
        summary = public_info_summary(info)
        self.assertEqual(summary["admissible_action_count"], 1)
        wire = json.dumps(summary)
        self.assertNotIn("secret-sentinel", wire)
        self.assertNotIn('"secret"', wire)

    def test_selects_exposed_train_development_tasks(self):
        single, two = select_development_tasks(Path("."))
        self.assertIn("/train/pick_and_place_simple-", str(single).replace("\\", "/"))
        self.assertIn("/train/pick_two_obj_and_place-", str(two).replace("\\", "/"))


if __name__ == "__main__":
    unittest.main()
