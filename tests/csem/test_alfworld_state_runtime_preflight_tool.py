from pathlib import Path
import unittest

from tools.alfworld_state_runtime_preflight import select_state_development_tasks


class StateRuntimePreflightToolTests(unittest.TestCase):
    def test_selects_exposed_train_task_for_every_state(self):
        selected = select_state_development_tasks(Path("."))
        self.assertEqual(set(selected), {"clean", "cool", "heat"})
        for operation, path in selected.items():
            with self.subTest(operation=operation):
                self.assertIsNotNone(path)
                normalized = str(path).replace("\\", "/")
                self.assertIn("/train/", normalized)
                self.assertIn(f"pick_{operation}_then_place_in_recep-", normalized)


if __name__ == "__main__":
    unittest.main()
