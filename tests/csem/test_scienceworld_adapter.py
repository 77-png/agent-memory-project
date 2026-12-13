import unittest

from csem.schema import SchemaError
from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
from csem.scienceworld_contract import parse_scienceworld_contract, compare_scienceworld_contracts


class FakeWorld:
    def __init__(self): self.closed = False; self.score = 0
    def reset(self): return "You are in a lab.", {"taskDesc": "Boil the water.", "score": 0}
    def taskdescription(self): return "Boil the water."
    def get_valid_action_object_combinations(self): return ["look around", "inventory"]
    def step(self, action):
        if action == "look around": return "A lab.", 0, False, {"score": 0, "valid": True}
        return "Unknown action.", 0, True, {"score": 0, "valid": False}
    def close(self): self.closed = True


class ScienceWorldAdapterTests(unittest.TestCase):
    def test_actor_visible_lifecycle_and_score_not_done_is_success(self):
        world = FakeWorld()
        adapter = ScienceWorldBenchmarkAdapter(lambda *_: world, seed=0)
        handle = adapter.open_task("boil:1", 0, "run")
        self.assertEqual(adapter.reset(handle), "You are in a lab.")
        self.assertIn("look around", adapter.admissible_actions(handle))
        adapter.step(handle, "look around")
        final = adapter.step(handle, "bad")
        self.assertTrue(final.done)
        self.assertFalse(final.valid)
        self.assertFalse(adapter.task_success("boil:1", "run").success)
        wire = adapter.to_episode_envelope(handle).to_dict()
        self.assertNotIn("score", str(wire).lower())
        adapter.close(handle)
        self.assertTrue(world.closed)

    def test_contract_gate(self):
        clean = parse_scienceworld_contract("boil", "Boil the water.")
        same = parse_scienceworld_contract("melt", "Melt the ice.")
        other = parse_scienceworld_contract("power-component", "Power the lamp.")
        self.assertEqual(compare_scienceworld_contracts(clean, same,
            evidence_status="source_supported").status, "Compatible")
        self.assertEqual(compare_scienceworld_contracts(clean, other,
            evidence_status="source_supported").status, "Conflict")
        self.assertEqual(compare_scienceworld_contracts(clean, same,
            evidence_status="unknown").status, "Unknown")

    def test_evaluation_unavailable_before_terminal(self):
        adapter = ScienceWorldBenchmarkAdapter(lambda *_: FakeWorld())
        handle = adapter.open_task("boil:1", 0, "run")
        adapter.reset(handle)
        with self.assertRaises(SchemaError): adapter.task_success("boil:1", "run")


if __name__ == "__main__": unittest.main()
