"""Lazy native TextWorld binding for the ALFWorld Production runner."""
from pathlib import Path
import json

from csem.schema import require
from .alfworld_production_runner import ActorWorldSession, TaskSpec, sha256_file


class NativeALFWorldFactory:
    def __init__(self, cache_root, max_steps, cache_revision="2.1.1"):
        self.cache_root = Path(cache_root)
        self.max_steps = max_steps
        self.cache_revision = cache_revision
        self.sessions = []
        require(type(max_steps) is int and max_steps > 0, "Invalid native World step cap")

    def resolve_task_files(self, task):
        require(isinstance(task, TaskSpec), "Invalid native task")
        # The ALFWorld cache is normally ~/.cache/alfworld/json_<revision>.
        # Accept either that revision directory or its parent, but never search
        # other revisions or the filesystem generally.
        revision_name = "json_" + self.cache_revision
        base = (self.cache_root / revision_name
                if self.cache_root.name != revision_name else self.cache_root)
        gamefile = base / task.task_id
        trajectory = gamefile.parent / "traj_data.json"
        initial_state = gamefile.parent / "initial_state.pddl"
        rows = {"gamefile": gamefile, "trajectory": trajectory,
                "initial_state": initial_state}
        missing = {name: {"path": str(path), "exists": path.exists(),
                          "is_file": path.is_file()}
                   for name, path in rows.items() if not path.is_file()}
        require(not missing, "Native task file resolution failed: " + json.dumps({
            "stage": "resolve_task_files", "configured_cache_root": str(self.cache_root),
            "resolved_revision_root": str(base), "task_id": task.task_id,
            "missing": missing}, sort_keys=True))
        require(sha256_file(gamefile) == task.gamefile_sha256
                and sha256_file(trajectory) == task.trajectory_sha256
                and sha256_file(initial_state) == task.initial_state_sha256,
                "Native task file hash mismatch: " + json.dumps({
                    "stage": "verify_task_hashes", "task_id": task.task_id,
                    "gamefile": str(gamefile), "trajectory": str(trajectory),
                    "initial_state": str(initial_state)}, sort_keys=True))
        return gamefile, trajectory, initial_state

    def __call__(self, task):
        gamefile, trajectory, initial_state = self.resolve_task_files(task)

        # Imports and simulator initialization occur only after the caller has
        # validated the non-authorized/authorized experiment contract.
        import textworld
        import textworld.gym
        from alfworld.info import ALFWORLD_DATA
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
        from alfworld.agents.utils.misc import add_task_to_grammar

        data_root = Path(ALFWORLD_DATA)
        game_logic = {
            "pddl_domain": (data_root / "logic" / "alfred.pddl").read_text(encoding="utf-8"),
            "grammar": (data_root / "logic" / "alfred.twl2").read_text(encoding="utf-8"),
        }
        # traj_data is required by the official environment grammar builder;
        # its contents are never returned to the Actor, Envelope, or memory.
        trajectory_data = json.loads(trajectory.read_text(encoding="utf-8"))
        game_logic["grammar"] = add_task_to_grammar(game_logic["grammar"], trajectory_data)
        request_infos = textworld.EnvInfos(
            won=True, admissible_commands=True, score=True, max_score=True)
        environment_id = textworld.gym.register_game(
            str(gamefile), request_infos, max_episode_steps=self.max_steps,
            wrappers=[AlfredDemangler()])
        session = ActorWorldSession(textworld.gym.make(environment_id))
        self.sessions.append(session)
        return session

