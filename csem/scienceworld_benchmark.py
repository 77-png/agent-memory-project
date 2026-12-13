"""ScienceWorld binding for the environment-neutral benchmark interface."""
from dataclasses import dataclass

from .benchmark import (BenchmarkAdapter, EpisodeHandle, EnvelopeAction,
                        EnvelopeEvidence, EpisodeEnvelope, EvaluationRecord)
from .evidence import Source
from .schema import digest, require

def _action_endpoint(action):
    verb = action.strip().split(maxsplit=1)[0].lower() if action.strip() else "unknown"
    safe = "".join(ch if ch.isalnum() else "_" for ch in verb)
    return "apis.scienceworld." + (safe or "unknown")


@dataclass(frozen=True)
class ScienceWorldStep:
    observation: str
    reward: float
    done: bool
    score: float
    valid: bool | None


class ScienceWorldBenchmarkAdapter(BenchmarkAdapter):
    benchmark_id = "scienceworld"

    def __init__(self, environment_factory, *, benchmark_version="scienceworld-1.2.3", seed=None):
        require(callable(environment_factory), "Invalid ScienceWorld environment factory")
        self.environment_factory = environment_factory
        self.benchmark_version = benchmark_version
        self.seed = seed
        self._evaluations = {}

    def open_task(self, task_id, seed, run_id):
        require(type(task_id) is str and ":" in task_id and type(seed) is int and type(run_id) is str,
                "Invalid ScienceWorld task identity")
        require(self.seed is None or seed == self.seed, "ScienceWorld seed drift")
        owner = self.environment_factory(task_id, seed, run_id)
        native = owner.__enter__() if callable(getattr(owner, "__enter__", None)) else owner
        return EpisodeHandle(self.benchmark_id, task_id, seed, run_id, native, owner,
            state={"observation": None, "goal": None, "steps": [], "done": False,
                   "score": 0.0, "valid_actions": ()})

    @staticmethod
    def _active(handle):
        require(isinstance(handle, EpisodeHandle) and handle.benchmark_id == "scienceworld"
                and not handle.closed, "Inactive or foreign ScienceWorld episode")

    def reset(self, handle):
        self._active(handle)
        observation, info = handle.native.reset()
        require(type(observation) is str and type(info) is dict, "Invalid ScienceWorld reset")
        goal = info.get("taskDesc") or handle.native.taskdescription()
        require(type(goal) is str and bool(goal.strip()), "Missing public ScienceWorld goal")
        actions = tuple(handle.native.get_valid_action_object_combinations())
        handle.state.update(observation=observation, goal=goal, steps=[], done=False,
                            score=float(info.get("score", 0.0)), native_moves=info.get("moves"),
                            valid_actions=actions)
        return observation

    def admissible_actions(self, handle):
        self._active(handle)
        return tuple(handle.native.get_valid_action_object_combinations())

    def step(self, handle, action):
        self._active(handle)
        require(type(action) is str and bool(action.strip()), "Invalid ScienceWorld action")
        pre_step_actions = tuple(handle.native.get_valid_action_object_combinations())
        action_was_admissible = action in pre_step_actions
        observation, reward, done, info = handle.native.step(action)
        require(type(observation) is str and type(info) is dict, "Invalid ScienceWorld step")
        native_valid = info.get("valid")
        if type(native_valid) is not bool:
            native_valid = None
        score = float(info.get("score", handle.state["score"]))
        row = {"step": len(handle.state["steps"]) + 1, "action": action,
               "observation": observation, "reward": float(reward), "done": bool(done),
               "score": score, "valid": action_was_admissible and native_valid is not False,
               "admissible_before_execution": action_was_admissible,
               "native_reported_valid": native_valid}
        handle.state["steps"].append(row)
        handle.state.update(observation=observation, done=bool(done), score=score,
                            native_moves=info.get("moves", handle.state.get("native_moves")),
                            valid_actions=tuple(handle.native.get_valid_action_object_combinations()))
        if done:
            # ScienceWorld completion alone is not success.  The official
            # normalized score is retained and success requires full score.
            self._evaluations[(handle.task_id, handle.run_id)] = EvaluationRecord(
                score >= 100.0, None, None, None,
                {"official_score": score, "done": True}, {"score": score, "done": True})
        return ScienceWorldStep(observation, float(reward), bool(done), score, row["valid"])

    def observe(self, handle):
        self._active(handle)
        return handle.state["observation"]

    def task_success(self, task_id, run_id):
        require((task_id, run_id) in self._evaluations, "ScienceWorld evaluation unavailable")
        return self._evaluations[(task_id, run_id)]

    def to_episode_envelope(self, handle):
        self._active(handle)
        goal = handle.state["goal"]
        task = Source("sw_goal_" + digest([handle.task_id, goal])[:20], handle.task_id,
                      "public_task", goal, 0)
        evidence = [EnvelopeEvidence.from_source(task, "scienceworld.reset.taskDesc")]
        actions = []
        for row in handle.state["steps"]:
            source = Source("sw_obs_" + digest([handle.task_id, row["step"], row["observation"]])[:20],
                            handle.task_id, "public_observation", row["observation"], row["step"])
            evidence.append(EnvelopeEvidence.from_source(
                source, f"scienceworld.steps[{row['step'] - 1}].observation"))
            actions.append(EnvelopeAction(row["step"], (_action_endpoint(row["action"]),),
                f"scienceworld.steps[{row['step'] - 1}].action", digest(row["action"]),
                "attempt_only", True))
        record_hash = digest({"task": handle.task_id, "goal": task.digest(),
                              "actions": [x.action_sha256 for x in actions],
                              "observations": [x.source_hash for x in evidence[1:]]})
        public_actions = [{"step": row["step"], "action": row["action"],
                           "action_sha256": digest(row["action"]),
                           "observation_source_id": evidence[index + 1].source_id,
                           "observation_sha256": evidence[index + 1].source_hash,
                           "admissible_before_execution": row["admissible_before_execution"],
                           "native_reported_valid": row["native_reported_valid"]}
                          for index, row in enumerate(handle.state["steps"])]
        return EpisodeEnvelope("csem-episode-envelope-v1", self.benchmark_id, self.benchmark_version,
            handle.task_id, goal, task.id, tuple(evidence), tuple(actions), (), tuple(evidence[1:]),
            record_hash, {"source_policy": "actor-visible-task-action-observation-v1",
                          "executed_public_actions": public_actions})

    def close(self, handle, exc_type=None, exc=None, traceback=None):
        require(isinstance(handle, EpisodeHandle) and not handle.closed, "Episode already closed")
        try:
            exit_method = getattr(handle.owner, "__exit__", None)
            if callable(exit_method):
                exit_method(exc_type, exc, traceback)
            else:
                handle.native.close()
        finally:
            handle.closed = True

