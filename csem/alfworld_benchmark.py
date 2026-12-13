"""Dependency-injected ALFWorld placement lifecycle and Actor-visible bridge."""
from dataclasses import dataclass
import re

from .benchmark import (BenchmarkAdapter, EpisodeHandle, EnvelopeAction,
                        EnvelopeEvidence, EpisodeEnvelope, EvaluationRecord)
from .evidence import Source
from .schema import canonical, digest, require


@dataclass(frozen=True)
class ALFWorldStep:
    observation: str
    terminated: bool


def _public_observation(value):
    require(type(value) is str and bool(value.strip()), "Malformed ALFWorld observation")
    return value


def _public_task_family(public_goal):
    value = public_goal.strip().lower()
    if value.startswith(("clean ", "cool ", "heat ", "put a clean ", "put a cool ",
                         "put a hot ")):
        return "state_transformation"
    return "placement"


def _action_endpoint(action):
    verb = action.strip().split(maxsplit=1)[0].lower() if action.strip() else ""
    mapping = {
        "take": "get_object", "pick": "get_object", "put": "place", "place": "place",
        "move": "place", "clean": "clean_object", "cool": "cool_object", "heat": "heat_object",
        "look": "show_scene", "examine": "show_object", "inventory": "show_inventory",
        "go": "get_location", "open": "get_receptacle", "close": "get_receptacle",
    }
    return "apis.alfworld." + mapping.get(verb, "attempt_" + re.sub(r"[^a-z0-9_]", "_", verb or "unknown"))


class ALFWorldBenchmarkAdapter(BenchmarkAdapter):
    """Wrap an ALFWorld-like environment without importing ALFWorld at module load."""
    benchmark_id = "alfworld"

    def __init__(self, environment_factory, evaluator, *, benchmark_version="alfworld-2.1.1", seed=None):
        require(callable(environment_factory) and callable(evaluator), "Invalid ALFWorld dependencies")
        require(type(benchmark_version) is str and bool(benchmark_version)
                and (seed is None or type(seed) is int), "Invalid ALFWorld adapter config")
        self.environment_factory, self.evaluator = environment_factory, evaluator
        self.benchmark_version, self.seed = benchmark_version, seed

    def open_task(self, task_id, seed, run_id):
        require(type(task_id) is str and bool(task_id) and type(seed) is int
                and type(run_id) is str and bool(run_id), "Invalid ALFWorld task reference")
        require(self.seed is None or self.seed == seed, "ALFWorld seed drift")
        owner = self.environment_factory(task_id, seed, run_id)
        native = owner.__enter__() if callable(getattr(owner, "__enter__", None)) else owner
        return EpisodeHandle(self.benchmark_id, task_id, seed, run_id, native, owner,
                             state={"observation": None, "initial_observation": None,
                                    "terminated": False, "steps": []})

    @staticmethod
    def _active(handle):
        require(isinstance(handle, EpisodeHandle) and handle.benchmark_id == "alfworld"
                and not handle.closed, "Inactive or foreign ALFWorld episode")

    def reset(self, handle):
        self._active(handle)
        result = handle.native.reset()
        observation = result[0] if isinstance(result, tuple) else result
        observation = _public_observation(observation)
        handle.state.update(observation=observation, initial_observation=observation,
                            terminated=False, steps=[])
        return observation

    def step(self, handle, action):
        self._active(handle)
        require(type(action) is str and bool(action.strip()), "Invalid ALFWorld action")
        result = handle.native.step(action)
        require(type(result) is tuple and len(result) in (4, 5), "Unsupported ALFWorld step result")
        if len(result) == 4:
            observation, _reward, terminated, _info = result
        else:
            observation, _reward, terminated, truncated, _info = result
            terminated = bool(terminated or truncated)
        observation = _public_observation(observation)
        step = len(handle.state["steps"]) + 1
        handle.state["steps"].append({"step": step, "action": action, "observation": observation})
        handle.state.update(observation=observation, terminated=bool(terminated))
        return ALFWorldStep(observation, bool(terminated))

    def observe(self, handle):
        self._active(handle)
        return handle.state["observation"]

    def terminated(self, handle):
        self._active(handle)
        return handle.state["terminated"]

    def task_success(self, task_id, run_id):
        result = self.evaluator(task_id, run_id)
        if isinstance(result, EvaluationRecord):
            return result
        success = bool(result[0] if isinstance(result, tuple) else result)
        report = result[1] if isinstance(result, tuple) and len(result) > 1 else None
        return EvaluationRecord(success, None, None, None, report, result)

    def to_episode_envelope(self, handle, public_goal):
        self._active(handle)
        require(type(public_goal) is str and bool(public_goal.strip()), "Missing public ALFWorld goal")
        task_source = Source("alf_goal_" + digest([handle.task_id, public_goal])[:20],
                             handle.task_id, "public_task", public_goal, 0)
        evidence = [EnvelopeEvidence(task_source.id, task_source.task_id, task_source.kind,
                    task_source.content, 0, "alfworld.reset.goal", task_source.digest())]
        initial = _public_observation(handle.state.get("initial_observation"))
        initial_source = Source(
            "alf_obs_" + digest([handle.task_id, 0, initial])[:20], handle.task_id,
            "public_observation", initial, 0)
        evidence.append(EnvelopeEvidence(initial_source.id, initial_source.task_id,
            initial_source.kind, initial_source.content, 0, "alfworld.reset.observation",
            initial_source.digest()))
        actions = []
        for item in handle.state["steps"]:
            source = Source("alf_obs_" + digest([handle.task_id, item["step"], item["observation"]])[:20],
                            handle.task_id, "public_observation", item["observation"], item["step"])
            evidence.append(EnvelopeEvidence(source.id, source.task_id, source.kind, source.content,
                source.step, f"alfworld.steps[{item['step'] - 1}].observation", source.digest()))
            actions.append(EnvelopeAction(item["step"], (_action_endpoint(item["action"]),),
                f"alfworld.steps[{item['step'] - 1}].action", digest(item["action"]), "attempt_only", True))
        record_hash = digest({"task_id": handle.task_id, "goal_hash": task_source.digest(),
                              "actions": [x.action_sha256 for x in actions],
                              "observations": [x.source_hash for x in evidence[1:]]})
        return EpisodeEnvelope("csem-episode-envelope-v1", "alfworld", self.benchmark_version,
            handle.task_id, public_goal, task_source.id, tuple(evidence), tuple(actions), (),
            tuple(evidence[1:]), record_hash,
            {"source_policy": "actor-visible-goal-action-observation-v1",
             "task_family": _public_task_family(public_goal)})

    def close(self, handle, exc_type=None, exc=None, traceback=None):
        require(isinstance(handle, EpisodeHandle) and not handle.closed, "Episode already closed")
        try:
            exit_method = getattr(handle.owner, "__exit__", None)
            if callable(exit_method):
                exit_method(exc_type, exc, traceback)
            else:
                close_method = getattr(handle.native, "close", None)
                if callable(close_method):
                    close_method()
        finally:
            handle.closed = True
