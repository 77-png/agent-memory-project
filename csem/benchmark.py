"""Environment-neutral benchmark lifecycle and Actor-visible episode envelope."""
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import re

from .evidence import ActorView, Source
from .schema import canonical, digest, require
from .trajectory import BridgedTrajectory, bridge_learning_view


_ID = re.compile(r"[A-Za-z0-9_.:-]+\Z")


@dataclass(frozen=True)
class EnvelopeEvidence:
    source_id: str
    task_id: str
    kind: str
    content: str
    step: int
    location: str
    source_hash: str

    def __post_init__(self):
        source = Source(self.source_id, self.task_id, self.kind, self.content, self.step)
        require(type(self.location) is str and bool(self.location), "Missing evidence location")
        require(self.source_hash == source.digest(), "Episode evidence hash mismatch")

    def to_source(self):
        return Source(self.source_id, self.task_id, self.kind, self.content, self.step)

    @classmethod
    def from_source(cls, source, location):
        """Construct evidence from the canonical Source digest contract."""
        require(isinstance(source, Source), "Invalid evidence source")
        return cls(source.id, source.task_id, source.kind, source.content,
                   source.step, location, source.digest())


@dataclass(frozen=True)
class EnvelopeAction:
    step: int
    endpoints: tuple[str, ...]
    location: str
    action_sha256: str
    status: str
    executed: bool

    def __post_init__(self):
        require(type(self.step) is int and self.step > 0 and type(self.endpoints) is tuple
                and all(type(x) is str and bool(x) for x in self.endpoints), "Invalid envelope action")
        require(type(self.location) is str and bool(self.location) and self.status == "attempt_only"
                and type(self.executed) is bool, "Invalid action provenance")
        require(type(self.action_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", self.action_sha256),
                "Invalid action hash")


@dataclass(frozen=True)
class EpisodeEnvelope:
    """Normalized Actor-visible record; evaluator feedback is intentionally absent."""
    schema_version: str
    benchmark_id: str
    benchmark_version: str
    task_id: str
    instruction: str
    task_source_id: str
    evidence: tuple[EnvelopeEvidence, ...]
    actions: tuple[EnvelopeAction, ...]
    omitted_steps: tuple[int, ...]
    feedback: tuple[EnvelopeEvidence, ...]
    record_hash: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        require(self.schema_version == "csem-episode-envelope-v1", "Unsupported episode envelope")
        require(type(self.benchmark_id) is str and re.fullmatch(r"[a-z][a-z0-9_-]*", self.benchmark_id),
                "Invalid benchmark identity")
        require(type(self.benchmark_version) is str and bool(self.benchmark_version)
                and type(self.task_id) is str and bool(self.task_id)
                and type(self.instruction) is str and bool(self.instruction), "Invalid episode identity")
        require(type(self.evidence) is tuple and bool(self.evidence)
                and all(isinstance(x, EnvelopeEvidence) for x in self.evidence), "Invalid episode evidence")
        require(type(self.actions) is tuple and all(isinstance(x, EnvelopeAction) for x in self.actions)
                and type(self.omitted_steps) is tuple and all(type(x) is int and x > 0 for x in self.omitted_steps),
                "Invalid episode trajectory")
        require(type(self.feedback) is tuple and all(isinstance(x, EnvelopeEvidence) for x in self.feedback),
                "Invalid episode feedback")
        require(type(self.record_hash) is str and re.fullmatch(r"[0-9a-f]{64}", self.record_hash),
                "Invalid episode record hash")
        require(type(self.metadata) is dict, "Invalid episode metadata")
        canonical(self.metadata)
        sources = {x.source_id: x for x in self.evidence}
        require(self.task_source_id in sources and sources[self.task_source_id].kind == "public_task"
                and sources[self.task_source_id].content == self.instruction, "Missing public task source")
        require(tuple(x for x in self.evidence if x.kind == "public_observation") == self.feedback,
                "Feedback must be exactly the consumed public observations")

    @classmethod
    def from_appworld_learning_view(cls, legacy_envelope, namespace, benchmark_version="appworld-v11.1"):
        bridged = bridge_learning_view(legacy_envelope, namespace)
        return cls.from_bridged("appworld", benchmark_version, bridged,
                                metadata={"source_policy": "actor-seen-v1", "legacy_bridge": True})

    @classmethod
    def from_bridged(cls, benchmark_id, benchmark_version, bridged, metadata=None):
        require(isinstance(bridged, BridgedTrajectory), "Invalid bridged trajectory")
        by_id = {x["source_id"]: x for x in bridged.provenance}
        evidence = tuple(EnvelopeEvidence(s.id, s.task_id, s.kind, s.content, s.step,
            by_id[s.id]["location"], s.digest()) for s in bridged.view.sources)
        actions = tuple(EnvelopeAction(a["historical_step"], tuple(a["endpoints"]), a["location"],
            a["action_sha256"], a["status"], a["executed"]) for a in bridged.actions)
        task = bridged.view.get(bridged.task_source_id)
        return cls("csem-episode-envelope-v1", benchmark_id, benchmark_version, task.task_id,
                   task.content, bridged.task_source_id, evidence, actions, bridged.omitted_steps,
                   tuple(x for x in evidence if x.kind == "public_observation"), bridged.record_hash,
                   dict(metadata or {}))

    def to_bridged(self):
        sources = tuple(x.to_source() for x in self.evidence)
        view = ActorView(sources, frozenset(x.id for x in sources))
        provenance = tuple(dict(source_id=x.source_id, source_hash=x.source_hash,
            record_sha256=self.record_hash, location=x.location, historical_step=x.step) for x in self.evidence)
        actions = tuple(dict(historical_step=x.step, endpoints=list(x.endpoints), location=x.location,
            action_sha256=x.action_sha256, status=x.status, executed=x.executed) for x in self.actions)
        return BridgedTrajectory(view, self.task_source_id, provenance, self.omitted_steps,
                                 self.record_hash, actions)

    def to_dict(self):
        return asdict(self)

    def digest(self):
        return digest(self.to_dict())


@dataclass
class EpisodeHandle:
    benchmark_id: str
    task_id: str
    seed: int
    run_id: str
    native: object
    owner: object
    closed: bool = False
    state: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationRecord:
    success: bool
    passed: int | None
    failed: int | None
    total: int | None
    report: object
    raw_tracker: object = field(compare=False, repr=False)


class BenchmarkAdapter(ABC):
    benchmark_id: str

    @abstractmethod
    def open_task(self, task_id, seed, run_id): ...

    @abstractmethod
    def reset(self, handle): ...

    @abstractmethod
    def step(self, handle, action): ...

    @abstractmethod
    def observe(self, handle): ...

    @abstractmethod
    def task_success(self, task_id, run_id): ...

    @abstractmethod
    def close(self, handle, exc_type=None, exc=None, traceback=None): ...


class AppWorldBenchmarkAdapter(BenchmarkAdapter):
    """Dependency-injected AppWorld lifecycle; importing it imports no AppWorld package."""
    benchmark_id = "appworld"

    def __init__(self, world_factory, official_evaluator, *, benchmark_version="appworld-v11.1", seed=None):
        require(callable(world_factory) and callable(official_evaluator), "Invalid AppWorld dependencies")
        require(type(benchmark_version) is str and bool(benchmark_version)
                and (seed is None or type(seed) is int), "Invalid AppWorld adapter config")
        self.world_factory, self.official_evaluator = world_factory, official_evaluator
        self.benchmark_version, self.seed = benchmark_version, seed

    def open_task(self, task_id, seed, run_id):
        require(type(task_id) is str and bool(task_id) and type(seed) is int
                and type(run_id) is str and bool(run_id), "Invalid AppWorld task reference")
        require(self.seed is None or seed == self.seed, "AppWorld seed drift")
        owner = self.world_factory(task_id, run_id)
        native = owner.__enter__() if callable(getattr(owner, "__enter__", None)) else owner
        return EpisodeHandle(self.benchmark_id, task_id, seed, run_id, native, owner)

    def reset(self, handle):
        self._active(handle)
        method = getattr(handle.native, "reset", None)
        return method() if callable(method) else self.observe(handle)

    def step(self, handle, action):
        self._active(handle)
        method = getattr(handle.native, "step", None) or getattr(handle.native, "execute", None)
        require(callable(method), "AppWorld world has no step/execute interface")
        return method(action)

    def observe(self, handle):
        self._active(handle)
        value = getattr(handle.native, "observation", None)
        if callable(value):
            value = value()
        return value

    def native_world(self, handle):
        self._active(handle)
        return handle.native

    def task_success(self, task_id, run_id):
        tracker, report = self.official_evaluator(task_id, run_id)
        success = bool(tracker.success)
        return EvaluationRecord(success, getattr(tracker, "pass_count", None),
            getattr(tracker, "fail_count", None), getattr(tracker, "num_tests", None), report, tracker)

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

    @contextmanager
    def native_world_context(self, task_id, run_id):
        seed = self.seed if self.seed is not None else 0
        handle = self.open_task(task_id, seed, run_id)
        try:
            yield self.native_world(handle)
        except BaseException as exc:
            self.close(handle, type(exc), exc, exc.__traceback__)
            raise
        else:
            self.close(handle)

    def evaluate_legacy(self, task_id, run_id):
        result = self.task_success(task_id, run_id)
        return result.raw_tracker, result.report

    @staticmethod
    def _active(handle):
        require(isinstance(handle, EpisodeHandle) and handle.benchmark_id == "appworld" and not handle.closed,
                "Inactive or foreign AppWorld episode")

