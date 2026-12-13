"""Actor-visible AppWorld adaptation of ReasoningBank (offline/provider injected)."""
from dataclasses import dataclass
import hashlib
import json
import time
from typing import Protocol

from .schema import BankEntry, MemoryItem, ProxyJudgment, canonical, trajectory_digest
from .store import AppendOnlyBank


FORBIDDEN_KEYS = {"official_success", "official_score", "reward", "reference_answer",
                  "ground_truth", "tracker", "pass_count", "fail_count"}
RELEVANCE_INSTRUCTION = ("Before acting, assess whether each retrieved memory is relevant to the current task. "
                         "Use only relevant guidance and do not copy task-specific values.")


class ReasoningBankStorageCapacity(RuntimeError):
    def __init__(self, attempted_bytes: int, limit_bytes: int):
        super().__init__("ReasoningBank storage budget exceeded")
        self.attempted_bytes = attempted_bytes
        self.limit_bytes = limit_bytes


class Judge(Protocol):
    def judge(self, public_query: str, actor_visible_trajectory: tuple[dict, ...]) -> ProxyJudgment: ...


class Extractor(Protocol):
    def extract(self, public_query: str, actor_visible_trajectory: tuple[dict, ...],
                judgment: ProxyJudgment) -> tuple[MemoryItem, ...]: ...


class Embedder(Protocol):
    model_id: str
    def embed(self, text: str, task_type: str) -> tuple[float, ...]: ...


def _assert_actor_visible(value):
    if isinstance(value, dict):
        bad = FORBIDDEN_KEYS.intersection(value)
        if bad:
            raise ValueError("Non-actor-visible fields: " + ",".join(sorted(bad)))
        for child in value.values(): _assert_actor_visible(child)
    elif isinstance(value, (list, tuple)):
        for child in value: _assert_actor_visible(child)
    elif value is not None and type(value) not in (str, int, float, bool):
        raise ValueError("Unsupported trajectory value")


@dataclass(frozen=True)
class RBConfig:
    top_k: int = 1
    memory_tokens: int = 4000
    storage_bytes: int = 262144
    min_similarity: float | None = None
    judge_model: str = "deepseek-flash"
    extractor_model: str = "deepseek-flash"
    embedding_model: str = "BAAI/bge-m3"

    def __post_init__(self):
        if type(self.top_k) is not int or not 1 <= self.top_k <= 10:
            raise ValueError("Invalid top-k")
        if type(self.memory_tokens) is not int or self.memory_tokens <= 0:
            raise ValueError("Invalid memory token budget")
        if type(self.storage_bytes) is not int or self.storage_bytes < 4096:
            raise ValueError("Invalid storage budget")
        if self.min_similarity is not None and (type(self.min_similarity) is not float or
                                                not -1 <= self.min_similarity <= 1):
            raise ValueError("Invalid similarity threshold")


class ReasoningBankAdapter:
    """The official score is intentionally absent from this API."""
    def __init__(self, owner, judge, extractor, embedder, count_text, config=RBConfig(), bank=None):
        if not callable(count_text): raise ValueError("count_text must be callable")
        self.owner, self.judge, self.extractor, self.embedder = owner, judge, extractor, embedder
        self.count_text, self.config = count_text, config
        self.bank = bank or AppendOnlyBank(owner)
        self.meter = []

    def _timed(self, role, fn, *args):
        started = time.perf_counter(); result = fn(*args)
        self.meter.append({"role": role, "calls": 1, "latency_seconds": float(time.perf_counter()-started)})
        return result

    def update(self, task_id, public_query, actor_visible_trajectory):
        if type(task_id) is not str or not task_id.strip() or type(public_query) is not str or not public_query.strip():
            raise ValueError("Missing public task identity")
        if type(actor_visible_trajectory) is not tuple or not actor_visible_trajectory:
            raise ValueError("Trajectory must be a non-empty tuple")
        _assert_actor_visible(actor_visible_trajectory)
        judgment = self._timed("judge", self.judge.judge, public_query, actor_visible_trajectory)
        if not isinstance(judgment, ProxyJudgment): raise TypeError("Judge returned invalid type")
        if judgment.status == "unknown":
            return {"stored": False, "status": "unknown", "reason": judgment.rationale}
        items = self._timed("extraction", self.extractor.extract, public_query,
                            actor_visible_trajectory, judgment)
        if type(items) is not tuple or not 1 <= len(items) <= 3 or not all(isinstance(x, MemoryItem) for x in items):
            raise ValueError("Extractor must return 1-3 strict memory items")
        embedding = self._timed("embedding", self.embedder.embed, public_query, "RETRIEVAL_DOCUMENT")
        if type(embedding) is not tuple: raise TypeError("Embedder must return tuple[float, ...]")
        digest = trajectory_digest(public_query, actor_visible_trajectory)
        entry = BankEntry(entry_id=hashlib.sha256((task_id+digest).encode()).hexdigest(), task_id=task_id,
                          public_query=public_query, actor_visible_trajectory=actor_visible_trajectory,
                          trajectory_sha256=digest, judgment=judgment,
                          memory_items=items, query_embedding=embedding, sequence=len(self.bank.entries))
        self.bank.append(entry)
        attempted_bytes = len(self.snapshot().encode("utf-8"))
        if attempted_bytes > self.config.storage_bytes:
            self.bank._entries.pop()
            raise ReasoningBankStorageCapacity(attempted_bytes, self.config.storage_bytes)
        return {"stored": True, "status": judgment.status, "entry_id": entry.entry_id,
                "items": len(items), "trajectory_sha256": digest}

    def retrieve_audited(self, public_query, clip=None):
        if type(public_query) is not str or not public_query.strip(): raise ValueError("Invalid query")
        embedding = self._timed("embedding", self.embedder.embed, public_query, "RETRIEVAL_QUERY")
        matches = self.bank.retrieve(embedding, self.config.top_k, self.config.min_similarity)
        units = []
        for match in matches:
            for item in match.entry.memory_items:
                units.append((f"## {item.title}\nWhen useful: {item.description}\n{item.content}",
                              match.entry.entry_id, match.score))
        selected=[]; used=self.count_text(RELEVANCE_INSTRUCTION) if units else 0
        if type(used) is not int or used < 0: raise TypeError("Text token counter returned invalid value")
        for text, entry_id, score in units:
            cost=self.count_text(text)
            if type(cost) is not int or cost < 0: raise TypeError("Text token counter returned invalid value")
            if used+cost > self.config.memory_tokens: continue
            selected.append((text, entry_id, score));used += cost
        context=(RELEVANCE_INSTRUCTION+"\n\n"+"\n\n".join(x[0] for x in selected)) if selected else ""
        audit={"method":"ReasoningBank Adapted Paper Baseline", "retrieved_entries":len(matches),
               "available_items":len(units), "injected_items":len(selected), "tokens":used if selected else 0,
               "top_k":self.config.top_k, "embedding_model":self.embedder.model_id,
               "selected":[{"entry_id":x[1],"score":x[2]} for x in selected],
               "complete_units_only":True, "continue_base_agent":True}
        return context, audit

    def snapshot(self): return self.bank.snapshot()

    @classmethod
    def restore(cls, wire, owner, judge, extractor, embedder, count_text, config=RBConfig()):
        return cls(owner, judge, extractor, embedder, count_text, config,
                   AppendOnlyBank.restore(wire, owner))
