"""Strict, provider-neutral schema for the AppWorld ReasoningBank adapter."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _text(value: Any, limit: int = 8192) -> bool:
    return type(value) is str and bool(value.strip()) and len(value) <= limit


@dataclass(frozen=True)
class MemoryItem:
    title: str
    description: str
    content: str

    def __post_init__(self):
        if not all(_text(x) for x in (self.title, self.description, self.content)):
            raise ValueError("Invalid ReasoningBank memory item")

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) != {"title", "description", "content"}:
            raise ValueError("Invalid ReasoningBank memory item fields")
        return cls(**value)


@dataclass(frozen=True)
class ProxyJudgment:
    status: str
    rationale: str

    def __post_init__(self):
        if self.status not in {"success", "failure", "unknown"} or not _text(self.rationale):
            raise ValueError("Invalid proxy judgment")

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) != {"status", "rationale"}:
            raise ValueError("Invalid proxy judgment fields")
        return cls(**value)


@dataclass(frozen=True)
class BankEntry:
    entry_id: str
    task_id: str
    public_query: str
    actor_visible_trajectory: tuple[dict, ...]
    trajectory_sha256: str
    judgment: ProxyJudgment
    memory_items: tuple[MemoryItem, ...]
    query_embedding: tuple[float, ...]
    sequence: int
    schema_version: str = "reasoningbank-appworld-v1"

    def __post_init__(self):
        if not all(_text(x) for x in (self.entry_id, self.task_id, self.public_query,
                                      self.trajectory_sha256, self.schema_version)):
            raise ValueError("Invalid ReasoningBank entry text")
        if len(self.trajectory_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.trajectory_sha256):
            raise ValueError("Invalid trajectory digest")
        if type(self.actor_visible_trajectory) is not tuple or not self.actor_visible_trajectory or not all(
                type(x) is dict for x in self.actor_visible_trajectory):
            raise ValueError("Invalid persisted Actor-visible trajectory")
        if trajectory_digest(self.public_query, self.actor_visible_trajectory) != self.trajectory_sha256:
            raise ValueError("Persisted trajectory digest mismatch")
        if self.judgment.status == "unknown" or not 1 <= len(self.memory_items) <= 3:
            raise ValueError("Stored entries require a binary judgment and 1-3 items")
        if type(self.query_embedding) is not tuple or not self.query_embedding:
            raise ValueError("Missing query embedding")
        if any(type(x) is not float or not math.isfinite(x) for x in self.query_embedding):
            raise ValueError("Invalid query embedding")
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("Invalid append sequence")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        expected = {"entry_id", "task_id", "public_query", "actor_visible_trajectory", "trajectory_sha256", "judgment",
                    "memory_items", "query_embedding", "sequence", "schema_version"}
        if type(value) is not dict or set(value) != expected:
            raise ValueError("Invalid ReasoningBank entry fields")
        return cls(entry_id=value["entry_id"], task_id=value["task_id"],
                   public_query=value["public_query"], actor_visible_trajectory=tuple(value["actor_visible_trajectory"]),
                   trajectory_sha256=value["trajectory_sha256"],
                   judgment=ProxyJudgment.from_dict(value["judgment"]),
                   memory_items=tuple(MemoryItem.from_dict(x) for x in value["memory_items"]),
                   query_embedding=tuple(value["query_embedding"]), sequence=value["sequence"],
                   schema_version=value["schema_version"])


def trajectory_digest(public_query: str, trajectory: tuple[dict, ...]) -> str:
    return hashlib.sha256(canonical({"query": public_query, "trajectory": trajectory}).encode()).hexdigest()
