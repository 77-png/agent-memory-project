"""Append-only ReasoningBank storage and cosine query retrieval."""
from dataclasses import dataclass
import json
import math

from .schema import BankEntry, canonical


def cosine(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("Embedding dimension mismatch")
    dot = sum(a*b for a, b in zip(left, right))
    ln = math.sqrt(sum(a*a for a in left)); rn = math.sqrt(sum(b*b for b in right))
    if ln == 0 or rn == 0:
        raise ValueError("Zero embedding is invalid")
    return dot/(ln*rn)


@dataclass(frozen=True)
class RetrievedEntry:
    entry: BankEntry
    score: float


class AppendOnlyBank:
    def __init__(self, owner: str, entries=()):
        if type(owner) is not str or not owner.strip():
            raise ValueError("Invalid owner")
        self.owner = owner
        self._entries = list(entries)

    @property
    def entries(self):
        return tuple(self._entries)

    def append(self, entry):
        if not isinstance(entry, BankEntry) or entry.sequence != len(self._entries):
            raise ValueError("ReasoningBank is append-only and sequential")
        if any(x.entry_id == entry.entry_id for x in self._entries):
            raise ValueError("Duplicate ReasoningBank entry")
        self._entries.append(entry)

    def retrieve(self, embedding, top_k=1, min_similarity=None):
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("top_k must be 1..10")
        ranked = sorted((RetrievedEntry(x, cosine(x.query_embedding, embedding)) for x in self._entries),
                        key=lambda x: (-x.score, x.entry.sequence))
        if min_similarity is not None:
            if type(min_similarity) is not float or not -1 <= min_similarity <= 1:
                raise ValueError("Invalid similarity threshold")
            ranked = [x for x in ranked if x.score >= min_similarity]
        return tuple(ranked[:top_k])

    def snapshot(self):
        return canonical({"schema_version": "reasoningbank-store-v1", "owner": self.owner,
                          "entries": [x.to_dict() for x in self._entries]})

    @classmethod
    def restore(cls, wire, expected_owner):
        value = json.loads(wire)
        if type(value) is not dict or set(value) != {"schema_version", "owner", "entries"}:
            raise ValueError("Invalid ReasoningBank snapshot")
        if value["schema_version"] != "reasoningbank-store-v1" or value["owner"] != expected_owner:
            raise ValueError("Snapshot owner/version mismatch")
        entries = tuple(BankEntry.from_dict(x) for x in value["entries"])
        if tuple(x.sequence for x in entries) != tuple(range(len(entries))):
            raise ValueError("Invalid append sequence")
        return cls(expected_owner, entries)
