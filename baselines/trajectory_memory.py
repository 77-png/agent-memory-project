"""Online trajectory exemplars shared by the three production lifecycles."""
from collections import Counter
from hashlib import sha256
import json
from math import sqrt
import re
from time import perf_counter

from csem.schema import canonical, digest

METHOD = "Trajectory Memory"
EMBEDDING = "local-word-hash-l2-512-v1"


def embed(text):
    counts = Counter()
    for word in re.findall(r"\w+", text.casefold()):
        slot = int.from_bytes(sha256(word.encode()).digest()[:4], "big") % 512
        counts[slot] += 1
    norm = sqrt(sum(value ** 2 for value in counts.values()))
    return {str(key): value / norm for key, value in counts.items()}


class TrajectoryMemory:
    def __init__(self, owner, count_tokens, memory_tokens, capacity_bytes=262144):
        self.owner = owner
        self.count_tokens = count_tokens
        self.memory_tokens = memory_tokens
        self.capacity_bytes = capacity_bytes
        self.rows = []

    def snapshot(self):
        return canonical(dict(owner=self.owner, embedding=EMBEDDING, trajectories=self.rows))

    def snapshot_hash(self):
        return digest(self.snapshot())

    def restore(self, wire):
        state = json.loads(wire)
        if state["owner"] != self.owner or state["embedding"] != EMBEDDING:
            raise ValueError("Trajectory bank contract mismatch")
        if len(wire.encode()) > self.capacity_bytes:
            raise ValueError("Trajectory bank capacity exceeded")
        self.rows = state["trajectories"]

    def retrieve_audited(self, instruction, clip=None, **kwargs):
        start = perf_counter()
        vector = embed(instruction) if self.rows else {}
        embedded = perf_counter()
        selected = max(self.rows, key=lambda row: sum(
            weight * vector.get(key, 0) for key, weight in row["vector"].items()
        ), default=None)
        searched = perf_counter()
        context = canonical([selected["example"]]) if selected else ""
        tokens = self.count_tokens(context) if context else 0
        accepted = bool(context and tokens <= self.memory_tokens)
        decisions = []
        if selected:
            decisions.append(dict(strategy_id=selected["example"]["id"], accepted=accepted,
                                  status="Compatible" if accepted else "Unknown"))
        return (context if accepted else ""), dict(
            accepted=int(accepted), context_tokens=tokens if accepted else 0,
            decisions=decisions, retrieval=int(selected is not None), injection=int(accepted),
            embedding_model=EMBEDDING, embedding_operations=int(bool(self.rows)),
            embedding_seconds=embedded - start, search_seconds=searched - embedded,
            embedding_api_requests=0, embedding_api_usd=0.0)

    def retrieve(self, task):
        return self.retrieve_audited(task["public_goal"])

    def update(self, task_or_envelope, envelope=None):
        episode = envelope if envelope is not None else task_or_envelope
        actions = [dict(step=action.step, action=list(action.endpoints))
                   for action in episode.actions if action.executed]
        observations = [dict(step=source.step, observation=source.content)
                        for source in episode.feedback]
        events = sorted(actions + observations, key=lambda event: event["step"])
        example = dict(id=episode.record_hash, task=episode.instruction, events=events)
        result = dict(added=0, formed=0, formation=0, storage_added=0,
                      embedding_model=EMBEDDING, embedding_operations=0,
                      embedding_api_requests=0, embedding_api_usd=0.0)
        if not actions or not observations or any(
            row["example"]["id"] == example["id"] for row in self.rows
        ):
            return result
        if self.count_tokens(canonical([example])) > self.memory_tokens:
            return dict(result, formed=1, reason="context_budget")
        start = perf_counter()
        row = dict(example=example, vector=embed(episode.instruction))
        result.update(embedding_operations=1, embedding_seconds=perf_counter() - start, formed=1)
        self.rows.append(row)
        if len(self.snapshot().encode()) > self.capacity_bytes:
            self.rows.pop()
            return dict(result, reason="storage_budget")
        return dict(result, added=1, formation=1, storage_added=1, stored_ids=[example["id"]])
