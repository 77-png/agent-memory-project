"""ALFWorld binding for the existing independent Basic Strategy baseline.

The baseline keeps only actor-visible, generic endpoint sequences.  It does
not parse CSEM contracts, verify CSEM evidence, adapt entities, or apply the
compatibility gate.  Formation and retrieval are deterministic and make no
provider requests.
"""
from dataclasses import asdict
import hashlib

from .basic_strategy import BasicStrategyStore, form_basic_strategy
from .schema import canonical, require


class ALFWorldBasicStrategyMemory:
    def __init__(self, owner, count_tokens, memory_tokens=4000):
        require(type(owner) is str and bool(owner) and callable(count_tokens),
                "Invalid ALFWorld basic strategy binding")
        require(type(memory_tokens) is int and memory_tokens > 0,
                "Invalid basic strategy memory budget")
        self.owner = owner
        self.count_tokens = count_tokens
        self.memory_tokens = memory_tokens
        self.store = BasicStrategyStore(owner)

    def update(self, trajectory):
        candidates = form_basic_strategy(trajectory)
        added = self.store.add(candidates)
        return {
            "added": added, "formed": len(candidates), "unknown": 0,
            "findings": [], "grounded_fact_count": 0,
            "candidate_ids": [item.id for item in candidates],
            "stored_ids": [item.id for item in candidates[:added]],
        }

    def retrieve_audited(self, instruction, adaptation_context=None, top_k=2):
        del adaptation_context
        selected = []
        decisions = []
        used = 0
        for record in self.store.retrieve(instruction, top_k=top_k):
            unit = canonical(asdict(record))
            tokens = self.count_tokens(unit)
            if used + tokens > self.memory_tokens:
                decisions.append({"id": record.id, "status": "Rejected",
                                  "reason": "memory_budget_exceeded"})
                continue
            selected.append(asdict(record)); used += tokens
            decisions.append({"id": record.id, "status": "Accepted",
                              "reason": "basic_lexical_retrieval"})
        context = canonical(selected) if selected else ""
        return context, {"accepted": len(selected), "context_tokens": used,
                         "decisions": decisions}

    def snapshot(self):
        return self.store.snapshot()

    def snapshot_hash(self):
        return hashlib.sha256(self.snapshot().encode()).hexdigest()

    @classmethod
    def restore(cls, wire, owner, count_tokens, memory_tokens):
        instance = cls(owner, count_tokens, memory_tokens)
        instance.store = BasicStrategyStore.restore(wire, owner)
        return instance
