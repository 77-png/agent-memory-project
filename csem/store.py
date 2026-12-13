"""Small offline bank: transactional append/exact dedup and read-only retrieval.

No semantic merge, automatic eviction or learned ranking is selected here.
Budgets are caller-supplied; no M6 experimental parameter is frozen by this API.
"""

import json
from dataclasses import asdict
from .schema import MemoryEntry, canonical, digest, require
from .formation import form
from .adaptation import adapt, CONFIGS


class MemoryBank:
    def __init__(self, owner, allowed_task_ids, byte_budget):
        require(type(owner) is str and bool(owner) and type(allowed_task_ids) is frozenset
                and bool(allowed_task_ids) and all(type(x) is str and x for x in allowed_task_ids)
                and type(byte_budget) is int and byte_budget > 0, "Invalid bank configuration")
        self.owner, self.allowed_task_ids, self.byte_budget = owner, allowed_task_ids, byte_budget
        self._entries = ()
        self._sources = ()

    def snapshot(self):
        return canonical(dict(owner=self.owner, entries=[e.data for e in self._entries],
                              sources=[asdict(s) for s in self._sources]))

    def digest(self):
        return digest(json.loads(self.snapshot()))

    def write(self, proposal, actor_view):
        entry, report = form(proposal, actor_view)
        require(set(entry.data["lineage"]["source_task_ids"]) <= self.allowed_task_ids, "Foreign/future source task")
        if any(e.digest() == entry.digest() for e in self._entries):
            return "exact_duplicate", report
        require(not any((e.data["id"], e.data["version"]) == (entry.data["id"], entry.data["version"])
                        for e in self._entries), "Conflicting immutable version")
        proposed = self._entries + (entry,)
        referenced = {r["source_id"] for r in entry.data["evidence"]}
        registry = {s.id: s for s in self._sources}
        for source in actor_view.sources:
            if source.id in referenced and actor_view.is_public_visible(source):
                require(source.id not in registry or registry[source.id].digest() == source.digest(), "Source identity collision")
                registry[source.id] = source
        proposed_sources = tuple(registry.values())
        wire = canonical(dict(owner=self.owner, entries=[e.data for e in proposed],
                              sources=[asdict(s) for s in proposed_sources]))
        require(len(wire.encode("utf-8")) <= self.byte_budget, "Storage budget exceeded; no partial commit")
        self._entries, self._sources = proposed, proposed_sources
        return "appended", report

    def retrieve(self, history, current, task_source_id, config=CONFIGS[0]):
        # Fixed candidate order isolates adaptation in the offline ablation.
        return tuple(adapt(e, history, current, task_source_id, config) for e in self._entries)

    def candidates(self):
        """Immutable, deterministic candidate enumeration; no adaptation or writes."""
        return tuple(self._entries)

    @classmethod
    def restore(cls, snapshot, owner, allowed_task_ids, byte_budget, actor_view):
        def unique(pairs):
            result = {}
            for k, v in pairs:
                require(k not in result, "Duplicate snapshot key")
                result[k] = v
            return result
        try:
            data = json.loads(snapshot, object_pairs_hook=unique)
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid snapshot") from exc
        require(type(data) is dict and set(data) == {"owner", "entries", "sources"} and data["owner"] == owner
                and type(data["entries"]) is list and type(data["sources"]) is list, "Foreign or malformed snapshot")
        require(len(snapshot.encode("utf-8")) <= byte_budget, "Oversize snapshot")
        for record in data["sources"]:
            require(type(record) is dict, "Malformed source registry")
            source = actor_view.get(record.get("id"))
            require(actor_view.is_public_visible(source) and asdict(source) == record, "Snapshot source authority mismatch")
        bank = cls(owner, allowed_task_ids, byte_budget)
        for item in data["entries"]:
            bank.write(MemoryEntry(item), actor_view)  # Reverify; serialized status is not an authority.
        require(json.loads(bank.snapshot())["sources"] == data["sources"], "Snapshot registry mismatch")
        return bank
