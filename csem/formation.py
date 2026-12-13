"""Validate an externally proposed memory; no LLM extraction is implied."""

from .schema import MemoryEntry, SchemaError
from .evidence import verify


def form(proposal, actor_view):
    entry = proposal if isinstance(proposal, MemoryEntry) else MemoryEntry(proposal)
    report = verify(entry, actor_view)
    if report.status == "invalid":
        raise SchemaError("Forbidden, foreign or tampered evidence; proposal rejected")
    data = entry.data
    # Recompute, never trust a serialized 'verified' assertion.
    for unit in data["strategy_units"]:
        targets = ["unit." + unit["id"]] + ["contract." + p for p in unit["requires"]] + ["slot." + s for s in unit["slots"]]
        unit["validation_status"] = "source_supported" if all(
            report.get(t).status == "source_supported" for t in targets) else "unknown"
    if data["state"] not in ("quarantined", "superseded"):
        data["state"] = "verified" if report.status == "source_supported" else "candidate"
    return MemoryEntry(data), report
