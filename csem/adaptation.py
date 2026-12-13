"""Dependency-aware typed adaptation. Unknown/conflict leave the base Agent free."""

from dataclasses import dataclass
import json

from .evidence import ActorView, render, verify
from .schema import MemoryEntry, canonical, reference, typed, require
from .task_contract import parse_public


@dataclass(frozen=True)
class Config:
    name: str = "CSEM Full"
    evidence_validation: bool = True
    compatibility_gate: bool = True

    def __post_init__(self):
        expected = {"CSEM Full": (True, True), "CSEM without Evidence Validation": (False, True),
                    "CSEM without Compatibility Gate": (True, False)}
        require(self.name in expected and type(self.evidence_validation) is bool and type(self.compatibility_gate) is bool
                and expected[self.name] == (self.evidence_validation, self.compatibility_gate), "Invalid ablation configuration")


CONFIGS = (Config(), Config("CSEM without Evidence Validation", False, True),
           Config("CSEM without Compatibility Gate", True, False))


@dataclass(frozen=True)
class UnitDecision:
    unit_id: str
    status: str
    accepted: bool
    reasons: tuple[str, ...]
    rendered_text: str
    bindings_json: str
    constraints_json: str


@dataclass(frozen=True)
class Adaptation:
    decisions: tuple[UnitDecision, ...]
    continue_base_agent: bool = True

    @property
    def context(self):
        accepted = [dict(unit_id=d.unit_id, strategy=d.rendered_text,
                         bindings=json.loads(d.bindings_json), current_constraints=json.loads(d.constraints_json))
                    for d in self.decisions if d.accepted]
        return canonical(accepted) if accepted else ""

    @property
    def accepted(self):
        return any(d.accepted for d in self.decisions)


def adapt(entry: MemoryEntry, history: ActorView, current: ActorView, task_source_id: str,
          config: Config = CONFIGS[0]):
    data = entry.data
    report = verify(entry, history)  # Audit computed even in the evidence ablation.
    source = current.get(task_source_id)
    usable = current.is_public_visible(source) and source.kind == "public_task"
    parsed = parse_public(source.content if usable else "")
    decisions = []
    for unit in data["strategy_units"]:
        reasons, conflicts, unknown = [], [], []
        bindings, constraints = {}, {}
        targets = ["unit." + unit["id"]] + ["contract." + p for p in unit["requires"]] + ["slot." + s for s in unit["slots"]]
        findings = [report.get(t) for t in targets]
        invalid = report.get("source_integrity").status == "invalid" or any(f.status == "invalid" for f in findings)
        if invalid:
            reasons.append("invalid_or_forbidden_evidence")
        if any(f.status != "source_supported" for f in findings):
            unknown.append("insufficient_historical_evidence")
        if not usable or parsed.issues:
            unknown.append("current_task_not_visible_or_unparsed")
        else:
            for path in unit["requires"]:
                old = data["contract"][path]["value"]
                now = parsed.get(path)
                if now is None or old is None:
                    unknown.append("missing_constraint:" + path)
                    continue
                constraints[path] = now.value
                if reference(old):
                    name = old[1:]
                    slot = data["slots"][name]
                    if not typed(now.value, slot["type"]):
                        unknown.append("type_mismatch:" + name)
                    elif slot["binding"] == "current_public_lookup":
                        # No lookup is executed offline and historical IDs are never a fallback.
                        unknown.append("lookup_required:" + name)
                    elif name in bindings and bindings[name] != now.value:
                        conflicts.append("inconsistent_role_binding:" + name)
                    else:
                        bindings[name] = now.value
                elif type(old) is not type(now.value) or old != now.value:
                    conflicts.append("constraint_conflict:" + path)
        missing_bindings = set(unit["slots"]) - set(bindings)
        if missing_bindings:
            unknown.append("unbound_slots:" + ",".join(sorted(missing_bindings)))
        # Even ablations cannot bypass malformed schema, forbidden sources,
        # unparsed current text, unresolved types/IDs, or quarantined versions.
        hard_stop = invalid or not usable or bool(parsed.issues) or bool(missing_bindings) or data["state"] in ("quarantined", "superseded")
        if data["state"] in ("quarantined", "superseded"):
            unknown.append("inactive_memory_version")
        status = "Conflict" if conflicts else "Unknown" if unknown or invalid else "Compatible"
        # Status always describes the factual audit, including in ablations.
        # Only the acceptance policy changes; never relabel absent evidence as verified.
        evidence_ok = not config.evidence_validation or not any(f.status != "source_supported" for f in findings)
        semantic_unknown = [x for x in unknown if x != "insufficient_historical_evidence"]
        compatibility_ok = not config.compatibility_gate or (not conflicts and not semantic_unknown)
        accepted = not hard_stop and evidence_ok and compatibility_ok and not any(
            x.startswith(("type_mismatch", "lookup_required", "inconsistent_role_binding")) for x in unknown + conflicts)
        decisions.append(UnitDecision(unit["id"], status, accepted, tuple(reasons + conflicts + unknown),
                                      render(unit["text"], bindings) if accepted else "",
                                      canonical(bindings), canonical(constraints)))
    return Adaptation(tuple(decisions))


def pack(results, token_budget, count_tokens):
    """Greedy complete-unit packing. Tokenizer supplied by future metered runner."""
    require(type(token_budget) is int and token_budget >= 0, "Invalid token budget")
    items = []
    for result in results:
        for item in json.loads(result.context or "[]"):
            candidate = canonical(items + [item])
            count = count_tokens(candidate)
            require(type(count) is int and count >= 0, "Invalid tokenizer result")
            if count <= token_budget:
                items.append(item)
    return canonical(items) if items else ""
