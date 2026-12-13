"""Field-level source verification against an externally supplied Actor view.

An ActorView is a trust boundary: the future runner, not a model or memory JSON,
must supply message history and source classification. Hashes prove integrity,
not authenticity of a caller who controls both history and source records.
"""

from dataclasses import dataclass
import re

from .schema import MemoryEntry, canonical, digest, ident, require, text, reference
from .task_contract import parse_public


PUBLIC = {"public_task", "public_observation", "public_documentation"}
KINDS = PUBLIC | {"thought", "hidden_score", "reference_answer", "unprinted_tool_return"}


@dataclass(frozen=True)
class Source:
    id: str
    task_id: str
    kind: str
    content: str
    step: int = 0

    def __post_init__(self):
        require(ident(self.id) and text(self.task_id) and type(self.kind) is str and self.kind in KINDS and text(self.content)
                and type(self.step) is int and self.step >= 0, "Invalid source record")

    def digest(self):
        return digest(dict(id=self.id, task_id=self.task_id, kind=self.kind,
                           content=self.content, step=self.step))


@dataclass(frozen=True)
class ActorView:
    sources: tuple[Source, ...]
    visible_source_ids: frozenset[str]

    def __post_init__(self):
        require(type(self.sources) is tuple and all(isinstance(s, Source) for s in self.sources), "Invalid Actor view")
        ids = [s.id for s in self.sources]
        require(len(ids) == len(set(ids)) and type(self.visible_source_ids) is frozenset
                and self.visible_source_ids <= set(ids), "Duplicate/foreign Actor source")

    @classmethod
    def from_messages(cls, sources, messages):
        require(type(messages) in (list, tuple) and all(type(m) is dict and
                set(m) == {"role", "content"} and m["role"] in {"user", "assistant", "system"}
                and type(m["content"]) is str for m in messages), "Invalid Actor messages")
        seen = {m["content"] for m in messages if m["role"] == "user"}
        sources = tuple(sources)
        return cls(sources, frozenset(s.id for s in sources if s.content in seen))

    def get(self, source_id):
        return next((s for s in self.sources if s.id == source_id), None)

    def is_public_visible(self, source):
        return source is not None and source.kind in PUBLIC and source.id in self.visible_source_ids


@dataclass(frozen=True)
class Finding:
    target: str
    status: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Verification:
    findings: tuple[Finding, ...]

    def get(self, target):
        return next((f for f in self.findings if f.target == target), Finding(target, "unknown", ("missing_target",)))

    @property
    def status(self):
        statuses = {f.status for f in self.findings}
        return "invalid" if "invalid" in statuses else "unknown" if "unknown" in statuses else "source_supported"


def render(template, values):
    def substitute(match):
        value = values[match[1]]
        return canonical(value) if type(value) is list else str(value)
    return re.sub(r"\$([a-z][a-z0-9_]*)", substitute, template)


def _verify_target(target, refs, expected, data, view):
    if not refs or expected is None:
        return Finding(target, "unknown", ("missing_evidence_or_value",))
    reasons, supported, invalid = [], False, False
    for eid in refs:
        ref = next(r for r in data["evidence"] if r["id"] == eid)
        source = view.get(ref["source_id"])
        if ref["target"] != target:
            invalid = True; reasons.append("wrong_evidence_target"); continue
        if source is None:
            reasons.append("missing_source"); continue
        if source.kind not in PUBLIC:
            invalid = True; reasons.append("forbidden_source_kind"); continue
        if source.id not in view.visible_source_ids:
            reasons.append("not_actor_visible"); continue
        if (source.task_id not in data["lineage"]["source_task_ids"]
                or source.digest() not in data["lineage"]["source_hashes"]
                or ref["source_hash"] != source.digest()):
            invalid = True; reasons.append("source_provenance_mismatch"); continue
        if source.content[ref["start"]:ref["end"]] != ref["quote"] or ref["end"] > len(source.content):
            invalid = True; reasons.append("span_mismatch"); continue
        if target.startswith("unit."):
            # Verbatim, parameterized directive only. This asserts source support,
            # NEVER observed effectiveness or global task correctness.
            if expected == ref["quote"]:
                supported = True
            else:
                reasons.append("strategy_not_verbatim_supported")
            continue
        parsed = parse_public(source.content)
        if parsed.issues:
            reasons.append("unsupported_or_ambiguous_source_parse"); continue
        if target.startswith("contract."):
            paths = [target[len("contract."):]]
        else:
            slot = target[len("slot."):]
            paths = [p for p, a in data["contract"].items() if a["value"] == "$" + slot]
        matches = [f for f in parsed.facts if f.path in paths and f.start == ref["start"]
                   and f.end == ref["end"] and type(f.value) is type(expected) and f.value == expected]
        if matches:
            supported = True
        else:
            reasons.append("semantic_value_or_span_not_supported")
    # An explicit forbidden/tampered reference cannot be rescued by another good ref.
    return Finding(target, "invalid" if invalid else "source_supported" if supported else "unknown", tuple(reasons))


def verify(entry: MemoryEntry, view: ActorView):
    data = entry.data
    findings = []
    # Orphan/unconsumed references still must not smuggle forbidden/tampered data
    # into a stored entry; check source integrity independently of dependencies.
    invalid_refs = []
    for ref in data["evidence"]:
        source = view.get(ref["source_id"])
        if source is not None and (source.kind not in PUBLIC or ref["source_hash"] != source.digest()
                or source.task_id not in data["lineage"]["source_task_ids"]
                or source.digest() not in data["lineage"]["source_hashes"]
                or ref["end"] > len(source.content)
                or source.content[ref["start"]:ref["end"]] != ref["quote"]):
            invalid_refs.append(ref["id"])
    findings.append(Finding("source_integrity", "invalid" if invalid_refs else "source_supported", tuple(invalid_refs)))
    values = {s: v["historical_value"] for s, v in data["slots"].items()}
    for name, slot in data["slots"].items():
        findings.append(_verify_target("slot." + name, slot["evidence"], slot["historical_value"], data, view))
    for path, atom in data["contract"].items():
        expected = values[atom["value"][1:]] if reference(atom["value"]) else atom["value"]
        findings.append(_verify_target("contract." + path, atom["evidence"], expected, data, view))
    for unit in data["strategy_units"]:
        expected = None if any(values[s] is None for s in unit["slots"]) else render(unit["text"], values)
        finding = _verify_target("unit." + unit["id"], unit["evidence"], expected, data, view)
        # Reject known instance literals not replaced with slots.
        residual = re.sub(r"\$[a-z][a-z0-9_]*", "", unit["text"])
        literals = [x for v in values.values() if v is not None for x in (v if type(v) is list else [v])]
        if any(re.search(r"(?<!\w)" + re.escape(str(v)) + r"(?!\w)", residual) for v in literals):
            finding = Finding(finding.target, "unknown", finding.reasons + ("historical_literal_in_template",))
        findings.append(finding)
    return Verification(tuple(findings))
