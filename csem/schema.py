"""Strict, versioned CSEM wire schema; standard library only.

Contract paths normalize the illustrative nested design schema. Unknown values
are explicit JSON nulls. Validation status is never trusted by the verifier.
"""

from dataclasses import dataclass
from datetime import date
import hashlib
import json
import re


class SchemaError(ValueError):
    pass


TYPES = {"entity", "collection", "set[entity]", "date", "integer", "text"}
BINDINGS = {"current_instruction", "current_public_lookup"}
PATHS = {
    "selection.source", "selection.entities", "selection.operator",
    "selection.predicate.field", "selection.predicate.cmp", "selection.predicate.value",
    "selection.predicate.logic", "selection.genre", "mutation.op", "mutation.target", "frame",
    "selection.rank", "delivery.recipient_role", "completion.mode", "tool", "order", "multiplicity",
}
ENUMS = {
    "selection.operator": {"union", "intersection", "difference", "single"},
    "selection.predicate.cmp": {"lt", "le", "eq", "ge", "gt", "ne"},
    "selection.predicate.logic": {"and", "or"},
    "selection.rank": {"most", "least", "highest", "lowest"},
    "mutation.op": {"add", "remove", "follow", "download", "place", "query"},
    "completion.mode": {"state", "answer"},
    "multiplicity": {"unique_items", "all_items"},
}
TEXT_PATHS = {"selection.source", "selection.predicate.field", "selection.genre",
              "mutation.target", "delivery.recipient_role", "tool"}
LIST_PATHS = {"selection.entities", "frame", "order"}
SLOT_TYPES = {"selection.source": {"collection"}, "mutation.target": {"collection", "entity"},
              "selection.entities": {"set[entity]"}, "selection.genre": {"text"},
              "selection.predicate.value": {"date", "integer", "text"}}
_ID = re.compile(r"[A-Za-z0-9_-]+\Z")
_REF = re.compile(r"\$([a-z][a-z0-9_]*)")


def require(ok, message):
    if not ok:
        raise SchemaError(message)


def obj(value, keys, where):
    require(type(value) is dict and set(value) == set(keys), f"Invalid fields: {where}")


def text(value):
    return type(value) is str and bool(value.strip()) and len(value) <= 16384


def ident(value):
    return text(value) and _ID.fullmatch(value) is not None


def strings(value, nonempty=True):
    return (type(value) is list and (bool(value) or not nonempty)
            and all(text(x) for x in value) and len(set(value)) == len(value))


def typed(value, kind):
    if kind not in TYPES:
        return False
    if kind == "integer":
        return type(value) is int
    if kind == "set[entity]":
        return strings(value)
    if kind == "date":
        if not text(value):
            return False
        try:
            return date.fromisoformat(value).isoformat() == value
        except ValueError:
            return False
    return text(value)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def reference(value):
    return type(value) is str and re.fullmatch(r"\$[a-z][a-z0-9_]*", value) is not None


def validate_contract(contract, slots):
    require(type(contract) is dict and bool(contract) and set(contract) <= PATHS, "Invalid contract paths")
    for path, atom in contract.items():
        obj(atom, ("value", "evidence"), path)
        require(strings(atom["evidence"], False), "Invalid evidence IDs")
        value = atom["value"]
        if value is None:
            continue
        if reference(value):
            name = value[1:]
            require(name in slots and path in SLOT_TYPES and slots[name]["type"] in SLOT_TYPES[path],
                    "Dangling or ill-typed slot reference")
        elif path in ENUMS:
            require(type(value) is str and value in ENUMS[path], "Invalid contract operator")
        elif path in LIST_PATHS:
            require(strings(value), "Invalid list constraint")
        elif path == "selection.predicate.value":
            require(type(value) is int or text(value), "Invalid predicate value")
        else:
            require(path in TEXT_PATHS and text(value), "Invalid text constraint")


def validate(data):
    obj(data, ("schema_version", "id", "version", "domain", "intent", "slots", "contract",
               "strategy_units", "evidence", "pitfalls", "outcome", "lineage", "state"), "memory")
    require(data["schema_version"] == "csem-0.1-offline", "Unsupported schema version")
    require(ident(data["id"]) and type(data["version"]) is int and data["version"] > 0, "Invalid identity/version")
    require(data["domain"] in ("appworld", "alfworld", "synthetic") and ident(data["intent"]), "Invalid domain/intent")
    require(data["state"] in ("candidate", "verified", "quarantined", "superseded"), "Invalid state")
    slots = data["slots"]
    require(type(slots) is dict, "Invalid slots")
    for name, slot in slots.items():
        require(type(name) is str and re.fullmatch(r"[a-z][a-z0-9_]*", name) is not None, "Invalid slot name")
        obj(slot, ("type", "binding", "historical_value", "evidence"), "slot")
        require(slot["type"] in TYPES and slot["binding"] in BINDINGS, "Invalid slot type/binding")
        require(slot["historical_value"] is None or typed(slot["historical_value"], slot["type"]), "Ill-typed historical value")
        require(strings(slot["evidence"], False), "Invalid slot evidence")
    validate_contract(data["contract"], slots)
    require(type(data["strategy_units"]) is list and bool(data["strategy_units"]), "No strategy units")
    unit_ids = set()
    for unit in data["strategy_units"]:
        obj(unit, ("id", "text", "requires", "slots", "evidence", "validation_status"), "strategy unit")
        require(ident(unit["id"]) and unit["id"] not in unit_ids and text(unit["text"]), "Invalid/duplicate unit")
        unit_ids.add(unit["id"])
        require(strings(unit["requires"]) and set(unit["requires"]) <= set(data["contract"]), "Dangling requirements")
        require(strings(unit["slots"], False) and set(unit["slots"]) <= set(slots), "Dangling unit slots")
        require(set(_REF.findall(unit["text"])) == set(unit["slots"]), "Template/slot mismatch")
        # A slot used in a requirement is also part of the binding dependency closure.
        refs = {a["value"][1:] for p in unit["requires"] if reference((a := data["contract"][p])["value"])}
        require(refs <= set(unit["slots"]), "Missing binding dependency")
        require(strings(unit["evidence"], False), "Invalid strategy evidence")
        require(unit["validation_status"] in ("unknown", "source_supported", "hypothesis"), "Invalid validation status")
    require(type(data["evidence"]) is list, "Invalid evidence")
    evidence_ids = set()
    targets = {"contract." + p for p in data["contract"]} | {"slot." + s for s in slots} | {"unit." + u for u in unit_ids}
    for ref in data["evidence"]:
        obj(ref, ("id", "target", "source_id", "source_hash", "start", "end", "quote"), "evidence ref")
        require(ident(ref["id"]) and ref["id"] not in evidence_ids and ref["target"] in targets, "Invalid evidence target/ID")
        evidence_ids.add(ref["id"])
        require(ident(ref["source_id"]) and type(ref["source_hash"]) is str
                and re.fullmatch("[0-9a-f]{64}", ref["source_hash"]) is not None, "Invalid source digest")
        require(type(ref["start"]) is int and type(ref["end"]) is int
                and 0 <= ref["start"] < ref["end"] and text(ref["quote"]), "Invalid evidence span")
    for value in list(slots.values()) + list(data["contract"].values()) + data["strategy_units"]:
        require(set(value["evidence"]) <= evidence_ids, "Dangling evidence reference")
    obj(data["outcome"], ("public_proxy", "official_label_available_to_memory"), "outcome")
    require(data["outcome"]["public_proxy"] == "unknown" and data["outcome"]["official_label_available_to_memory"] is False,
            "Offline core cannot assert official/local task success")
    obj(data["lineage"], ("source_task_ids", "source_hashes", "parent_versions"), "lineage")
    require(strings(data["lineage"]["source_task_ids"]), "Missing task provenance")
    require(strings(data["lineage"]["source_hashes"], False) and all(
        re.fullmatch("[0-9a-f]{64}", x) for x in data["lineage"]["source_hashes"]), "Invalid provenance hashes")
    require(type(data["lineage"]["parent_versions"]) is list and all(
        type(x) is int and 0 < x < data["version"] for x in data["lineage"]["parent_versions"]), "Invalid parent versions")
    require(type(data["pitfalls"]) is list, "Invalid pitfalls")
    for pitfall in data["pitfalls"]:
        obj(pitfall, ("pattern", "status"), "pitfall")
        require(text(pitfall["pattern"]) and pitfall["status"] == "hypothesis", "Unverified pitfall")
    if data["state"] == "verified":
        require(all(a["value"] is not None and a["evidence"] for a in data["contract"].values())
                and all(u["evidence"] and u["validation_status"] == "source_supported" for u in data["strategy_units"])
                and all(s["evidence"] and s["historical_value"] is not None for s in slots.values()), "Verified memory requires evidence")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


@dataclass(frozen=True, init=False)
class MemoryEntry:
    """Immutable canonical payload; each .data access is an isolated copy."""

    _json: str

    def __init__(self, data):
        try:
            validate(data)
            payload = canonical(data)
        except (TypeError, KeyError, OverflowError) as exc:
            raise SchemaError("Malformed memory value") from exc
        object.__setattr__(self, "_json", payload)

    @property
    def data(self):
        return json.loads(self._json)

    def to_json(self):
        return self._json

    @classmethod
    def from_json(cls, value):
        try:
            return cls(json.loads(value, object_pairs_hook=_unique_pairs,
                                  parse_constant=lambda _: require(False, "Non-finite JSON")))
        except (json.JSONDecodeError, TypeError) as exc:
            raise SchemaError("Invalid memory JSON") from exc

    def digest(self):
        return hashlib.sha256(self._json.encode("utf-8")).hexdigest()
