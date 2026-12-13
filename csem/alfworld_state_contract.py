"""Prototype public contract for ALFWorld clean/cool/heat placement tasks.

The parser derives only the requested transformation from the printed goal.
It does not claim that a suitable appliance is present or currently usable.
"""
from dataclasses import dataclass
import re

from .parser_registry import ContractParser, ContractParserRegistry, parser_source_sha256
from .schema import require
from .task_contract import Fact, Parsed


_VERB_FORM = re.compile(
    r"(?:your task is to:\s*)?(?P<operation>clean|cool|heat)\s+some\s+"
    r"(?P<object>[a-z][a-z0-9 _-]*?)\s+and\s+put\s+it\s+"
    r"(?P<relation>in|on)\s+(?:(?:a|an|the)\s+)?"
    r"(?P<target>[a-z][a-z0-9 _-]*?)[.!]?\s*", re.IGNORECASE)
_STATE_FORM = re.compile(
    r"(?:your task is to:\s*)?put\s+(?:a|an|the)\s+"
    r"(?P<state>clean|cool|hot)\s+(?P<object>[a-z][a-z0-9 _-]*?)\s+"
    r"(?P<relation>in|on)\s+(?:(?:a|an|the)\s+)?"
    r"(?P<target>[a-z][a-z0-9 _-]*?)[.!]?\s*", re.IGNORECASE)

_STATE_TO_OPERATION = {"clean": "clean", "cool": "cool", "hot": "heat"}
_OPERATION_TO_STATE = {"clean": "clean", "cool": "cool", "heat": "hot"}
_TOOL_TYPE = {"clean": "cleaning_appliance", "cool": "cooling_appliance", "heat": "heating_appliance"}


@dataclass(frozen=True)
class StateCompatibility:
    status: str
    reasons: tuple[str, ...]

    def __post_init__(self):
        require(self.status in {"Compatible", "Conflict", "Unknown"}, "Invalid state compatibility")


def _normal(value):
    return re.sub(r"[-_ ]+", " ", value.strip().lower())


def parse_state_transformation_public(text):
    if type(text) is not str or not text.strip():
        return Parsed((), ("empty_or_invalid_text",))
    match = _VERB_FORM.fullmatch(text.strip())
    if match is not None:
        operation = match.group("operation").lower()
        required_state = _OPERATION_TO_STATE[operation]
    else:
        match = _STATE_FORM.fullmatch(text.strip())
        if match is None:
            return Parsed((), ("unsupported_or_ambiguous_state_transform_goal",))
        required_state = match.group("state").lower()
        operation = _STATE_TO_OPERATION[required_state]
    goal_object = _normal(match.group("object"))
    target = _normal(match.group("target"))
    if not goal_object or not target or goal_object == target:
        return Parsed((), ("invalid_or_ambiguous_state_transform_roles",))
    relation = match.group("relation").lower()
    values = (
        ("tool", "alfworld"),
        ("selection.entity_type", "portable_object"),
        ("selection.entities", [goal_object]),
        ("placement.required_count", 1),
        ("placement.relation", relation),
        ("transformation.required_state", required_state),
        ("transformation.operation", operation),
        ("transformation.tool_type", _TOOL_TYPE[operation]),
        ("transformation.preconditions", [
            "object_held_before_transform",
            "current_public_tool_capability_required",
            "transform_before_place",
        ]),
        ("mutation.target", target),
        ("mutation.op", "place"),
        ("order", ["locate", "pick", operation, "place", "verify"]),
    )
    return Parsed(tuple(Fact(path, value, 0, len(text)) for path, value in values), ())


def compare_state_contracts(historical, current, *, precondition_evidence_status):
    """Contract-level prototype; evidence status must come from the existing verifier."""
    require(isinstance(historical, Parsed) and isinstance(current, Parsed), "Invalid state contracts")
    require(precondition_evidence_status in {"source_supported", "unknown", "invalid"},
            "Invalid precondition evidence status")
    if historical.issues or current.issues:
        return StateCompatibility("Unknown", ("state_contract_unparsed",))
    old = {fact.path: fact.value for fact in historical.facts}
    now = {fact.path: fact.value for fact in current.facts}
    if (old.get("transformation.required_state") != now.get("transformation.required_state")
            or old.get("transformation.operation") != now.get("transformation.operation")):
        return StateCompatibility("Conflict", ("required_state_conflict",))
    if precondition_evidence_status != "source_supported":
        return StateCompatibility("Unknown", (
            "invalid_precondition_evidence" if precondition_evidence_status == "invalid"
            else "current_tool_precondition_unconfirmed",))
    return StateCompatibility("Compatible", ())


def alfworld_state_transformation_parser_registry():
    return ContractParserRegistry((ContractParser(
        "alfworld", "alfworld-state-transformation-contract-v1",
        parse_state_transformation_public,
        parser_source_sha256(parse_state_transformation_public)),))


ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY = alfworld_state_transformation_parser_registry()
