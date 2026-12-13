"""Conservative public-goal contract for ALFWorld placement tasks only.

This parser intentionally excludes clean/cool/heat/look tasks and never reads a
game file, expert plan, admissible-command list, reward, or evaluator state.
"""
import re

from .parser_registry import ContractParser, ContractParserRegistry, parser_source_sha256
from .task_contract import Fact, Parsed


_PLACEMENT = re.compile(
    r"(?:your task is to:\s*)?put\s+(?:(?P<two>two)|(?:a|an|the|some))\s+"
    r"(?P<object>[a-z][a-z0-9 _-]*?)\s+(?P<relation>in|on)\s+"
    r"(?:(?:a|an|the)\s+)?(?P<target>[a-z][a-z0-9 _-]*?)[.!]?\s*",
    re.IGNORECASE,
)
_FIND_TWO = re.compile(
    r"(?:your task is to:\s*)?find\s+two\s+(?P<object>[a-z][a-z0-9 _-]*?)\s+"
    r"and\s+put\s+them\s+(?P<relation>in|on)\s+"
    r"(?:(?:a|an|the)\s+)?(?P<target>[a-z][a-z0-9 _-]*?)[.!]?\s*",
    re.IGNORECASE,
)
_STATE_PREFIXES = ("clean ", "cool ", "hot ", "heated ", "cooled ", "cleaned ")


def _normal(value):
    return re.sub(r"[-_ ]+", " ", value.strip().lower())


def _singular(value):
    """Conservative surface normalization; ambiguity abstains in parse_public."""
    words = value.split()
    tail = words[-1]
    if tail.endswith("ies") and len(tail) > 3:
        tail = tail[:-3] + "y"
    elif tail.endswith(("ches", "shes", "xes", "zes")):
        tail = tail[:-2]
    elif tail.endswith("s") and not tail.endswith(("ss", "us")):
        tail = tail[:-1]
    words[-1] = tail
    return " ".join(words)


def parse_placement_public(text):
    if type(text) is not str or not text.strip():
        return Parsed((), ("empty_or_invalid_text",))
    match = _PLACEMENT.fullmatch(text.strip())
    find_two = False
    if match is None:
        match = _FIND_TWO.fullmatch(text.strip())
        find_two = match is not None
    if match is None:
        return Parsed((), ("unsupported_or_ambiguous_placement_goal",))
    raw_object = _normal(match.group("object"))
    target = _normal(match.group("target"))
    count = 2 if find_two or ("two" in match.groupdict() and match.group("two")) else 1
    goal_object = _singular(raw_object) if count == 2 else raw_object
    if (not goal_object or not target or goal_object == target
            or goal_object.startswith(_STATE_PREFIXES)):
        return Parsed((), ("invalid_or_ambiguous_placement_roles",))
    relation = match.group("relation").lower()
    span_start, span_end = 0, len(text)
    values = (
        ("tool", "alfworld"),
        ("selection.entity_type", "portable_object"),
        ("selection.entities", [goal_object]),
        ("placement.required_count", count),
        ("placement.relation", relation),
        ("placement.preconditions", ["object_held_before_place"]),
        ("mutation.target", target),
        ("mutation.op", "place"),
        ("order", ["locate", "pick", "place", "verify"]),
    )
    return Parsed(tuple(Fact(path, value, span_start, span_end) for path, value in values), ())


def alfworld_placement_parser_registry():
    return ContractParserRegistry((ContractParser(
        "alfworld", "alfworld-placement-contract-v1", parse_placement_public,
        parser_source_sha256(parse_placement_public)),))


ALFWORLD_PLACEMENT_PARSER_REGISTRY = alfworld_placement_parser_registry()
