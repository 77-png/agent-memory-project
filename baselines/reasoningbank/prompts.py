"""Frozen AppWorld adaptations of the ReasoningBank judge/extraction prompts."""
import json

from .schema import canonical


JUDGE_SYSTEM = """You evaluate an AppWorld agent using only the public task and the trajectory the Actor actually saw. Decide whether every requested constraint was completed. Never assume hidden state, an official score, a reference answer, or an unprinted tool result. If the visible evidence is insufficient, return unknown. Return exactly one JSON object: {"status":"success|failure|unknown","rationale":"..."}."""

SUCCESS_EXTRACT_SYSTEM = """Extract reusable reasoning memories from a successful AppWorld trajectory. First determine why the visible trajectory supports success. Return a JSON array of one to three non-overlapping objects, each with exactly title, description, and content. Prefer concrete reusable procedures. Do not preserve credentials, literal answers, or task-specific entity values."""

FAILURE_EXTRACT_SYSTEM = """Extract reusable prevention or recovery memories from a failed AppWorld trajectory. First determine why the visible trajectory failed. Return a JSON array of one to three non-overlapping objects, each with exactly title, description, and content. Prefer actionable recovery procedures. Do not preserve credentials, literal answers, or task-specific entity values."""


def trajectory_user_message(public_query, actor_visible_trajectory, judgment=None):
    value={"public_query":public_query,"actor_visible_trajectory":actor_visible_trajectory}
    if judgment is not None:
        value["proxy_judgment"]={"status":judgment.status,"rationale":judgment.rationale}
    return canonical(value)


def parse_json_object(text):
    if type(text) is not str: raise TypeError("Provider content must be text")
    try:value=json.loads(text)
    except json.JSONDecodeError as exc: raise ValueError("Provider returned invalid JSON") from exc
    if type(value) is not dict: raise ValueError("Provider must return one JSON object")
    return value


def parse_json_array(text):
    if type(text) is not str: raise TypeError("Provider content must be text")
    try:value=json.loads(text)
    except json.JSONDecodeError as exc: raise ValueError("Provider returned invalid JSON") from exc
    if type(value) is not list: raise ValueError("Provider must return one JSON array")
    return value
