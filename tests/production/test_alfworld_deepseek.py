import time

import pytest

from m6_memory_runner.alfworld_deepseek import (
    DeepSeekActorProvider, canonical_admissible_action,
)
from m6_memory_runner.alfworld_production_runner import InvalidProviderAction


def response(*, content="Thought: inspect\nAction: look", hit=3, miss=7,
             prompt=10, completion=4, total=14, tool_calls=None,
             reasoning=None, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {
        "content": content, "tool_calls": tool_calls, "reasoning_content": reasoning}}],
        "usage": {"prompt_tokens": prompt, "prompt_cache_hit_tokens": hit,
                  "prompt_cache_miss_tokens": miss, "completion_tokens": completion,
                  "completion_tokens_details": {"reasoning_tokens": 0},
                  "total_tokens": total}}


def test_recorded_response_contract_and_frozen_request():
    calls = []
    def transport(**kwargs):
        calls.append(kwargs); time.sleep(.002); return response()
    result = DeepSeekActorProvider(transport).complete(prompt="x", model="deepseek-flash",
        temperature=0, max_output_tokens=512, task_id="t", method="No Memory",
        available_actions=("look",))
    assert result.action == "look" and result.usage.input_tokens == 10
    assert result.usage.cached_input_tokens == 3 and result.usage.latency_seconds > 0
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "tools" not in calls[0] and calls[0]["stream"] is False


@pytest.mark.parametrize("changed", [
    {"prompt": 11}, {"hit": None}, {"completion": None}, {"total": 99},
    {"tool_calls": [{"id": "unexpected"}]}, {"reasoning": "unexpected"},
    {"finish": "length"}, {"content": "no action"},
])
def test_usage_and_message_anomalies_fail_closed_without_retry(changed):
    calls = []
    def transport(**kwargs): calls.append(kwargs); return response(**changed)
    with pytest.raises(Exception):
        DeepSeekActorProvider(transport).complete(prompt="x", model="deepseek-flash",
            temperature=0, max_output_tokens=512, task_id="t", method="CSEM Full",
            available_actions=("look",))
    assert len(calls) == 1


@pytest.mark.parametrize(("rendered", "expected"), [
    ("look", "look"),
    ("`GO TO CABINET 1`", "go to cabinet 1"),
    ("move apple 2 to countertop 2.", "move apple 2 to countertop 2"),
    ("  take   bowl 1   from cabinet 1  ", "take bowl 1 from cabinet 1"),
])
def test_semantics_preserving_action_format_normalization(rendered, expected):
    assert canonical_admissible_action(rendered, (expected, "inventory")) == expected


def test_illegal_action_is_not_fuzzily_repaired_and_preserves_paid_usage():
    calls = []
    def transport(**kwargs):
        calls.append(kwargs)
        return response(content="Thought: inspect\nAction: take bowl 2 from cabinet 1")
    with pytest.raises(InvalidProviderAction) as caught:
        DeepSeekActorProvider(transport).complete(prompt="x", model="deepseek-flash",
            temperature=0, max_output_tokens=512, task_id="t", method="No Memory",
            available_actions=("take bowl 1 from cabinet 1", "inventory"))
    error = caught.value
    assert error.parsed_action == "take bowl 2 from cabinet 1"
    assert error.available_actions == ("take bowl 1 from cabinet 1", "inventory")
    assert error.usage.input_tokens == 10 and error.usage.output_tokens == 4
    assert len(calls) == 1


def test_extra_explanation_is_not_silently_mapped_to_an_action():
    assert canonical_admissible_action(
        "look and then go to cabinet 1", ("look", "go to cabinet 1")) is None

