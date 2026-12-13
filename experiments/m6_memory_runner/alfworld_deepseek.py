"""Strict DeepSeek Chat Completions binding for the ALFWorld actor.

Construction and parsing are transport-injected. Importing this module and all
tests are network-free. No retry is performed because a timeout may be billed.
"""
from __future__ import annotations

import re

from csem.schema import SchemaError, require
from .alfworld_production_runner import (
    ActorResponse, InvalidProviderAction, ProviderResponseFailure, ProviderUsage,
)
from .clocking import call_with_monotonic_latency


MODEL_ID = "deepseek-flash"
MODEL_VERSION = "DeepSeek-V4.1-Flash-1017"
API_BASE_URL = "https://api.deepseek.com"
THINKING = {"type": "disabled"}


def _format_key(action):
    """Normalize presentation only; never repair verbs, entities, or numbers."""
    value = " ".join(action.strip().split())
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("`", "'", '"'):
        value = value[1:-1].strip()
    if value.endswith("."):
        value = value[:-1].rstrip()
    return value.casefold()


def canonical_admissible_action(parsed_action, available_actions):
    if parsed_action in available_actions:
        return parsed_action
    key = _format_key(parsed_action)
    matches = [item for item in available_actions if _format_key(item) == key]
    return matches[0] if len(matches) == 1 else None


def _usage(response):
    require(isinstance(response, dict), "Provider response must be a mapping")
    usage = response.get("usage")
    require(isinstance(usage, dict), "Provider usage missing")
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    hit = usage.get("prompt_cache_hit_tokens")
    miss = usage.get("prompt_cache_miss_tokens")
    details = usage.get("prompt_tokens_details") or {}
    if hit is None:
        hit = details.get("cached_tokens")
    require(all(type(value) is int and value >= 0 for value in
                (prompt, completion, hit, miss)), "Provider token usage incomplete")
    require(prompt == hit + miss, "Prompt token/cache accounting mismatch")
    completion_details = usage.get("completion_tokens_details") or {}
    reasoning = completion_details.get("reasoning_tokens", 0)
    require(type(reasoning) is int and 0 <= reasoning <= completion,
            "Reasoning token accounting mismatch")
    total = usage.get("total_tokens")
    require(type(total) is int and total == prompt + completion,
            "Provider total token accounting mismatch")
    return prompt, completion, hit, reasoning


def _message(response):
    choices = response.get("choices")
    require(isinstance(choices, list) and len(choices) == 1, "Provider choices mismatch")
    choice = choices[0]
    require(choice.get("finish_reason") == "stop", "Provider response did not finish cleanly")
    message = choice.get("message")
    require(isinstance(message, dict), "Provider message missing")
    require(not message.get("tool_calls"), "Unexpected Provider tool call")
    require(not message.get("reasoning_content"), "Thinking content returned while disabled")
    content = message.get("content")
    require(type(content) is str and bool(content.strip()), "Provider content missing")
    thought = re.search(r"(?:^|\n)Thought:\s*(.+?)(?:\nAction:|$)", content, re.S)
    action = re.search(r"(?:^|\n)Action:\s*([^\r\n]+)\s*$", content)
    require(action is not None, "Provider response lacks exact Action line")
    return thought.group(1).strip() if thought else "", action.group(1).strip(), content


class DeepSeekActorProvider:
    """Non-streaming, no-retry actor. The injected transport owns credentials."""
    network = True
    supports_usage_callback = True

    def __init__(self, transport):
        require(callable(transport), "DeepSeek transport must be callable")
        self.transport = transport
        self.calls = 0

    def complete(self, *, prompt, model, temperature, max_output_tokens,
                 task_id, method, available_actions, usage_callback=None):
        require(model == MODEL_ID, "DeepSeek model drift")
        require(temperature == 0, "Actor temperature drift")
        require(type(max_output_tokens) is int and max_output_tokens > 0,
                "Invalid output limit")
        # ALFWorld uses an exact textual admissible-action interface. Provider
        # tools and server-side web/search are deliberately absent.
        request = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": temperature, "max_tokens": max_output_tokens,
                   "stream": False, "extra_body": {"thinking": THINKING}}
        response, elapsed = call_with_monotonic_latency(self.transport, **request)
        self.calls += 1
        try:
            prompt_tokens, completion_tokens, cached, reasoning = _usage(response)
        except SchemaError as error:
            raise ProviderResponseFailure("provider_usage_invalid",
                failure_class="system_integrity_failure") from error
        usage = ProviderUsage(prompt_tokens, completion_tokens, cached, reasoning, float(elapsed))
        if usage_callback is not None:
            usage_callback(usage)
        try:
            thought, parsed_action, raw_content = _message(response)
        except SchemaError as error:
            message = str(error)
            failure_class = ("model_output_failure"
                             if message in {"Provider content missing",
                                            "Provider response lacks exact Action line"}
                             else "system_integrity_failure")
            reason = ("provider_content_missing" if message == "Provider content missing"
                      else "provider_output_invalid" if failure_class == "model_output_failure"
                      else "provider_response_integrity_failure")
            raise ProviderResponseFailure(reason, failure_class=failure_class,
                                          usage=usage) from error
        action = canonical_admissible_action(parsed_action, available_actions)
        if action is None:
            raise InvalidProviderAction(raw_content=raw_content, parsed_action=parsed_action,
                available_actions=available_actions, usage=usage)
        return ActorResponse(thought, action, usage)

