"""Strict adapters for text-memory and chat-message token-counting contracts."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TokenCounters:
    raw_message_counter: object

    def __post_init__(self):
        if not callable(self.raw_message_counter):
            raise TypeError("raw_message_counter must be callable")

    def count_messages(self, messages):
        if not isinstance(messages, list) or not all(
            isinstance(item, dict) and isinstance(item.get("role"), str)
            and isinstance(item.get("content"), str) for item in messages
        ):
            raise TypeError("Message Token Counter requires list[dict] with string role/content")
        count=self.raw_message_counter(messages)
        if type(count) is not int or count < 0:
            raise ValueError("Message Token Counter returned an invalid count")
        return count

    def count_text(self, text):
        if not isinstance(text, str):
            raise TypeError("Text Token Counter requires str")
        # Standalone user-message framing is included. This is conservative for
        # the 4000-token memory-only allowance; the actual full prompt is counted
        # separately with count_messages at the frozen LLM boundary.
        return self.count_messages([{"role":"user","content":text}])


def bind_token_counters(raw_message_counter):
    return TokenCounters(raw_message_counter)
