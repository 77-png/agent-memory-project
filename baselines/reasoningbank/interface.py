"""Backward-compatible protocol exports for the implemented offline adapter."""
from typing import Protocol
from .schema import MemoryItem, ProxyJudgment


class ReasoningBankJudge(Protocol):
    def judge(self, public_query: str, actor_visible_trajectory: tuple[dict,...]) -> ProxyJudgment: ...


class ReasoningBankExtractor(Protocol):
    def extract(self, public_query: str, actor_visible_trajectory: tuple[dict,...],
                judgment: ProxyJudgment) -> tuple[MemoryItem,...]: ...


def validate_extraction(items):
    if type(items) is not tuple or not 1 <= len(items) <= 3 or not all(isinstance(x,MemoryItem) for x in items):
        raise ValueError('ReasoningBank extraction must contain one to three strict items')
    return items
