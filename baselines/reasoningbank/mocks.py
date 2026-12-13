"""Deterministic, network-free test doubles. Not experimental model substitutes."""
import hashlib

from .schema import MemoryItem, ProxyJudgment


class FixedJudge:
    def __init__(self, status="success"): self.status=status
    def judge(self, public_query, actor_visible_trajectory):
        return ProxyJudgment(self.status, "Deterministic offline fixture judgment")


class FixedExtractor:
    def extract(self, public_query, actor_visible_trajectory, judgment):
        lesson = "reuse validated public tool observations" if judgment.status == "success" else "avoid repeating unsupported actions"
        return (MemoryItem("Check public observations", "Use for tasks with observable tool results.", lesson+" before the final action."),)


class DeterministicHashEmbedder:
    """Mock-only embedding with a stable byte-vector; never claim as paper fidelity."""
    model_id="mock-sha256-embedding-v1"
    def embed(self, text, task_type):
        if type(text) is not str or type(task_type) is not str: raise TypeError("Embedding inputs must be text")
        raw=hashlib.sha256(text.lower().encode()).digest()
        return tuple(float(x)/255.0 for x in raw)
