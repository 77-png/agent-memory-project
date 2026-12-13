"""Strict common task result with explicit unavailable legacy fields."""
from dataclasses import asdict, dataclass
import re

from .schema import canonical, require


@dataclass(frozen=True)
class CommonTaskResult:
    schema_version: str
    benchmark_id: str
    benchmark_version: str | None
    task_id: str
    method: str
    seed: int | None
    status: str
    official_success: bool | None
    official_score: float | None
    steps: int | None
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    reasoning_tokens: int | None
    api_cost_usd: float | None
    provider_latency_seconds: float | None
    wall_seconds: float | None
    memory_operations: dict
    parser_gate: dict
    failure_reason: str | None
    provenance: dict
    unavailable_fields: tuple[str, ...]

    def __post_init__(self):
        require(self.schema_version == "csem-common-task-result-v1", "Unsupported common result")
        require(type(self.benchmark_id) is str and re.fullmatch(r"[a-z][a-z0-9_-]*", self.benchmark_id)
                and type(self.task_id) is str and bool(self.task_id)
                and type(self.method) is str and bool(self.method), "Invalid common result identity")
        require(self.status in {"completed", "failed", "budget_stopped", "evaluation_blocked"},
                "Invalid common result status")
        require(self.official_success is None or type(self.official_success) is bool, "Invalid success value")
        for value in (self.steps, self.input_tokens, self.output_tokens,
                      self.cached_input_tokens, self.reasoning_tokens):
            require(value is None or (type(value) is int and value >= 0), "Invalid common count")
        for value in (self.official_score, self.api_cost_usd,
                      self.provider_latency_seconds, self.wall_seconds):
            require(value is None or (type(value) in (int, float) and value >= 0), "Invalid common metric")
        require(type(self.memory_operations) is dict and type(self.parser_gate) is dict
                and type(self.provenance) is dict and type(self.unavailable_fields) is tuple,
                "Invalid common result structure")
        canonical(asdict(self))

    @classmethod
    def from_appworld_legacy(cls, row, *, benchmark_version=None, provenance=None):
        """Map only observed fields. Missing values remain None and are named."""
        require(type(row) is dict, "Invalid legacy result")
        metrics = row.get("metrics") if type(row.get("metrics")) is dict else {}
        memory = row.get("memory") if type(row.get("memory")) is dict else {}
        audit = row.get("retrieval_adaptation") if type(row.get("retrieval_adaptation")) is dict else {}

        def first(*paths):
            for container, key in paths:
                if key in container:
                    return container[key]
            return None

        values = {
            "official_success": first((row, "official_success")),
            "steps": first((row, "rounds")),
            "input_tokens": first((metrics, "input_tokens"), (row, "task_input_tokens")),
            "output_tokens": first((metrics, "output_tokens"), (row, "task_output_tokens")),
            "cached_input_tokens": first((metrics, "cached_input_tokens")),
            "reasoning_tokens": first((metrics, "reasoning_tokens")),
            "api_cost_usd": first((metrics, "api_cost_usd"), (row, "task_usd")),
            "provider_latency_seconds": first((metrics, "provider_latency_seconds"), (row, "task_latency_seconds")),
            "wall_seconds": first((metrics, "wall_seconds"), (row, "wall_seconds")),
        }
        unavailable = [key for key, value in values.items() if value is None]
        if "official_score" not in row:
            unavailable.append("official_score")
        memory_operations = {key: memory[key] for key in (
            "formation_added", "retrieval_count", "injection_count", "injection_tokens",
            "snapshot_before_count", "snapshot_after_count", "snapshot_after_bytes") if key in memory}
        parser_gate = {key: memory[key] for key in ("compatible", "conflict", "unknown") if key in memory}
        if "decisions" in audit:
            parser_gate["decisions"] = audit["decisions"]
        return cls("csem-common-task-result-v1", "appworld", benchmark_version,
            row.get("task_id"), row.get("method"), row.get("seed"), row.get("status", "failed"),
            values["official_success"], row.get("official_score"), values["steps"],
            values["input_tokens"], values["output_tokens"], values["cached_input_tokens"],
            values["reasoning_tokens"], values["api_cost_usd"], values["provider_latency_seconds"],
            values["wall_seconds"], memory_operations, parser_gate, row.get("failure_reason"),
            dict(provenance or {}), tuple(sorted(set(unavailable))))

    def to_dict(self):
        return asdict(self)

