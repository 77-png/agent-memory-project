"""Fail-closed, hierarchical offline/real-run metering."""
from dataclasses import dataclass, asdict

from csem.schema import require, SchemaError


@dataclass(frozen=True)
class Usage:
    role: str
    task_id: str
    method: str
    input_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0
    usd: float = 0.0
    latency_seconds: float = 0.0
    storage_bytes: int = 0
    provider: str = "local"
    model: str = "none"
    reserved_usd: float = 0.0
    status: str = "success"
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0


class BudgetLedger:
    ROLES={"generator","actor","judge","extractor","embedding","formation","retrieval","adaptation","update","injection","storage","official_evaluation"}

    def __init__(self, per_task_usd, per_method_usd, total_usd):
        require(all(type(x) is float and x >= 0 for x in (per_task_usd,per_method_usd,total_usd)),"Invalid caps")
        self.caps=(per_task_usd,per_method_usd,total_usd); self.rows=[]; self.usage_unknown=False

    def reserve(self,task_id,method,maximum):
        require(type(maximum) is float and maximum >= 0,'Invalid reservation')
        require(not self.usage_unknown, "Experiment stopped after unknown usage")
        pt,pm,total=self.caps
        require(sum(x.usd for x in self.rows if x.task_id==task_id and x.method==method)+maximum<=pt+1e-12,'Per-task USD reservation exceeded')
        require(sum(x.usd for x in self.rows if x.method==method)+maximum<=pm+1e-12,'Per-method USD reservation exceeded')
        require(sum(x.usd for x in self.rows)+maximum<=total+1e-12,'Experiment USD reservation exceeded')

    def record(self,row):
        require(isinstance(row,Usage) and row.role in self.ROLES and
                all(type(x) is int and x >= 0 for x in (row.input_tokens,row.output_tokens,row.api_calls,row.storage_bytes)) and
                all(type(x) is int and x >= 0 for x in (row.cached_input_tokens,row.reasoning_tokens)) and
                type(row.usd) is float and row.usd >= 0 and type(row.latency_seconds) is float and row.latency_seconds >= 0 and
                type(row.provider) is str and bool(row.provider) and type(row.model) is str and bool(row.model) and
                type(row.reserved_usd) is float and row.reserved_usd >= 0 and
                row.status in {"success","provider_failure","budget_rejected","contract_failure"},
                "Invalid or incomplete usage row")
        candidate=self.rows+[row]; pt,pm,total=self.caps
        require(sum(x.usd for x in candidate if x.task_id==row.task_id and x.method==row.method)<=pt+1e-12,"Per-task USD cap exceeded")
        require(sum(x.usd for x in candidate if x.method==row.method)<=pm+1e-12,"Per-method USD cap exceeded")
        require(sum(x.usd for x in candidate)<=total+1e-12,"Experiment USD cap exceeded")
        self.rows.append(row)

    def record_actor(self, row):
        self.record(Usage("actor", row["task_id"], row["method"],
            input_tokens=row["input_tokens"], output_tokens=row["output_tokens"],
            cached_input_tokens=row["cached_input_tokens"], reasoning_tokens=row["reasoning_tokens"],
            api_calls=1, usd=row["actual_usd"], reserved_usd=row["reserved_usd"],
            latency_seconds=row["latency_seconds"]))

    def summary(self): return [asdict(x) for x in self.rows]

