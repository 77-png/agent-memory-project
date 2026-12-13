"""Protocol-strict aggregation for genuine prequential online-learning curves.

This module never runs an Agent or updates Memory. It accepts post-run rows only
after each task was predicted before its update, and refuses incomplete/mixed
protocols so static aggregate success cannot be mislabeled as a learning curve.
"""
from dataclasses import dataclass, asdict

from csem.schema import require


BASELINE_METHODS = ("No Memory", "Basic Strategy Memory", "CSEM Full")


@dataclass(frozen=True)
class PrequentialPoint:
    protocol_id: str
    method: str
    position: int
    task_id: str
    success_before_update: bool
    actor_calls: int
    input_tokens: int
    output_tokens: int
    provider_latency_seconds: float
    cost_usd: float
    memory_bytes_after_update: int
    update_committed: bool

    def __post_init__(self):
        require(type(self.protocol_id) is str and bool(self.protocol_id), "Missing protocol id")
        require(self.method in BASELINE_METHODS and type(self.position) is int and self.position >= 1,
                "Invalid method/position")
        require(type(self.task_id) is str and bool(self.task_id), "Invalid task id")
        require(type(self.success_before_update) is bool and type(self.update_committed) is bool,
                "Prequential ordering flags must be explicit")
        require(all(type(x) is int and x >= 0 for x in
                    (self.actor_calls,self.input_tokens,self.output_tokens,self.memory_bytes_after_update)),
                "Invalid count")
        require(type(self.provider_latency_seconds) is float and self.provider_latency_seconds >= 0
                and type(self.cost_usd) is float and self.cost_usd >= 0, "Invalid metric")


def build_prequential_curves(points, *, protocol_id, task_order,
                               methods=BASELINE_METHODS):
    """Return one cumulative curve per method after strict paired-stream checks."""
    require(type(task_order) is tuple and bool(task_order) and
            all(type(x) is str and x for x in task_order), "Invalid task order")
    require(tuple(methods) == BASELINE_METHODS, "Baseline matrix drift")
    points=tuple(points)
    require(len(points)==len(task_order)*len(methods), "Incomplete paired stream")
    require(all(x.protocol_id==protocol_id for x in points), "Mixed experiment protocols")
    curves={}
    for method in methods:
        rows=sorted((x for x in points if x.method==method),key=lambda x:x.position)
        require(tuple(x.position for x in rows)==tuple(range(1,len(task_order)+1)),
                "Missing or duplicate stream position")
        require(tuple(x.task_id for x in rows)==task_order, "Task-order drift")
        cumulative={"successes":0,"actor_calls":0,"input_tokens":0,"output_tokens":0,
                    "provider_latency_seconds":0.0,"cost_usd":0.0}
        curve=[]
        for row in rows:
            # A point is valid only when success was measured before this task's update.
            require(row.update_committed, "Task update was not committed")
            cumulative["successes"]+=int(row.success_before_update)
            for key in ("actor_calls","input_tokens","output_tokens"):
                cumulative[key]+=getattr(row,key)
            cumulative["provider_latency_seconds"]+=row.provider_latency_seconds
            cumulative["cost_usd"]+=row.cost_usd
            curve.append({"training_tasks_seen_before_prediction":row.position-1,
              "position":row.position,"task_id":row.task_id,
              "success_before_update":row.success_before_update,
              "cumulative_successes":cumulative["successes"],
              "prequential_success_rate":cumulative["successes"]/row.position,
              "cumulative_actor_calls":cumulative["actor_calls"],
              "cumulative_input_tokens":cumulative["input_tokens"],
              "cumulative_output_tokens":cumulative["output_tokens"],
              "cumulative_provider_latency_seconds":cumulative["provider_latency_seconds"],
              "cumulative_cost_usd":cumulative["cost_usd"],
              "memory_bytes_after_update":row.memory_bytes_after_update})
        curves[method]=curve
    return {"protocol_id":protocol_id,"evaluation":"prequential_predict_then_update",
            "task_order":list(task_order),"methods":list(methods),"curves":curves}


def production_rows_to_prequential_points(rows, *, protocol_id, task_order,
                                            methods=BASELINE_METHODS):
    """Convert the unified Production schema without weakening curve checks."""
    require(type(rows) in (list,tuple), "Production rows must be a sequence")
    points=[]
    for row in rows:
        require(type(row) is dict and row.get("schema_version")=="m6-unified-result-v1",
                "Unsupported Production result schema")
        require(row.get("protocol_id")==protocol_id, "Mixed Production protocol")
        require(row.get("update_committed") is True, "Uncommitted task cannot enter curve")
        usage=row.get("metrics") or {};memory=row.get("memory") or {}
        points.append(PrequentialPoint(
            protocol_id=protocol_id, method=row.get("method"), position=row.get("position"),
            task_id=row.get("task_id"), success_before_update=row.get("official_success"),
            actor_calls=usage.get("actor_calls"), input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            provider_latency_seconds=usage.get("provider_latency_seconds"),
            cost_usd=usage.get("api_cost_usd"),
            memory_bytes_after_update=memory.get("snapshot_after_bytes"),
            update_committed=row.get("update_committed")))
    # Invoke the strict builder here so conversion cannot emit a misleading partial stream.
    build_prequential_curves(points,protocol_id=protocol_id,task_order=task_order,methods=methods)
    return points

