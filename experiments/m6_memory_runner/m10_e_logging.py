"""M10-E append-only instrumentation for independent runners."""
import hashlib
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic_ns


class EvaluationJournal:
    def __init__(self, stream, contract):
        self.stream = stream
        self.context = {"run_id": contract["run_id"], "method": contract["method"]}
        if "scope_id" in contract:
            self.context["scope_id"] = contract["scope_id"]
        self.sequence = 0
        self.emit("contract", contract=contract, duration_unit="ns", clock="process_monotonic")

    def emit(self, event, **payload):
        self.sequence += 1
        row = {**payload, **self.context, "event": event, "event_id": self.sequence}
        self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        return self.sequence

    @contextmanager
    def span(self, operation, **fields):
        start = monotonic_ns()
        span_id = self.emit("operation_started", operation=operation, start_ns=start, **fields)
        result = {}
        failure = None
        try:
            yield result
        except BaseException as exc:
            failure = f"{type(exc).__module__}.{type(exc).__qualname__}"
            raise
        finally:
            end = monotonic_ns()
            self.emit("operation_settled", operation=operation, span_id=span_id,
                      start_ns=start, end_ns=end, latency_ns=end - start,
                      exception_signature=failure, **fields, **result)

    def run_task(self, runner, task, *, order_index, attempt_id):
        self.context.update(task_id=task["task_id"], order_index=order_index, attempt_id=attempt_id)
        try:
            with self.span("task") as event:
                result = runner.run_task(task)
                event.update(terminal_status=result.get("status"),
                             terminal_reason=result.get("termination_reason"),
                             error_signature=result.get("failure_reason"),
                             world_close=result.get("world_close", "unavailable"))
                return result
        finally:
            for field in ("task_id", "order_index", "attempt_id"):
                self.context.pop(field)

    def retrieval(self, *, query_id, bank_hash, candidates, eligible_ids, selected_ids,
                  packed_ids, labels=None, truncation_reason=None):
        self.emit("retrieval_decision", query_id=query_id, bank_hash=bank_hash,
                  candidates=candidates, eligible_ids=eligible_ids, selected_ids=selected_ids,
                  packed_ids=packed_ids, relevance=labels,
                  relevance_missing="awaiting_review" if labels is None else None,
                  truncation_reason=truncation_reason)

    def injection(self, *, request_id, unit_ids, memory_bytes, prompt_sha256, slot_schema):
        self.emit("transport_injection", request_id=request_id, unit_ids=unit_ids,
                  memory_bytes=len(memory_bytes),
                  memory_sha256=hashlib.sha256(memory_bytes).hexdigest(),
                  prompt_sha256=prompt_sha256, slot_schema=slot_schema)

    def bank(self, *, before, after, partitions, operation, outcome, **lineage):
        self.emit("bank_operation", operation=operation, outcome=outcome,
                  pre_sha256=hashlib.sha256(before).hexdigest(),
                  post_sha256=hashlib.sha256(after).hexdigest(),
                  pre_bytes=len(before), post_bytes=len(after),
                  growth_bytes=len(after) - len(before), partitions=partitions, **lineage)


_active_evaluation = ContextVar("m10_e_active_evaluation", default=None)


@contextmanager
def production_task(path, contract, *, task_id, order_index, requested_seed=None):
    """Use a private sidecar after the entry point has passed its existing guards."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf8") as stream:
        journal = EvaluationJournal(stream, {**contract, "scope_id": f"{order_index}:{task_id}"})
        journal.context.update(task_id=task_id, order_index=order_index, attempt_id="1")
        token = _active_evaluation.set(journal)
        try:
            with journal.span("task", requested_seed=requested_seed) as terminal:
                yield terminal
        finally:
            _active_evaluation.reset(token)


def measure(operation, call, *args, **kwargs):
    journal = _active_evaluation.get()
    if journal is None:
        return call(*args, **kwargs)
    with journal.span(operation):
        return call(*args, **kwargs)


def production_event(kind, payload):
    journal = _active_evaluation.get()
    if journal is not None:
        journal.emit(kind, data=payload)


def production_bank(before, after, *, partitions, outcome):
    journal = _active_evaluation.get()
    if journal is not None:
        journal.bank(before=before.encode("utf8"), after=after.encode("utf8"),
                     partitions=partitions, operation="task_bank", outcome=outcome)


@contextmanager
def observed_execute(world):
    """Measure calls to the AppWorld World actually passed to the Actor."""
    execute = getattr(world, "execute", None)
    namespace = getattr(world, "__dict__", None)
    if not callable(execute) or namespace is None:
        production_event("measurement_unavailable", {"operation": "environment_step"})
        yield world
        return
    had_override = "execute" in namespace
    prior = namespace.get("execute")

    def observed(*args, **kwargs):
        return measure("environment_step", execute, *args, **kwargs)

    namespace["execute"] = observed
    try:
        yield world
    finally:
        if had_override:
            namespace["execute"] = prior
        else:
            namespace.pop("execute", None)


def measure_retrieval(call, *args, **kwargs):
    context, audit = measure("retrieval", call, *args, **kwargs)
    journal = _active_evaluation.get()
    if journal is not None:
        try:
            packed = json.loads(context) if context else []
        except (TypeError, ValueError):
            packed = None
        ids = None
        if isinstance(packed, list) and all(isinstance(item, dict) and
                                           isinstance(item.get("id"), str) for item in packed):
            ids = [item["id"] for item in packed]
        selected = audit.get("selected")
        if ids is None and isinstance(selected, list) and all(
                isinstance(item, dict) and isinstance(item.get("entry_id"), str)
                for item in selected):
            ids = [item["entry_id"] for item in selected]
        journal.memory_context = context
        journal.packed_ids = ids
        production_event("retrieval_output", {
            "packed_ids": ids, "packing_id_missing": ids is None,
            "context_bytes": len(context.encode("utf8")), "relevance": None,
        })
    return context, audit


def observe_transport_memory(messages):
    """Record IDs only when the complete rendered context reaches transport."""
    journal = _active_evaluation.get()
    context = getattr(journal, "memory_context", None)
    if context and any(context in item.get("content", "") for item in messages
                       if isinstance(item, dict) and isinstance(item.get("content"), str)):
        production_event("transport_memory", {
            "unit_ids": journal.packed_ids, "memory_bytes": len(context.encode("utf8")),
            "memory_sha256": hashlib.sha256(context.encode("utf8")).hexdigest(),
        })


def remember_memory(context, ids, candidate_ids):
    journal = _active_evaluation.get()
    if journal is not None:
        journal.memory_context = context
        journal.packed_ids = ids
        production_event("retrieval_output", {
            "candidate_ids": candidate_ids, "packed_ids": ids, "relevance": None,
        })
