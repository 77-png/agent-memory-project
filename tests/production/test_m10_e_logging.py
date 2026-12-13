import json
import socket

import pytest

from experiments.m6_memory_runner.m10_e_logging import EvaluationJournal


@pytest.mark.parametrize("method", [
    "No Memory", "Trajectory Memory", "ReasoningBank-Adapted", "CSEM Full", "A-CSEM",
])
def test_shared_contract_is_offline_and_settles_failures(tmp_path, monkeypatch, method):
    def blocked(*args, **kwargs):
        raise AssertionError("unexpected network access")

    monkeypatch.setattr(socket, "socket", blocked)
    path = tmp_path / "audit.jsonl"
    with path.open("x", encoding="utf8") as stream:
        journal = EvaluationJournal(stream, {"run_id": "fixture", "method": method})
        with pytest.raises(ValueError), journal.span("environment_step"):
            raise ValueError("synthetic fixture")
        journal.retrieval(query_id="q", bank_hash="fixture", candidates=["u"],
                          eligible_ids=["u"], selected_ids=["u"], packed_ids=["u"])
        journal.injection(request_id="r", unit_ids=["u"], memory_bytes="雪".encode(),
                          prompt_sha256="fixture", slot_schema="fixture")
        journal.bank(before=b"[]", after=b"[1]", partitions={"global": 1},
                     operation="update", outcome="committed")
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    assert all(row["method"] == method for row in rows)
    assert rows[2]["span_id"] == rows[1]["event_id"]
    assert rows[2]["exception_signature"] == "builtins.ValueError"
    assert rows[2]["latency_ns"] >= 0
    assert rows[3]["relevance"] is None
    assert rows[4]["memory_bytes"] == 3
    assert rows[5]["growth_bytes"] == 1


def test_production_scope_binds_actual_context_and_world_call(tmp_path, monkeypatch):
    from experiments.m6_memory_runner.m10_e_logging import (
        measure_retrieval, observe_transport_memory, observed_execute, production_task,
    )

    def blocked(*args, **kwargs):
        raise AssertionError("unexpected network access")

    monkeypatch.setattr(socket, "socket", blocked)

    class World:
        def execute(self, action):
            return action.upper()

    world = World()
    path = tmp_path / "entry.jsonl"
    with production_task(path, {"run_id": "test", "method": "CSEM Full"},
                         task_id="synthetic:1", order_index=1) as terminal:
        context, _ = measure_retrieval(lambda: ('[{"id":"u1"}]', {}))
        observe_transport_memory([{"content": "unrelated"}])
        observe_transport_memory([{"content": "Memory: " + context}])
        with observed_execute(world):
            assert world.execute("look") == "LOOK"
        terminal["terminal_status"] = "completed"

    assert "execute" not in vars(world)
    rows = [json.loads(row) for row in path.read_text().splitlines()]
    injected = [row["data"]["unit_ids"] for row in rows if row["event"] == "transport_memory"]
    assert injected == [["u1"]]
    assert any(row.get("operation") == "environment_step" and row["event"] == "operation_settled"
               for row in rows)
