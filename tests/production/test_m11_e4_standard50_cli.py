"""Exercise the real __main__ authorization and paid-mode dispatch offline."""
import hashlib
import json
import runpy
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.m6_memory_runner import alfworld_execution_cli
from experiments.m6_memory_runner.alfworld_dry_run import RecordedNativeWorld, offline_count_tokens
from experiments.m6_memory_runner.alfworld_production_runner import ActorWorldSession
from experiments.m6_memory_runner.alfworld_standard50_native import Standard50NativeFactory

MODULE = "experiments.m6_memory_runner.alfworld_standard50_e4"
MANIFEST = Path("reports/m11_e4/standard50_manifest.json")


def test_production_cli_recorded_single_attempt(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    if not Path("/home/angel/.cache/alfworld/json_2.1.1").is_dir():
        pytest.skip("Target WSL cache required")

    def deny(*args, **kwargs):
        raise AssertionError("External socket disabled in CLI regression")

    monkeypatch.setattr(socket, "socket", deny)
    plan = json.loads(MANIFEST.read_text())
    path = tmp_path / "cli_fixture.json"
    output = tmp_path / "results"
    record = tmp_path / "synthetic_approval.json"
    plan["result_directory"] = str(output)
    path.write_text(json.dumps(plan), encoding="utf8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    requests, sessions = [], []

    def world(self, task):
        session = ActorWorldSession(RecordedNativeWorld("put an apple in box.", ["take apple from table"]))
        self.sessions.append(session)
        sessions.append(session)
        return session

    def transport(**kwargs):
        requests.append(kwargs)
        return {"id": str(len(requests)), "choices": [{
            "message": {"content": "Thought: recorded\nAction: take apple from table"}, "finish_reason": "stop",
        }], "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                       "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 10}}

    monkeypatch.setattr(Standard50NativeFactory, "__call__", world)
    monkeypatch.setattr(alfworld_execution_cli, "openai_transport_factory", lambda plan: transport)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(token_counter=lambda **kw:
                        offline_count_tokens(kw["messages"][0]["content"])))

    def cli(mode):
        monkeypatch.setattr(sys, "argv", [MODULE, mode, "--manifest", str(path), "--sha256", sha,
                                        "--record", str(record)])
        runpy.run_module(MODULE, run_name="__main__")

    cli("preflight")
    assert "checks passed for 50" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt: "wrong")
    with pytest.raises(SystemExit):
        cli("authorize")
    assert "Approval phrase mismatch" in capsys.readouterr().err
    assert not record.exists()
    monkeypatch.setattr("builtins.input", lambda prompt: f"APPROVE STANDARD50 {sha} USD 7.50")
    cli("authorize")
    assert "Approval record created" in capsys.readouterr().out
    assert record.is_file()
    cli("real")
    marker = record.with_name(record.name + ".consumed.json")
    assert marker.is_file()
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert [(r["method"], r["task_id"]) for r in rows] == [
        (m, task["task_id"]) for m in plan["methods"] for task in plan["tasks"]
    ]
    assert all(r["status"] == "completed" and r["official_success"] for r in rows)
    assert len(requests) == len(sessions) == 150 and all(s.closed for s in sessions)
    assert len((output / "usage_settlement.jsonl").read_text().splitlines()) == 150
    events = [json.loads(line) for line in (output / "telemetry.jsonl").read_text().splitlines()]
    assert sum(r["event"] == "operation_started" and r["operation"] == "task" for r in events) == 150
    with pytest.raises(SystemExit):
        cli("real")
    assert "Output directory occupied" in capsys.readouterr().err
    output.rename(tmp_path / "preserved_results")
    with pytest.raises(SystemExit):
        cli("real")
    assert "Approval already consumed" in capsys.readouterr().err
    assert len(requests) == 150
