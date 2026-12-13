"""WSL acceptance for the formal CLI using isolated authorization and no network."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import pytest

from appworld_formal50 import production
from appworld_formal50.contract import METHODS, validate_contract


@pytest.mark.skipif(sys.platform != "linux", reason="requires the target WSL AppWorld installation")
def test_formal_cli_recorded(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Network attempted during recorded acceptance")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    manifest = production.REPO / "artifacts/m8_appworld_formal50/manifest.json"
    plan = production.read(manifest)
    ace = Path(plan["appworld_root"])
    with pytest.raises(ValueError, match="environment mismatch"):
        production.main(["validate-only", "--manifest", str(manifest), "--manifest-sha256",
                         production.sha256(manifest), "--appworld-root", str(tmp_path)])
    production.bind_environment(plan, ace)
    from experiments.m6_memory_runner import authorization
    from m6_memory_runner import six_method_runtime
    from experiments.m6_memory_runner.factories import bind_production_factories
    from experiments.m6_memory_runner.reasoningbank_preflight import (
        InjectedChatTransport, InjectedLocalBGEBackend,
    )
    from experiments.m6_memory_runner.runtime_config import build_v11_config

    monkeypatch.setattr(authorization, "validate_credential_environment", lambda _: None)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    dev = (ace / "data/datasets/dev.txt").read_text().splitlines()[0]
    assert dev not in plan["task_ids"]
    calls, opened, closed = [], [], []
    memory = InjectedChatTransport()

    def launch(label, ids, *, native=False, failure_role=None):
        draft = {**plan, "task_ids": ids, "max_react_rounds": 1,
                 "reasoningbank": {**plan["reasoningbank"], "storage_budget_bytes": 64 * 1024 * 1024},
                 "result_directory": str(tmp_path / label)}
        if not native:
            dataset = tmp_path / "synthetic.json"
            dataset.write_text(json.dumps({"tasks": [
                {"task_id": task, "semantic_category": "information_oriented"} for task in ids]}))
            if len(ids) == 50:
                validate_contract({**draft, "dataset_sha256": production.sha256(dataset)}, dataset)
        source = tmp_path / (label + "-manifest.json")
        source.write_text(json.dumps(draft))
        digest = production.sha256(source)
        record = tmp_path / (label + "-isolated.json")
        record.write_text(json.dumps({"authorization_id": "isolated-recorded", "manifest_sha256": digest,
                                      "paid_execution": True, "single_use": True,
                                      "approval": production.approval(digest)}))
        monkeypatch.setattr("builtins.input", lambda _: production.approval(digest))
        bundle = bind_production_factories(ace, draft)

        def recorded(**kwargs):
            if "extra_body" in kwargs:
                role = "actor"
                result = {"choices": [{"message": {"content":
                    "```python\nprint('recorded development fixture')\n```" if native else "recorded"}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40}}
            else:
                role = "Extractor" if kwargs["temperature"] == 1.0 else "Judge"
                result = memory(**kwargs)
            calls.append(role)
            if role == failure_role:
                raise TimeoutError("recorded unknown settlement")
            return {**result, "id": f"recorded-{len(calls)}"}

        @contextmanager
        def world(task, experiment):
            opened.append(task)
            try:
                if native:
                    with bundle.world_factory(task, experiment) as instance:
                        yield instance
                else:
                    yield SimpleNamespace(task_id=task, task_completed=lambda: False,
                                          task=SimpleNamespace(instruction="Public fixture query",
                                                               supervisor={}, app_descriptions={}))
            finally:
                closed.append(task)

        injected = replace(bundle, provider_factory=lambda: recorded, world_factory=world,
                           tokenizer_factory=lambda _: lambda messages: 120)
        if not native:
            injected = replace(injected, official_evaluator=lambda *_: (
                SimpleNamespace(success=False, pass_count=0, fail_count=1, num_tests=1), None))
        configs = {m: build_v11_config(draft, m, ace) for m in METHODS}
        monkeypatch.setattr(production, "validate", lambda *_: (injected, configs))
        argv = ["run", "--manifest", str(source), "--manifest-sha256", digest,
                "--appworld-root", str(ace), "--authorization-record", str(record)]
        journal = tmp_path / (label + ".attempt.journal.jsonl")
        return argv, journal

    evidence = {}

    def events(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    argv, journal = launch("native", [dev], native=True)
    production.main(argv)
    rows = events(journal)
    assert [row["method"] for row in rows if row["event"] == "task_completed"] == list(METHODS)
    assert {row["role"] for row in rows if row["event"] == "usage_observed"} == {
        "actor", "Judge", "Extractor"}
    assert opened == closed == [dev] * 4
    evidence["native"] = {"task_id": dev, "completed_methods": list(METHODS), "roles": calls.copy(),
                          "worlds_closed": len(closed)}
    with pytest.raises(FileExistsError, match="already started"):
        production.main(argv)
    output = tmp_path / "native"
    output.rename(tmp_path / "retained-native")
    with pytest.raises(FileExistsError, match="already started"):
        production.main(argv)

    class RecordedEmbedding(InjectedLocalBGEBackend):
        def close(self):
            self.calls.clear()

    monkeypatch.setattr(six_method_runtime, "TransformersBGEBackend", lambda *_: RecordedEmbedding())
    synthetic = [f"fixture-{i:02}" for i in range(50)]
    argv, journal = launch("synthetic", synthetic)
    production.main(argv)
    rows = events(journal)
    assert [(row["method"], row["task_id"]) for row in rows if row["event"] == "task_completed"] == [
        (method, task) for method in METHODS for task in synthetic]
    evidence["synthetic_executions"] = rows[-1]["executions"]
    evidence["unknown_fail_stop"] = {}
    for role in ("actor", "Judge", "Extractor"):
        argv, journal = launch("failure-" + role, [dev] if role == "actor" else synthetic,
                               native=role == "actor", failure_role=role)
        with pytest.raises(RuntimeError):
            production.main(argv)
        rows = events(journal)
        unknown = next(row for row in rows if row["event"] == "unknown_settlement")
        assert unknown["role"] == role and unknown["cost_usd"] is None
        assert rows[-1]["event"] == "failed_no_retry"
        assert not any(row["event"] == "request_started" for row in rows[rows.index(unknown)+1:])
        assert opened == closed
        evidence["unknown_fail_stop"][role] = True
    evidence.update(network_calls=0, paid_calls=0, heldout_executions=0,
                    repeat_start_rejected=True, environment_mismatch_rejected=True)
    if path := os.environ.get("FORMAL50_ACCEPTANCE_EVIDENCE"):
        Path(path).write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")

