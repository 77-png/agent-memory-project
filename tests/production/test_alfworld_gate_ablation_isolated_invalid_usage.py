import hashlib
import json
from pathlib import Path

import pytest

from m6_memory_runner import alfworld_gate_ablation_execution_cli as cli
from m6_memory_runner.alfworld_gate_ablation_authorization import generate_authorization
from m6_memory_runner.alfworld_dry_run import RecordedWorldFactory, offline_count_tokens
from m6_memory_runner.alfworld_production_runner import TaskAccessPolicy


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "configs/alfworld_csem_gate_ablation_v2_pre_authorization.json"


class DevelopmentOnlyPolicy(TaskAccessPolicy):
    def __init__(self, source):
        self.ledger_sha256 = source["exposure_ledger_sha256"]
        self.allowed_ids = {row["task_id"] for row in source["tasks"]}

    def validate(self, task):
        assert task.task_id in self.allowed_ids
        assert task.split in {"train", "valid_train"}


class MalformedUsageTransport:
    def __init__(self):
        self.calls = 0

    def __call__(self, **_):
        self.calls += 1
        return {
            "choices": [{"finish_reason": "stop", "message": {
                "content": "Thought: test\nAction: test", "tool_calls": None,
                "reasoning_content": None}}],
            "usage": {"prompt_tokens": 10, "prompt_cache_hit_tokens": 0,
                      "completion_tokens": 1, "total_tokens": 11},
        }


class JournalWorldFactory(RecordedWorldFactory):
    @property
    def sessions(self):
        return [world for _, world in self.created]


@pytest.mark.parametrize("method", ("CSEM Full", "CSEM without Compatibility Gate"))
def test_invalid_usage_stops_authorized_test_attempt_without_retry(
        tmp_path, monkeypatch, method):
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    source["result_directory"] = str(tmp_path / "results")
    for relative in ("experiments/m6_memory_runner/alfworld_gate_ablation_execution_cli.py",
                     "experiments/m6_memory_runner/alfworld_production_runner.py"):
        source["source_hashes"][relative] = hashlib.sha256(
            (ROOT / relative).read_bytes()).hexdigest()
    source_path = tmp_path / "source.json"
    source_bytes = (json.dumps(source, sort_keys=True, indent=2) + "\n").encode()
    source_path.write_bytes(source_bytes)
    policy = DevelopmentOnlyPolicy(source)
    grant = generate_authorization(
        source_path=source_path,
        expected_source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        policy=policy,
        manifest_path=tmp_path / "test-authorized.json",
        record_path=tmp_path / "test-authorization-record.json",
        diff_path=tmp_path / "test-field-diff.json",
        authorized_at="TEST ONLY",
        authorization_source="TEST ONLY; isolated temporary grant; zero-network transport",
    )
    worlds = JournalWorldFactory()
    transport = MalformedUsageTransport()
    monkeypatch.setattr(cli, "TaskAccessPolicy", lambda *_: policy)
    monkeypatch.setattr(cli, "NativeALFWorldFactory", lambda *args, **kwargs: worlds)
    monkeypatch.setattr(cli, "GATE_ABLATION_METHODS", (method,))

    class Args:
        manifest = Path(grant["manifest"])
        authorization_record = Path(grant["record"])
        manifest_sha256 = grant["manifest_sha256"]
        authorization_id = grant["authorization_id"]
        held_out_manifest = tmp_path / "not-loaded-held-out-identities.json"
        exposure_ledger = tmp_path / "not-loaded-exposure-ledger.json"
        cache_root = tmp_path
        count_tokens = staticmethod(offline_count_tokens)

    with pytest.raises(RuntimeError, match="Provider cost could not be settled"):
        cli.execute_authorized(Args, provider_factory=lambda _: transport)

    output = Path(source["result_directory"])
    results = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    lifecycles = [json.loads(line) for line in
                  (output / "world_lifecycle.jsonl").read_text().splitlines()]
    audit = [json.loads(line) for line in
             (output / "execution_audit.jsonl").read_text().splitlines()]
    assert transport.calls == 1
    assert len(results) == len(lifecycles) == len(worlds.sessions) == 1
    assert results[0]["method"] == method
    assert results[0]["failure_reason"] == "provider_usage_invalid"
    assert results[0]["provenance"]["failure_class"] == "system_integrity_failure"
    assert results[0]["provenance"]["cost_state_may_be_incomplete"] is True
    assert results[0]["provenance"]["world_close_succeeded"] is True
    assert results[0]["memory_operations"]["memory_rollback_verified"] is True
    assert worlds.sessions[0].closed
    assert audit[-1]["event"] == "failed_no_retry"
    assert audit[-1]["cost_state_may_be_incomplete"] is True
