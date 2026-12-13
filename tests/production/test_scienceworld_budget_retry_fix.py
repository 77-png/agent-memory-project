import httpx
import pytest

from csem.schema import SchemaError
from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
from csem.scienceworld_memory import (
    ScienceWorldBasicStrategyMemory, ScienceWorldCSEMMemory, ScienceWorldNoMemory,
)
from experiments.m6_memory_runner.alfworld_production_runner import (
    HardBudget, ProviderUsage, RunnerLimits,
)
from experiments.m6_memory_runner.scienceworld_deepseek import (
    ScienceWorldDeepSeekProvider, conservative_input_token_bound,
)
from experiments.m6_memory_runner.scienceworld_execution_cli import _transport
from experiments.m6_memory_runner.scienceworld_production_runner import (
    METHODS, ScienceWorldProductionRunner, sanitized_exception_message,
)


TASK = {"task_id": "find-plant:151", "task_name": "find-plant", "variation_id": 151}


class World:
    def __init__(self):
        self.closed = False
        self.moves = 0

    def reset(self):
        return "A fern is in the lab.", {"taskDesc": "Find a plant.", "score": 0, "moves": 0}

    def taskdescription(self):
        return "Find a plant."

    def get_valid_action_object_combinations(self):
        return ["focus on fern", "look around"]

    def step(self, action):
        self.moves += 1
        return "Focused fern.", 100, True, {"score": 100, "moves": self.moves, "valid": True}

    def close(self):
        self.closed = True


def _limits():
    return RunnerLimits(16, 512, 16, 16, 16, .10, .10, .10, .3, .006, 1.2)


def _memory(method):
    return {
        "No Memory": ScienceWorldNoMemory,
        "Basic Strategy Memory": ScienceWorldBasicStrategyMemory,
        "CSEM Full": ScienceWorldCSEMMemory,
    }[method]()


def _provider_response(prompt, *, input_tokens=None, output_tokens=4, content=None):
    bound = conservative_input_token_bound(prompt)
    prompt_tokens = bound if input_tokens is None else input_tokens
    return {
        "id": "resp-test",
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": content or "Thought: select the plant\nAction-ID: A0001"},
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": prompt_tokens,
            "total_tokens": prompt_tokens + output_tokens,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _run(method, transport, *, memory=None, max_steps=16):
    world = World()
    adapter = lambda: ScienceWorldBenchmarkAdapter(lambda *_: world, seed=0)
    budget = HardBudget(_limits())
    usage_records = []
    settlement_records = []
    budget.usage_observation_sink = usage_records.append
    budget.settlement_sink = settlement_records.append
    journal = []
    provider = ScienceWorldDeepSeekProvider(transport)
    runner = ScienceWorldProductionRunner(
        method=method, adapter_factory=adapter, provider=provider,
        memory=memory or _memory(method), budget=budget, max_steps=max_steps,
        count_tokens=lambda _: 1, journal=journal.append,
    )
    row = runner.run_task(TASK)
    return row, world, provider, budget, usage_records, settlement_records, journal


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("delta", [-1, 0, 1], ids=["under", "equal", "over"])
def test_usage_is_persisted_before_settlement_and_overrun_halts(method, delta):
    transport_calls = []

    def transport(**request):
        transport_calls.append(request)
        prompt = request["messages"][0]["content"]
        bound = conservative_input_token_bound(prompt)
        return _provider_response(prompt, input_tokens=bound + delta, output_tokens=512)

    memory = _memory(method)
    memory_before = memory.snapshot()
    row, world, provider, budget, usage_records, settlements, journal = _run(
        method, transport, memory=memory,
    )

    assert len(transport_calls) == provider.calls == 1
    assert usage_records[0]["event"] == "provider_usage_reported"
    assert usage_records[0]["settlement_status"] == "reported_pending_settlement"
    assert usage_records[0]["provider_response_id"] == "resp-test"
    assert usage_records[0]["reserved_input_tokens"] == usage_records[0]["actual_input_tokens"] - delta
    assert usage_records[0]["reserved_output_tokens"] == 512
    assert usage_records[0]["actual_reasoning_tokens"] == 0
    assert usage_records[0]["actual_modeled_cost_usd"] > 0
    assert world.closed is True and journal[-1]["event"] == "world_close"

    if delta > 0:
        assert row["status"] == "failed"
        assert row["failure_reason"] == "provider_usage_exceeded_reservation"
        assert row["failure_class"] == "system_integrity_failure"
        assert row["halt_experiment"] is True
        assert row["usage_uncertain"] is False
        assert row["api_cost_usd"] == usage_records[0]["actual_modeled_cost_usd"]
        assert row["api_cost_usd"] > usage_records[0]["reserved_usd"]
        assert settlements == []
        assert usage_records[-1]["event"] == "usage_settlement_failed"
        assert usage_records[-1]["settlement_status"] == "rejected"
        assert any(event["event"] == "task_failed" for event in journal)
        assert not any(event["event"] == "step_executed" for event in journal)
        assert memory.snapshot() == memory_before
        assert world.moves == 0
    else:
        assert row["status"] == "completed"
        assert row["halt_experiment"] is False
        assert row["api_cost_usd"] == pytest.approx(
            usage_records[0]["actual_modeled_cost_usd"], abs=1e-12,
        )
        assert row["api_cost_usd"] == pytest.approx(
            usage_records[0]["reserved_usd"] + delta * .3 / 1_000_000, abs=1e-12,
        )
        assert len(settlements) == 1
        assert usage_records[-1]["event"] == "usage_settlement_succeeded"
        assert usage_records[-1]["settlement_status"] == "settled"
        assert world.moves == 1


@pytest.mark.parametrize("method", METHODS)
def test_malformed_content_with_usage_is_accounted_and_world_is_closed(method):
    def transport(**request):
        return _provider_response(
            request["messages"][0]["content"],
            input_tokens=2,
            output_tokens=3,
            content="This is not an Action-ID response.",
        )

    memory = _memory(method)
    memory_before = memory.snapshot()
    row, world, provider, budget, usage_records, settlements, journal = _run(
        method, transport, memory=memory,
    )

    assert provider.calls == 1
    assert row["failure_reason"] == "provider_action_id_not_admissible"
    assert row["failure_class"] == "model_output_failure"
    assert row["actor_calls"] == 1 and row["submitted_actions"] == 0
    assert row["api_cost_usd"] > 0 and row["usage_uncertain"] is False
    assert usage_records[0]["event"] == "provider_usage_reported"
    assert usage_records[-1]["settlement_status"] == "settled"
    assert len(settlements) == 1
    assert memory.snapshot() == memory_before
    assert world.closed is True and world.moves == 0
    assert journal[-1]["event"] == "world_close"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("mode", ["missing_usage", "transport_timeout"])
def test_unknown_usage_halts_without_zero_cost_claim(method, mode):
    calls = []

    def transport(**request):
        calls.append(request)
        if mode == "transport_timeout":
            raise TimeoutError("request timed out")
        return {
            "id": "resp-without-usage",
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "Thought: select\nAction-ID: A0001"},
            }],
        }

    memory = _memory(method)
    memory_before = memory.snapshot()
    row, world, provider, budget, usage_records, settlements, journal = _run(
        method, transport, memory=memory,
    )

    assert len(calls) == 1
    assert row["status"] == "failed" and row["halt_experiment"] is True
    assert row["failure_class"] == "system_integrity_failure"
    assert row["usage_uncertain"] is True
    assert row["api_cost_usd"] is None
    assert row["known_api_cost_usd"] == 0
    assert usage_records == [] and settlements == []
    assert memory.snapshot() == memory_before
    assert world.closed is True and world.moves == 0
    assert any(event["event"] == "task_failed" for event in journal)
    assert journal[-1]["event"] == "world_close"


@pytest.mark.parametrize("failure", ["http_429", "http_500", "timeout"])
def test_production_sdk_transport_makes_one_http_attempt(failure):
    attempts = []

    def handle(request):
        attempts.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("mock timeout", request=request)
        status = 429 if failure == "http_429" else 500
        return httpx.Response(status, json={"error": {"message": "mock failure"}},
                              request=request)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    try:
        transport = _transport(
            {"api_base_url": "https://api.deepseek.com"},
            api_key="unit-test-key",
            http_client=client,
        )
        row, world, provider, budget, usage_records, settlements, journal = _run(
            "No Memory", transport,
        )
    finally:
        client.close()

    assert len(attempts) == 1
    assert row["status"] == "failed"
    assert row["usage_uncertain"] is True and row["api_cost_usd"] is None
    assert row["halt_experiment"] is True and row["world_close"] is True
    assert provider.calls == 0
    assert settlements == [] and usage_records == []
    assert journal[-1]["event"] == "world_close"


def test_exception_message_sanitizer_removes_provider_credentials(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret")
    message = sanitized_exception_message(RuntimeError(
        "authorization=Bearer unit-test-secret api_key=unit-test-secret"
    ))
    assert "unit-test-secret" not in message
    assert "[REDACTED]" in message


def test_missing_usage_parser_does_not_leak_raw_response():
    provider = ScienceWorldDeepSeekProvider(lambda **_: {
        "choices": [{"finish_reason": "stop", "message": {"content": "hidden"}}],
        "secret_field": "must not be journaled",
    })
    with pytest.raises(SchemaError, match="Provider usage missing"):
        provider.complete(prompt="x", action_map={"A0001": "look"}, model="deepseek-flash",
                          max_output_tokens=512)


def test_output_limit_must_match_reserved_budget():
    with pytest.raises(SchemaError, match="output limit and budget reservation mismatch"):
        ScienceWorldProductionRunner(
            method="No Memory", adapter_factory=lambda: None,
            provider=ScienceWorldDeepSeekProvider(lambda **_: None),
            memory=ScienceWorldNoMemory(), budget=HardBudget(_limits()),
            max_output_tokens=513,
        )
