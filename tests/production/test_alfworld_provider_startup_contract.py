"""Zero-network coverage of the exact ALFWorld production Provider imports."""

from m6_memory_runner.alfworld_deepseek import DeepSeekActorProvider
from m6_memory_runner.clocking import monotonic_seconds


def _response():
    return {
        "choices": [{"finish_reason": "stop", "message": {
            "content": "Thought: inspect\nAction: look", "tool_calls": None,
            "reasoning_content": None}}],
        "usage": {"prompt_tokens": 4, "prompt_cache_hit_tokens": 0,
                  "prompt_cache_miss_tokens": 4, "completion_tokens": 3,
                  "completion_tokens_details": {"reasoning_tokens": 0},
                  "total_tokens": 7},
    }


def test_clock_is_real_numeric_and_advances_without_ace_import():
    first = monotonic_seconds()
    second = monotonic_seconds()
    assert isinstance(first, float) and second >= first


def test_production_provider_reaches_injected_transport_without_network():
    calls = []
    def transport(**kwargs):
        calls.append(kwargs)
        return _response()
    result = DeepSeekActorProvider(transport).complete(
        prompt="x", model="deepseek-flash", temperature=0,
        max_output_tokens=512, task_id="development-task", method="No Memory",
        available_actions=("look",))
    assert len(calls) == 1
    assert result.action == "look"
    assert result.usage.latency_seconds >= 0
    assert "tools" not in calls[0]
