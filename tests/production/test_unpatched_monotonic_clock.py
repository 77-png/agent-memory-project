import json
from pathlib import Path
from threading import Event
import time

from freezegun import freeze_time

from m6_memory_runner.clocking import call_with_monotonic_latency, monotonic_seconds
from m6_memory_runner.factories import bind_production_factories


def test_clock_advances_when_freezegun_freezes_standard_perf_counter():
    with freeze_time("2026-11-09 13:00:00", tick=False):
        patched_start = time.perf_counter()
        real_start = monotonic_seconds()
        Event().wait(0.01)
        assert time.perf_counter() - patched_start == 0
        assert monotonic_seconds() - real_start > 0


def test_clock_advances_inside_real_appworld_context_without_provider():
    root = Path("/home/angel/projects/ace-baseline/ace-appworld")
    manifest = json.loads(Path("configs/m6_experiment_manifest_v12_pre_authorization.json").read_text())
    bundle = bind_production_factories(root, manifest)
    with bundle.world_factory("b7a9ee9_2", "m6_latency_clock_preflight"):
        start = monotonic_seconds()
        Event().wait(0.01)
        elapsed = monotonic_seconds() - start
    assert elapsed > 0


def test_injected_transport_latency_is_positive_inside_appworld_without_network():
    root = Path("/home/angel/projects/ace-baseline/ace-appworld")
    manifest = json.loads(Path("configs/m6_experiment_manifest_v12_pre_authorization.json").read_text())
    bundle = bind_production_factories(root, manifest)
    calls = []
    def stub_transport(**kwargs):
        calls.append(kwargs)
        Event().wait(0.01)
        return {"offline": True}
    with bundle.world_factory("b7a9ee9_2", "m6_latency_transport_preflight"):
        response, elapsed = call_with_monotonic_latency(stub_transport, messages=[])
    assert response == {"offline": True} and len(calls) == 1 and elapsed > 0
