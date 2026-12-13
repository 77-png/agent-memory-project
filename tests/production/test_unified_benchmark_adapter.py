from csem.appworld_adapter import CSEMAppWorldAdapter, RuntimeConfig
from csem.trajectory import bridge_learning_view
from m6_memory_runner.factories import assert_bundle, bind_mock_factories
from m6_memory_runner.metering import BudgetLedger
from m6_memory_runner.production_glue import ProductionMemoryHook
from tests.csem.test_trajectory import envelope


def test_production_memory_hook_normalization_preserves_formation_and_snapshot():
    owner = "unified-parity"
    legacy = envelope()
    direct = CSEMAppWorldAdapter(owner, RuntimeConfig("CSEM Full"), len)
    expected_formation = direct.update(bridge_learning_view(legacy, "same-namespace"))

    hook = ProductionMemoryHook(owner, "CSEM Full", len, BudgetLedger(.03, .10, .42))
    actual_formation, actual_trajectory = hook.update_actor_view(
        legacy, "same-namespace", "historical")

    assert actual_formation == expected_formation
    assert hook.adapter.snapshot() == direct.snapshot()
    assert actual_trajectory == bridge_learning_view(legacy, "same-namespace")


def test_existing_mock_factory_bundle_remains_compatible():
    f = lambda *args, **kwargs: object()
    bundle = bind_mock_factories(f, f, f, f, f, f)
    assert bundle.mode == "mock"
    assert bundle.benchmark_adapter is None
    assert assert_bundle(bundle) is True

