"""Real 262144-byte bounded adapter pressure using only synthetic trajectories."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('uc_fixture', Path('tests/csem/test_u_csem_bounded_store.py'))
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


@pytest.mark.parametrize('method', ['U-CSEM', 'Selective U-CSEM'])
def test_fifty_then_saturate_real_cap(method):
    # Both runners use the same frozen BoundedEvidenceCSEMAdapter.
    bank = fixture.make_memory(owner='pressure:' + method, cap=262144)
    rejected = []
    sizes = []
    for index in range(120):
        before = bank.snapshot()
        result = bank.update(fixture.trajectory(
            f'train/synthetic-pressure-{index:03}', f'object-{index:03}', f'cabinet-{index:03}'))
        after = bank.snapshot()
        size = len(after.encode('utf8'))
        assert size <= 262144
        sizes.append(size)
        if result['memory_admission']['status'] == 'Rejected':
            assert result['memory_admission']['reason'] == 'storage_capacity'
            assert result['memory_admission']['state_unchanged']
            assert after == before
            rejected.append(index)
            if len(rejected) >= 2 and index >= 50:
                break
    assert len(sizes) >= 50 and len(rejected) >= 2
    assert sizes == sorted(sizes)
    wire = bank.snapshot()
    restored = type(bank).restore(wire, bank.owner, bank.config, bank.count_tokens,
                                  (), bank.parser_binding, bank.form_strategies, bank.adapt_strategy)
    assert restored.snapshot() == wire
