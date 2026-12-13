import inspect
import json
from pathlib import Path

import pytest

from m6_memory_runner.factories import bind_production_factories
from m6_memory_runner.production_glue import ProductionMemoryHook
from m6_memory_runner.token_counting import bind_token_counters
from m6_memory_runner.token_preflight import run_token_contract_preflight


def test_strict_text_and_message_counter_types_with_real_litellm_binding():
    root=Path('/home/angel/projects/ace-baseline/ace-appworld')
    manifest=json.loads(Path('configs/m6_experiment_manifest_v12_pre_authorization.json').read_text())
    bundle=bind_production_factories(root,manifest)
    counters=bind_token_counters(bundle.tokenizer_factory(manifest['model_id']))
    assert counters.count_text('memory text')>0
    assert counters.count_messages([{'role':'user','content':'prompt text'}])>0
    with pytest.raises(TypeError):counters.count_text([{'role':'user','content':'wrong'}])
    with pytest.raises(TypeError):counters.count_messages('wrong')


def test_all_methods_cross_real_retrieve_formation_and_prompt_paths():
    root=Path('/home/angel/projects/ace-baseline/ace-appworld')
    manifest=json.loads(Path('configs/m6_experiment_manifest_v12_pre_authorization.json').read_text())
    result=run_token_contract_preflight(manifest,bind_production_factories(root,manifest))
    assert result['status']=='TOKEN_CONTRACT_READY' and result['paid_calls']==0
    assert all(result['invalid_type_checks'].values())
    assert len(result['methods'])==5
    for row in result['methods']:
        assert row['empty_memory_context'] and row['memory_under_4000'] and row['prompt_under_24000']
        assert row['over_budget_context_rejected_as_unit']
        if row['nonempty_memory_expected']:
            assert row['formation_added']>0 and row['nonempty_memory_observed']
            assert row['retrieval_accepted']>0 and row['formation_update_metered']
            if row['method']!='Basic Strategy Memory':
                assert 'complete_unit_over_token_budget' in row['over_budget_reasons']
        else:
            assert row['formation_added']==0 and not row['nonempty_memory_observed']


def test_production_memory_hook_signature_remains_v11_compatible():
    signature=inspect.signature(ProductionMemoryHook.retrieve_audited)
    assert list(signature.parameters)==['self','instruction','clip']
