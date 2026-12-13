import json
from pathlib import Path
import pytest
from m9_independent50.contract import read_plan, sha
from experiments.m6_memory_runner.alfworld_production_runner import prompt_sha256


def plan(tmp_path):
    m = json.loads(Path('artifacts/m9_selective_u_csem/pre_authorization_v3.json').read_text(encoding='utf8'))
    m.update(methods=['No Memory','Basic Strategy Memory','CSEM Full','U-CSEM','Selective U-CSEM'],
             task_count=50, planned_executions=250, seed=0, automatic_retries=False,
             execution_order='method_major', memory_initialization='independent_empty_store_per_method',
             status='DESIGN_ONLY_NOT_AUTHORIZED', authorization=None, real_execution_authorized=False,
             prompt_sha256=prompt_sha256())
    m['limits'].update(usd_per_method=5., usd_experiment=25., calls_per_method=3200, calls_experiment=16000)
    m['tasks']=[{'canonical_id':f'test/{i}', 'seed':0, 'gamefile_sha256':'a'*64} for i in range(50)]
    m['task_order']=[t['canonical_id'] for t in m['tasks']]
    (tmp_path/'source.py').write_text('example',encoding='utf8')
    m['source_hashes']={'source.py':sha(tmp_path/'source.py')}
    return m


def check(tmp_path, m):
    path=tmp_path/'plan.json'
    path.write_text(json.dumps(m),encoding='utf8')
    return read_plan(path,sha(path),tmp_path)


def test_metadata_contract_and_order(tmp_path):
    m=plan(tmp_path)
    assert len(check(tmp_path,m)['tasks'])==50
    m['task_order'].reverse()
    with pytest.raises(Exception,match='order'): check(tmp_path,m)


def test_metadata_contract_rejects_source_and_config_drift(tmp_path):
    m=plan(tmp_path)
    (tmp_path/'source.py').write_text('changed',encoding='utf8')
    with pytest.raises(Exception,match='Source mismatch'): check(tmp_path,m)
    m=plan(tmp_path)
    del m['cache_revision']
    with pytest.raises(Exception,match='Missing required'): check(tmp_path,m)
