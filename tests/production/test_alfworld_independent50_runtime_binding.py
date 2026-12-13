import hashlib,json,runpy
from pathlib import Path
import pytest
from csem.schema import SchemaError
from experiments.m6_memory_runner.alfworld_independent50_execution import _verify_runtime_evidence,run_formal

ROOT=Path(__file__).resolve().parents[2]
EVIDENCE=ROOT/'artifacts/m8_independent50_production_integration/native_formal_runtime_evidence_v2.json'
fixture=runpy.run_path(str(Path(__file__).with_name('test_alfworld_independent50_formal_guard.py')))['args_for']

def test_target_wsl_evidence_matches_and_drift_rejected(tmp_path):
    expected=json.loads(EVIDENCE.read_text(encoding='utf8'))
    copy=tmp_path/'environment.json';copy.write_text(json.dumps(expected),encoding='utf8')
    sha=lambda:hashlib.sha256(copy.read_bytes()).hexdigest()
    plan={'runtime_evidence':{'path':str(copy),'sha256':sha()},'cache_revision':'2.1.1'}
    assert _verify_runtime_evidence(plan,ROOT)['python_sha256']==expected['python_sha256']
    expected['python_sha256']='0'*64;copy.write_text(json.dumps(expected),encoding='utf8')
    plan['runtime_evidence']['sha256']=sha()
    with pytest.raises(SchemaError,match='Python runtime mismatch'):_verify_runtime_evidence(plan,ROOT)

def test_invalid_environment_rejected_before_consumption(tmp_path):
    args=fixture(tmp_path)
    plan=json.loads(args['plan_path'].read_text());plan['runtime_evidence']['sha256']='0'*64
    args['plan_path'].write_text(json.dumps(plan));args['expected_sha256']=hashlib.sha256(args['plan_path'].read_bytes()).hexdigest()
    with pytest.raises(SchemaError,match='Runtime evidence hash mismatch'):run_formal(**args)
    assert not Path(str(args['plan_path'])+'.single_attempt').exists()
