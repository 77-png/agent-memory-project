"""Actual candidate schema and source check, with only cache IO replaced."""
import hashlib
from pathlib import Path
import pytest
from m9_independent50 import contract
from m9_independent50.production import verify_runtime_sources
from m9_independent50 import cli as entry

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = ROOT/'artifacts/m9_independent_formal50_preparation/pre_authorization_phase6b.json'


def test_candidate_shared_preflight_without_native_or_provider(monkeypatch, tmp_path):
    calls = []
    class MetadataFactory:
        def __init__(self, root, steps, revision):
            assert steps == 64 and revision == '2.1.1'
        def resolve_task_files(self, task):
            calls.append(task.task_id)
    monkeypatch.setattr(contract, 'NativeALFWorldFactory', MetadataFactory)
    digest=hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()
    plan,tasks,policy,output,actual=contract.validate_deployment_plan(CANDIDATE,digest,ROOT,tmp_path)
    assert len(tasks)==50 and calls==plan['task_order'] and len(actual)==len(contract.SOURCE_SET)
    assert all(policy.validate(t)==t for t in tasks)
    assert not output.exists()


def test_invalid_manifest_digest_fails_before_cache(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('cache construction before manifest verification')
    monkeypatch.setattr(contract, 'NativeALFWorldFactory', forbidden)
    with pytest.raises(Exception,match='Manifest SHA256'):
        contract.validate_deployment_plan(CANDIDATE,'0'*64,ROOT,tmp_path)


def test_controller_recomputes_source_hash_and_rejects_drift(tmp_path):
    source=tmp_path/'source.py'
    source.write_text('before',encoding='utf8')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    assert verify_runtime_sources({'source_hashes':{'source.py':digest}},tmp_path)=={'source.py':digest}
    source.write_text('after',encoding='utf8')
    with pytest.raises(Exception,match='Source mismatch'):
        verify_runtime_sources({'source_hashes':{'source.py':digest}},tmp_path)


def test_cli_validate_only_never_confirms_or_constructs_provider(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(entry, 'validate_deployment_plan', lambda *args: ({},tuple(range(50)),None,tmp_path,{'a':'b'}))
    monkeypatch.setattr(entry.importlib.util, 'find_spec', lambda name: object())
    monkeypatch.setattr('builtins.input', lambda *args: pytest.fail('must not ask for approval'))
    monkeypatch.setattr(entry, 'run_paid_pilot', lambda *args, **kwargs: pytest.fail('must not run'))
    monkeypatch.setattr('sys.argv',['m9','--mode','validate-only','--manifest','test','--sha256','abc'])
    entry.main()
    assert 'PREFLIGHT_ONLY_NOT_EXECUTION_READY' in capsys.readouterr().out
