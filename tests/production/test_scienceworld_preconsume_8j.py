import hashlib
import json
from types import SimpleNamespace
import pytest
from csem.schema import SchemaError
from experiments.m6_memory_runner import scienceworld_execution_cli as cli


def test_missing_key_rejected_before_consumption(tmp_path,monkeypatch):
    manifest=tmp_path/'synthetic_manifest.json'
    manifest.write_text(json.dumps({'authorization':{'authorization_id':'synthetic',
        'source_manifest_path':'synthetic','source_manifest_sha256':'a'*64}}))
    args=SimpleNamespace(manifest=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                         authorization_id='synthetic',authorization_record='synthetic')
    monkeypatch.setattr(cli,'validate_pre_authorization',lambda *_:{'result_directory':str(tmp_path/'unused')})
    called=[];monkeypatch.setattr(cli,'validate_and_consume',lambda *a:called.append(a))
    monkeypatch.delenv('DEEPSEEK_API_KEY',raising=False)
    with pytest.raises(SchemaError,match='DEEPSEEK_API_KEY missing'):cli.execute_authorized(args)
    assert not called and not (tmp_path/'unused').exists()


def test_occupied_output_rejected_before_consumption(tmp_path,monkeypatch):
    manifest=tmp_path/'synthetic_manifest.json'
    manifest.write_text(json.dumps({'authorization':{'authorization_id':'synthetic',
        'source_manifest_path':'synthetic','source_manifest_sha256':'a'*64}}))
    args=SimpleNamespace(manifest=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                         authorization_id='synthetic',authorization_record='synthetic')
    monkeypatch.setattr(cli,'validate_pre_authorization',lambda *_:{'result_directory':str(tmp_path)})
    called=[];monkeypatch.setattr(cli,'validate_and_consume',lambda *a:called.append(a))
    with pytest.raises(SchemaError,match='Output directory occupied'):cli.execute_authorized(args)
    assert not called

def test_public_goal_mismatch_halts_before_provider():
    import runpy
    from pathlib import Path
    fixture=runpy.run_path(str(Path(__file__).with_name('test_scienceworld_production_chain.py')))
    provider=fixture['Provider']()
    runner=fixture['ScienceWorldProductionRunner'](method='CSEM Full',adapter_factory=fixture['adapter'],
        provider=provider,memory=fixture['ScienceWorldCSEMMemory'](),budget=fixture['HardBudget'](fixture['limits']()))
    row=runner.run_task({**fixture['TASKS'][0],'public_goal_sha256':'0'*64})
    assert provider.calls==0 and row['halt_experiment'] is True and row['world_close'] is True
