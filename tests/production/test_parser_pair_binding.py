import copy
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from csem.parser_binding import bind_parser, ORIGINAL_ID, EXTENDED_ID, ALLOWED
from m6_memory_runner.parser_pair import (PAIR_METHODS,parser_pair_memory_preflight,
    validate_pair_manifest)
from m6_memory_runner.runtime_config import validate_parser_pair_runtime_configs


ROOT=Path(__file__).resolve().parents[2]
APPWORLD=Path("/home/angel/projects/ace-baseline/ace-appworld")
MANIFEST=ROOT/"configs/m6_csem_parser_pair_pre_authorization_v3.json"


def load(): return json.loads(MANIFEST.read_text())


def test_original_and_extended_bindings_are_content_addressed_and_independent():
    original=bind_parser(ROOT,ORIGINAL_ID,*ALLOWED[ORIGINAL_ID])
    extended=bind_parser(ROOT,EXTENDED_ID,*ALLOWED[EXTENDED_ID])
    text="Unfollow all the artists who have not sung even a single song I have liked on Spotify."
    assert original.parse_public(text).issues
    assert not extended.parse_public(text).issues
    assert original.parse_public is not extended.parse_public


def test_same_binding_drives_formation_and_adaptation_for_each_arm(tmp_path):
    data=load();data["result_directory"]=str(tmp_path/"isolated_results")
    for relative in tuple(data.get("source_hashes",{})):
        target=ROOT/relative
        if target.is_file():data["source_hashes"][relative]=hashlib.sha256(target.read_bytes()).hexdigest()
    path=tmp_path/"isolated_manifest.json";path.write_text(json.dumps(data),encoding="utf-8")
    manifest,bindings=validate_pair_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)
    result=parser_pair_memory_preflight(manifest,bindings,ROOT)
    assert result["status"]=="PARSER_PAIR_MEMORY_READY" and result["paid_calls"]==0
    assert all(row["same_parser_for_formation_and_adaptation"] for row in result["rows"])
    original,extended=result["rows"]
    assert original["injected_units"]==0 and not original["parse_accepted"]
    assert extended["injected_units"]==3 and extended["parse_accepted"]
    assert extended["compatible"]==3 and extended["unknown"]==1 and extended["conflict"]==0
    assert len(extended["injected_ids"])==3


def test_parser_id_path_and_hash_mismatch_fail_closed():
    with pytest.raises(Exception):bind_parser(ROOT,ORIGINAL_ID,*ALLOWED[EXTENDED_ID])
    path,sha=ALLOWED[ORIGINAL_ID]
    with pytest.raises(Exception):bind_parser(ROOT,ORIGINAL_ID,path,"0"*64)
    with pytest.raises(Exception):bind_parser(ROOT,"unknown-parser",path,sha)


def test_manifest_tamper_fails_before_runtime(tmp_path):
    data=load();data["experiment_actor_call_cap"]=49
    path=tmp_path/"tampered.json";path.write_text(json.dumps(data))
    with pytest.raises(Exception):validate_pair_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)


def test_output_conflict_fails_closed(tmp_path):
    data=load();existing=tmp_path/"already_exists";existing.mkdir()
    data["result_directory"]=str(existing);path=tmp_path/"output_conflict.json";path.write_text(json.dumps(data))
    with pytest.raises(Exception):validate_pair_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)


def test_runtime_configs_are_identical_and_valid():
    configs=validate_parser_pair_runtime_configs(load(),APPWORLD)
    assert tuple(configs)==PAIR_METHODS
    assert all(c.execution_calls==24 and c.task_model_calls==28 and c.max_model_calls==28 for c in configs.values())
    assert len({(c.execution_usd,c.memory_usd,c.per_task_usd,c.overall_usd) for c in configs.values()})==1


def test_result_writer_contains_required_parser_fields():
    import m6_memory_runner.parser_pair_runtime as runtime
    source=inspect.getsource(runtime.run_authorized_parser_pair)
    for field in ("parse_accepted","compatible","conflict","unknown","injected_units","injected_ids","injected_tokens"):
        assert repr(field) in source or ('"'+field+'"') in source


def test_cli_consumes_authorization_before_runtime_provider_factory():
    import m6_memory_runner.production_cli as cli
    source=inspect.getsource(cli.main)
    consume=source.index("consume_authorization(a.authorization_record")
    runtime=source.index("run_authorized_parser_pair(manifest")
    assert consume < runtime
