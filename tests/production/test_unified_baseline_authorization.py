import concurrent.futures
import copy
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from m6_memory_runner.authorization import consume_authorization
from m6_memory_runner.unified_baseline_authorization import (
    generate_unified_baseline_authorization,validate_unified_authorization)


ROOT=Path(__file__).resolve().parents[2]
APPWORLD=Path("/home/angel/projects/ace-baseline/ace-appworld")
SOURCE=ROOT/"configs/m6_unified_baseline_pre_authorization_v3.json"


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def isolated_source(tmp_path,stem="source",mutate=None):
    data=json.loads(SOURCE.read_text())
    result=tmp_path/(stem+"_results");data["result_directory"]=str(result)
    frozen=json.loads((ROOT/"configs/m6_unified_baseline_frozen_v1.json").read_text())
    frozen["result_directory"]=str(result)
    frozen_path=tmp_path/(stem+"_frozen.json")
    frozen_path.write_text(json.dumps(frozen),encoding="utf-8")
    data["pilot_config"]={"path":str(frozen_path),"sha256":digest(frozen_path)}
    if mutate:mutate(data,frozen,frozen_path)
    path=tmp_path/(stem+"_pre.json");path.write_text(json.dumps(data),encoding="utf-8")
    return path,result,frozen_path


def outputs(tmp_path,stem="grant"):
    return (tmp_path/(stem+"_authorized.json"),tmp_path/(stem+"_record.json"),
            tmp_path/(stem+"_diff.json"))


def generate(tmp_path,source=None,stem="grant"):
    if source is None:source,_,_=isolated_source(tmp_path,stem)
    manifest,record,diff=outputs(tmp_path,stem)
    result=generate_unified_baseline_authorization(source_path=source,
      expected_source_sha256=digest(source),manifest_path=manifest,record_path=record,
      diff_path=diff,authorized_at="2026-11-13T00:00:00+08:00",
      authorization_source="TEST ONLY; no paid execution",repo_root=ROOT,appworld_root=APPWORLD)
    return result,manifest,record,diff


def test_normal_generation_diff_scope_and_production_validation(tmp_path):
    source,result_dir,_=isolated_source(tmp_path,"normal")
    result,manifest,record,diff=generate(tmp_path,source,"normal")
    assert result["authorization_id"].startswith("m6-unified-baseline-")
    assert len(result["authorization_id"].split("-")[-1])==32
    authorized=json.loads(manifest.read_text());provenance=json.loads(record.read_text())
    changed=json.loads(diff.read_text())["changed_top_level_fields"]
    assert set(changed)=={"manifest_version","status","real_execution_authorized","authorization"}
    assert provenance["state"]=="AUTHORIZATION_GENERATED"
    validate_unified_authorization(manifest,authorized,record,result["authorization_id"],
                                   result["sha256"],APPWORLD,result_dir)


def test_same_contract_duplicate_generation_rejected_even_with_other_outputs(tmp_path):
    source,_,_=isolated_source(tmp_path,"duplicate")
    generate(tmp_path,source,"first")
    with pytest.raises(Exception):generate(tmp_path,source,"second")


def test_random_ids_are_unique_for_distinct_contract_files(tmp_path):
    one,_,_=isolated_source(tmp_path,"one");two,_,_=isolated_source(tmp_path,"two")
    a=generate(tmp_path,one,"one_grant")[0]["authorization_id"]
    b=generate(tmp_path,two,"two_grant")[0]["authorization_id"]
    assert a!=b


def test_atomic_concurrent_generation_has_exactly_one_winner(tmp_path):
    source,_,_=isolated_source(tmp_path,"race")
    def attempt(index):
        try:return generate(tmp_path,source,"race_"+str(index))[0]["authorization_id"]
        except Exception:return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(attempt,range(2)))
    assert sum(x is not None for x in results)==1


def test_duplicate_consumption_is_rejected(tmp_path):
    result,manifest,record,_=generate(tmp_path)
    marker=consume_authorization(record,result["authorization_id"],result["sha256"])
    assert marker.exists()
    with pytest.raises(FileExistsError):consume_authorization(record,result["authorization_id"],result["sha256"])


@pytest.mark.parametrize("field,value",[
  ("methods",["No Memory","CSEM Full"]),("task_ids",["024c982_2","024c982_1"]),
  ("seeds",[1]),("provider","Other"),("model_id","other"),
  ("python_executable","/tmp/python"),("per_task_usd",.04),("per_method_usd",.07),
  ("experiment_total_usd",.19),("generator_max_calls",25),
  ("experiment_actor_call_cap",145),("experiment_aggregate_call_cap",169),
  ("memory_injection_tokens",4001),("automatic_retry",True)])
def test_contract_tamper_is_rejected(tmp_path,field,value):
    def mutate(data,frozen,path):data[field]=value
    source,_,_=isolated_source(tmp_path,field,mutate)
    with pytest.raises(Exception):generate(tmp_path,source,field)


def test_frozen_config_tamper_source_hash_and_output_conflict_rejected(tmp_path):
    source,_,frozen=isolated_source(tmp_path,"frozen")
    frozen.write_text(frozen.read_text()+" ")
    with pytest.raises(Exception):generate(tmp_path,source,"bad_frozen")
    def bad_hash(data,frozen_data,path):data["source_hashes"]["csem/schema.py"]="0"*64
    source,_,_=isolated_source(tmp_path,"hash",bad_hash)
    with pytest.raises(Exception):generate(tmp_path,source,"bad_hash")
    source,result_dir,_=isolated_source(tmp_path,"occupied");result_dir.mkdir()
    with pytest.raises(Exception):generate(tmp_path,source,"occupied")


def test_manifest_tamper_and_cross_manifest_record_reuse_rejected(tmp_path):
    s1,r1,_=isolated_source(tmp_path,"a");s2,r2,_=isolated_source(tmp_path,"b")
    a,ma,ra,_=generate(tmp_path,s1,"a_grant");b,mb,rb,_=generate(tmp_path,s2,"b_grant")
    ad=json.loads(ma.read_text());ad["experiment_total_usd"]=.19
    tampered=tmp_path/"tampered.json";tampered.write_text(json.dumps(ad))
    with pytest.raises(Exception):validate_unified_authorization(
        tampered,ad,ra,a["authorization_id"],digest(tampered),APPWORLD,r1)
    bd=json.loads(mb.read_text())
    with pytest.raises(Exception):validate_unified_authorization(
        mb,bd,ra,a["authorization_id"],b["sha256"],APPWORLD,r2)


def test_cli_is_fail_closed_before_provider_credentials_and_consumption():
    import m6_memory_runner.production_cli as cli
    source=inspect.getsource(cli.main)
    branch=source[source.index("if a.mode.startswith('baseline-')"):source.index("if a.mode.startswith('pair-')")]
    real=branch[branch.index("if not a.authorization_id"):]
    validation=real.index("validate_unified_authorization(")
    world=real.index("preflight_world_initialization(manifest,bundle")
    credential=real.index("validate_credential_environment(manifest)")
    consume=real.index("consume_authorization(a.authorization_record")
    runtime=real.rindex("run_authorized_unified_baseline(")
    assert validation < world < credential < consume < runtime
    controller=inspect.getsource(__import__('m6_memory_runner.production_runtime',fromlist=['run_authorized_methods']).run_authorized_methods)
    assert controller.index("claim_output_directory") < controller.index("bundle.provider_factory")
