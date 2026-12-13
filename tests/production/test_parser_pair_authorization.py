import concurrent.futures
import copy
import hashlib
import json
from pathlib import Path

import pytest

from m6_memory_runner.authorization import consume_authorization
from m6_memory_runner.parser_pair import validate_pair_authorization
from m6_memory_runner.parser_pair_authorization import generate_parser_pair_authorization


ROOT = Path(__file__).resolve().parents[2]
APPWORLD = Path("/home/angel/projects/ace-baseline/ace-appworld")
SOURCE = ROOT / "configs/m6_csem_parser_pair_pre_authorization_v3.json"


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paths(tmp_path, stem="grant"):
    return tmp_path/(stem+".json"), tmp_path/(stem+"_record.json"), tmp_path/(stem+"_diff.json")


def isolated_source(tmp_path, source=SOURCE, stem="source"):
    """Keep authorization tests hermetic after the real frozen output exists."""
    data=json.loads(Path(source).read_text())
    data["result_directory"]=str(tmp_path/(stem+"_results"))
    for relative in tuple(data.get("source_hashes",{})):
        target=ROOT/relative
        if target.is_file():data["source_hashes"][relative]=digest(target)
    path=tmp_path/(stem+"_pre_authorization.json")
    path.write_text(json.dumps(data),encoding="utf-8")
    return path


def generate(tmp_path, source=SOURCE, stem="grant"):
    if Path(source)==SOURCE:
        source=isolated_source(tmp_path,stem=stem)
    manifest,record,diff=paths(tmp_path,stem)
    result=generate_parser_pair_authorization(source_path=source,
      expected_source_sha256=digest(source),manifest_path=manifest,record_path=record,diff_path=diff,
      authorized_at="2026-11-12T00:00:00+08:00",authorization_source="TEST ONLY explicit approval",
      repo_root=ROOT,appworld_root=APPWORLD)
    return result,manifest,record,diff


def altered(tmp_path, key, value):
    data=json.loads(SOURCE.read_text());data[key]=value
    path=tmp_path/(key+".json");path.write_text(json.dumps(data),encoding="utf-8");return path


def test_normal_generation_validation_and_internal_random_id(tmp_path):
    result,manifest,record,diff=generate(tmp_path)
    assert result["authorization_id"].startswith("m6-parser-pair-")
    assert len(result["authorization_id"].split("-")[-1])==32
    data=json.loads(manifest.read_text());provenance=json.loads(record.read_text())
    validate_pair_authorization(manifest,data,record,result["authorization_id"],result["sha256"],
                                Path(data["result_directory"]))
    assert provenance["state"]=="AUTHORIZATION_GENERATED" and diff.exists()


def test_duplicate_generation_and_existing_output_are_rejected(tmp_path):
    generate(tmp_path)
    with pytest.raises(Exception): generate(tmp_path)
    occupied=tmp_path/"occupied.json";occupied.write_text("reserved")
    source=isolated_source(tmp_path,stem="occupied")
    with pytest.raises(Exception):
        generate_parser_pair_authorization(source_path=source,expected_source_sha256=digest(source),
          manifest_path=occupied,record_path=tmp_path/"r",diff_path=tmp_path/"d",
          authorized_at="x",authorization_source="TEST",repo_root=ROOT,appworld_root=APPWORLD)


def test_duplicate_consumption_is_rejected(tmp_path):
    result,manifest,record,diff=generate(tmp_path)
    marker=consume_authorization(record,result["authorization_id"],result["sha256"])
    assert marker.exists()
    with pytest.raises(FileExistsError):
        consume_authorization(record,result["authorization_id"],result["sha256"])


@pytest.mark.parametrize("field,value",[
  ("experiment_actor_call_cap",49),("per_task_usd",.04),("task_ids",["other"]),
  ("seeds",[1]),("model_id","other"),("provider","other")])
def test_contract_tamper_is_rejected(tmp_path,field,value):
    source=altered(tmp_path,field,value)
    with pytest.raises(Exception):generate(tmp_path,source,field)


def test_source_hash_parser_fixture_and_cross_manifest_mismatch_are_rejected(tmp_path):
    manifest,record,diff=paths(tmp_path)
    source=isolated_source(tmp_path,stem="hash_check")
    with pytest.raises(Exception):
        generate_parser_pair_authorization(source_path=source,expected_source_sha256="0"*64,
          manifest_path=manifest,record_path=record,diff_path=diff,authorized_at="x",
          authorization_source="TEST",repo_root=ROOT,appworld_root=APPWORLD)
    data=json.loads(SOURCE.read_text());method=data["methods"][0]
    data["parser_arms"][method]["sha256"]="0"*64
    bad=tmp_path/"bad_parser.json";bad.write_text(json.dumps(data),encoding="utf-8")
    with pytest.raises(Exception):generate(tmp_path,bad,"bad_parser")
    data=json.loads(SOURCE.read_text());data["controlled_t1_fixture"]["sha256"]="0"*64
    bad=tmp_path/"bad_fixture.json";bad.write_text(json.dumps(data),encoding="utf-8")
    with pytest.raises(Exception):generate(tmp_path,bad,"bad_fixture")
    result,authorized,provenance,_=generate(tmp_path,stem="valid")
    auth=json.loads(authorized.read_text());rec=json.loads(provenance.read_text())
    rec["authorized_manifest_sha256"]="f"*64
    wrong=tmp_path/"wrong_record.json";wrong.write_text(json.dumps(rec),encoding="utf-8")
    with pytest.raises(Exception):validate_pair_authorization(authorized,auth,wrong,
      result["authorization_id"],result["sha256"],Path(auth["result_directory"]))


def test_output_directory_conflict_is_rejected(tmp_path):
    existing=tmp_path/"results";existing.mkdir()
    source=altered(tmp_path,"result_directory",str(existing))
    with pytest.raises(Exception):generate(tmp_path,source,"output")


def test_concurrent_generation_has_exactly_one_winner(tmp_path):
    def attempt(_):
        try: return generate(tmp_path)[0]["authorization_id"]
        except Exception: return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(attempt,range(2)))
    assert sum(x is not None for x in results)==1


def test_cli_orders_validation_and_consumption_before_runtime_and_provider():
    import inspect
    import m6_memory_runner.production_cli as cli
    source=inspect.getsource(cli.main)
    source=source[source.index("if a.mode.startswith('pair-')"):source.index("manifest=load_manifest")]
    validation=source.index("validate_pair_authorization")
    consumption=source.index("consume_authorization(a.authorization_record")
    runtime=source.rindex("run_authorized_parser_pair(")
    assert validation < consumption < runtime
