import concurrent.futures
import copy
import inspect
import json
from pathlib import Path

import pytest

from m6_memory_runner.learning_curve import (build_prequential_curves,
    production_rows_to_prequential_points)
from m6_memory_runner.production_runtime import claim_output_directory
from m6_memory_runner.runtime_config import BASELINE_METHODS,validate_all_runtime_configs
from m6_memory_runner.unified_baseline import (TASK_IDS,unified_mock_preflight,
    validate_unified_manifest,validate_unified_result_row)


ROOT=Path(__file__).resolve().parents[2]
APPWORLD=Path("/home/angel/projects/ace-baseline/ace-appworld")
MANIFEST=ROOT/"configs/m6_unified_baseline_pre_authorization_v3.json"


def isolated_manifest(tmp_path, **changes):
    data=json.loads(MANIFEST.read_text())
    data["result_directory"]=str(tmp_path/"real_results")
    data.update(changes)
    path=tmp_path/"manifest.json";path.write_text(json.dumps(data),encoding="utf-8")
    return path,data


def result_row(method,position,success=True):
    return {"schema_version":"m6-unified-result-v1","protocol_id":"m6-unified-baseline-v1",
      "method":method,"task_id":TASK_IDS[position-1],"seed":0,"position":position,
      "official_success":success,"status":"completed","failure_reason":None,
      "update_committed":True,"metrics":{"actor_calls":2,"provider_requests":2,
        "input_tokens":100,"output_tokens":10,"cached_input_tokens":5,"reasoning_tokens":0,
        "api_cost_usd":.001,"provider_latency_seconds":1.0,"wall_seconds":2.0},
      "memory":{"snapshot_source_task_ids":list(TASK_IDS[:position]),
        "snapshot_before_sha256":"a"*64,"snapshot_after_sha256":"b"*64,
        "snapshot_before_count":0,"snapshot_after_count":0 if method=="No Memory" else position,
        "snapshot_after_bytes":10,"formation_added":0 if method=="No Memory" else 1,
        "retrieval_count":0,"compatible":0,"conflict":0,"unknown":0,
        "injection_count":0,"injected_ids":[],"injection_tokens":0}}


def test_manifest_whitelist_hashes_tasks_budgets_and_runtime_configs(tmp_path):
    path,_=isolated_manifest(tmp_path)
    data=validate_unified_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)
    assert tuple(data["methods"])==BASELINE_METHODS and tuple(data["task_ids"])==TASK_IDS
    configs=validate_all_runtime_configs(data,APPWORLD)
    assert tuple(configs)==BASELINE_METHODS
    assert all(c.execution_calls==24 and c.memory_calls==4 and c.task_model_calls==28
               and c.max_model_calls==56 and c.per_task_usd==.03 and c.overall_usd==.06
               for c in configs.values())


@pytest.mark.parametrize("field,value",[
  ("methods",["No Memory","CSEM Full"]),("task_ids",["024c982_2","024c982_1"]),
  ("seeds",[1]),("generator_max_calls",25),("experiment_total_usd",.19),
  ("automatic_retry",True),("real_execution_authorized",True)])
def test_manifest_tamper_fails_closed(tmp_path,field,value):
    path,_=isolated_manifest(tmp_path,**{field:value})
    with pytest.raises(Exception):
        validate_unified_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)


def test_source_hash_task_hash_and_output_conflict_fail_closed(tmp_path):
    path,data=isolated_manifest(tmp_path)
    data["source_hashes"]["csem/schema.py"]="0"*64;path.write_text(json.dumps(data))
    with pytest.raises(Exception):validate_unified_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)
    path,data=isolated_manifest(tmp_path);data["task_spec_hashes"][TASK_IDS[0]]="0"*64;path.write_text(json.dumps(data))
    with pytest.raises(Exception):validate_unified_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)
    occupied=tmp_path/"occupied";occupied.mkdir()
    path,_=isolated_manifest(tmp_path,result_directory=str(occupied))
    with pytest.raises(Exception):validate_unified_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)


def test_three_methods_complete_mock_lifecycle_and_budget_isolation(tmp_path):
    path,_=isolated_manifest(tmp_path)
    data=validate_unified_manifest(path,repo_root=ROOT,appworld_root=APPWORLD)
    result=unified_mock_preflight(data,appworld_root=APPWORLD,count_tokens=len)
    assert result["status"]=="UNIFIED_BASELINE_MOCK_READY" and result["paid_calls"]==0
    rows={x["method"]:x for x in result["methods"]}
    assert rows["No Memory"]["t1_added"]==0
    assert rows["Basic Strategy Memory"]["basic_strategies"]>0
    assert rows["CSEM Full"]["strategies"]>0
    assert all(result["cap_stop_checks"].values()) and result["snapshot_hashes_unique"]


def test_unified_schema_converts_to_strict_prequential_curve():
    rows=[result_row(method,pos) for method in BASELINE_METHODS for pos in (1,2)]
    for row in rows:validate_unified_result_row(row)
    points=production_rows_to_prequential_points(rows,protocol_id="m6-unified-baseline-v1",
                                                  task_order=TASK_IDS)
    curves=build_prequential_curves(points,protocol_id="m6-unified-baseline-v1",task_order=TASK_IDS)
    assert all(len(x)==2 for x in curves["curves"].values())
    bad=copy.deepcopy(rows);bad[0]["update_committed"]=False
    with pytest.raises(Exception):production_rows_to_prequential_points(
        bad,protocol_id="m6-unified-baseline-v1",task_order=TASK_IDS)


def test_atomic_output_claim_has_one_winner_and_rejects_repeat(tmp_path):
    target=tmp_path/"claim"
    def attempt(_):
        try:claim_output_directory(target);return True
        except FileExistsError:return False
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(attempt,range(2)))==1
    with pytest.raises(FileExistsError):claim_output_directory(target)


def test_cli_order_fails_closed_before_provider_factory_and_consumes_once():
    import m6_memory_runner.production_cli as cli
    source=inspect.getsource(cli.main);branch=source[source.index("if a.mode.startswith('baseline-')"):source.index("if a.mode.startswith('pair-')")]
    assert branch.index("validate_unified_manifest") < branch.index("bind_production_factories")
    real=branch[branch.index("if not a.authorization_id"):]
    assert real.index("validate_unified_authorization(") < real.index("consume_authorization(a.authorization_record")
    assert real.index("consume_authorization(a.authorization_record") < real.rindex("run_authorized_unified_baseline(")
    controller=inspect.getsource(__import__('m6_memory_runner.production_runtime',fromlist=['run_authorized_methods']).run_authorized_methods)
    assert controller.index("claim_output_directory") < controller.index("bundle.provider_factory")
