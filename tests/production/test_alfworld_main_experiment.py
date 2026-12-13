import hashlib, json
from pathlib import Path
import pytest
from csem.schema import SchemaError
from m6_memory_runner.alfworld_main_experiment_authorization import validate_generation_request
from m6_memory_runner.alfworld_main_experiment_authorization_cli import main as authorization_main
from m6_memory_runner.alfworld_main_experiment_dry_run import run_main_dry_plan
from m6_memory_runner.alfworld_main_experiment_execution_cli import main as execution_main
from m6_memory_runner.alfworld_main_experiment_runner import validate_main_plan_before_provider
from m6_memory_runner.alfworld_production_runner import TaskAccessPolicy

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/"configs/alfworld_main_experiment_pre_authorization_v1.json"
HELD=ROOT/"configs/alfworld_held_out_freeze_v1.json"
LEDGER=ROOT/"artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json"
EXPECTED="6da2c73127dbda2f4fbf799c76cbbaefc5d6668c48ece333d90e2007866380a5"

def policy():return TaskAccessPolicy(HELD,LEDGER)
def load():return json.loads(MANIFEST.read_text(encoding="utf-8"))

def test_frozen_main_contract_and_sampling():
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest()==EXPECTED
    plan=load();tasks=validate_main_plan_before_provider(plan,policy())
    assert len(tasks)==30 and len({x.task_id for x in tasks})==30
    assert plan["methods"]==["No Memory","Basic Strategy Memory","CSEM Full"]
    assert (plan["limits"]["calls_per_task"],plan["limits"]["calls_per_method"],
            plan["limits"]["calls_experiment"])==(64,1920,5760)

def test_90_run_zero_network_lifecycle():
    result=run_main_dry_plan(load(),policy())
    assert result["status"]=="PASS" and len(result["results"])==90
    assert result["provider_network_calls"]==result["official_evaluator_calls"]==0
    assert result["worlds"]==90 and result["all_worlds_closed"]

def test_validate_dry_and_execution_preview_create_nothing(tmp_path):
    common=["--source-manifest",str(MANIFEST),"--expected-source-sha256",EXPECTED,
            "--held-out-manifest",str(HELD),"--exposure-ledger",str(LEDGER)]
    assert authorization_main(["--mode","validate-only",*common])==0
    paths=[str(tmp_path/x) for x in ("a.json","r.json","d.json")]
    assert authorization_main(["--mode","dry-run",*common,"--authorized-manifest",paths[0],
        "--authorization-record",paths[1],"--field-diff",paths[2]])==0
    assert not any(Path(x).exists() for x in paths)
    assert execution_main(["--mode","validate-only","--manifest",str(MANIFEST),
        "--held-out-manifest",str(HELD),"--exposure-ledger",str(LEDGER)])==0

def test_budget_or_task_tampering_fails_before_provider(tmp_path):
    data=load();data["limits"]["usd_experiment"]=4.51
    target=tmp_path/"tampered.json";target.write_text(json.dumps(data),encoding="utf-8")
    outputs=[tmp_path/x for x in ("a","r","d")]
    with pytest.raises(SchemaError):
        validate_generation_request(source_path=target,
            expected_source_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),policy=policy(),
            manifest_path=outputs[0],record_path=outputs[1],diff_path=outputs[2])
    assert not any(x.exists() for x in outputs)
