"""Fail-closed contracts and zero-network lifecycle for parser-pair experiments."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from csem.parser_binding import bind_parser, ORIGINAL_ID, EXTENDED_ID
from csem.schema import require
from csem.trajectory import bridge_learning_view
from .metering import BudgetLedger
from .production_glue import ProductionMemoryHook


PAIR_METHODS = ("CSEM Full + Original Parser", "CSEM Full + Extended Parser")
PAIR_IDS = {
    PAIR_METHODS[0]: ORIGINAL_ID,
    PAIR_METHODS[1]: EXTENDED_ID,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_pair_manifest(path, *, repo_root, appworld_root, output=None, real=False):
    path=Path(path);repo_root=Path(repo_root).resolve();appworld_root=Path(appworld_root).resolve()
    data=json.loads(path.read_text(encoding="utf-8"))
    require(tuple(data.get("methods",()))==PAIR_METHODS, "Parser-pair method drift")
    require(data.get("task_ids")==["aa8502b_2"] and data.get("seeds")==[0], "Task/seed drift")
    require(data.get("generator_max_calls")==24 and data.get("experiment_actor_call_cap")==48,
            "Actor-call cap drift")
    require(data.get("per_task_usd")==.03 and data.get("per_method_usd")==.03
            and data.get("experiment_total_usd")==.06, "USD cap drift")
    require(data.get("execution_usd")==.02 and data.get("memory_usd")==.01, "Phase budget drift")
    require(data.get("memory_injection_tokens")==4000 and data.get("automatic_retry") is False,
            "Memory/retry policy drift")
    require(data["official_scoring_isolation"].get("score_to_memory") is False, "Score leakage")
    require(not real or data.get("real_execution_authorized") is True, "Real execution not authorized")
    require(data.get("real_execution_authorized") is False or real, "Authorization flag misuse")
    for relative, expected in data["source_hashes"].items():
        target=(repo_root/relative).resolve()
        require(target.is_file() and sha256(target)==expected, "Source hash mismatch: "+relative)
    for task_id,expected in data["task_spec_hashes"].items():
        target=appworld_root/"data/tasks"/task_id/"specs.json"
        require(target.is_file() and sha256(target)==expected, "Task spec hash mismatch: "+task_id)
    bindings={}
    for method in PAIR_METHODS:
        entry=data["parser_arms"][method]
        require(entry.get("parser_id")==PAIR_IDS[method], "Parser id mismatch: "+method)
        bindings[method]=bind_parser(repo_root,entry["parser_id"],entry["path"],entry["sha256"])
    fixture=data["controlled_t1_fixture"]
    require(sha256(repo_root/fixture["path"])==fixture["sha256"] and fixture["shared_across_arms"] is True,
            "Controlled T1 fixture mismatch")
    expected_output=Path(data["result_directory"])
    if output is not None: require(Path(output)==expected_output, "Output path mismatch")
    require(not expected_output.exists(), "Output directory already exists")
    return data,bindings


def fixture_trajectory(repo_root, manifest):
    fixture=json.loads((Path(repo_root)/manifest["controlled_t1_fixture"]["path"]).read_text(encoding="utf-8"))
    steps=[];audit_steps=[]
    for index,item in enumerate(fixture["actor_visible_steps"],1):
        observation=json.dumps(item["observation"],sort_keys=True)
        steps.append({"output":"","code":item["endpoint"]+"()","executed":True,"observation":observation})
        audit_steps.append({"step":index,"observation_actor_seen":True,
            "redacted_visible_observation_sha256":hashlib.sha256(observation.encode()).hexdigest()})
    record={"instruction":fixture["instruction"],"trajectory":steps,"termination":"trace_end"}
    record_sha=hashlib.sha256(json.dumps(record,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    envelope={"episode":{"task_id":fixture["task_id"],**record},"audit":{
        "task_id":fixture["task_id"],"policy":"actor-seen-v1","captured_returns_forwarded":False,
        "host_termination_not_learned":True,"instruction_actor_seen":True,"record_sha256":record_sha,
        "steps":audit_steps}}
    return bridge_learning_view(envelope,"m6-parser-pair-controlled-t1")


def parser_pair_memory_preflight(manifest, bindings, repo_root, count_text=len):
    trajectory=fixture_trajectory(repo_root,manifest);rows=[]
    for method in PAIR_METHODS:
        ledger=BudgetLedger(.03,.03,.06)
        hook=ProductionMemoryHook("pair-preflight","CSEM Full",count_text,ledger,4000,bindings[method])
        empty=hook.adapter.snapshot();formation=hook.adapter.update(trajectory);t1=hook.adapter.snapshot()
        context,audit=hook.retrieve_audited(manifest["task_public_instruction"])
        rejected={x["strategy_id"] for x in audit["rejected"]}
        injected=[x["strategy_id"] for x in audit["decisions"] if x["accepted"] and x["strategy_id"] not in rejected]
        rows.append({"method":method,"parser_id":bindings[method].parser_id,"same_parser_for_formation_and_adaptation":True,
          "empty_snapshot":json.loads(empty),"formation":formation,"t1_snapshot_bytes":len(t1.encode()),
          "parse_accepted":not any("current_contract_unparsed" in x["reasons"] for x in audit["decisions"]),
          "compatible":sum(x["status"]=="Compatible" for x in audit["decisions"]),
          "conflict":sum(x["status"]=="Conflict" for x in audit["decisions"]),
          "unknown":sum(x["status"]=="Unknown" for x in audit["decisions"]),
          "injected_units":len(injected),"injected_ids":injected,"injected_tokens":audit["context_tokens"],
          "context_nonempty":bool(context),"provider_initialized":False,"paid_calls":0})
    require(rows[0]["empty_snapshot"]==rows[1]["empty_snapshot"], "Initial snapshots differ")
    require(rows[0]["injected_units"]==0 and rows[1]["injected_units"]==3, "Parser-pair contract mismatch")
    return {"status":"PARSER_PAIR_MEMORY_READY","rows":rows,"paid_calls":0,"provider_initialized":False}


def validate_pair_authorization(manifest_path,manifest,record_path,authorization_id,manifest_sha256,output):
    record=json.loads(Path(record_path).read_text(encoding="utf-8"));actual=sha256(manifest_path)
    require(actual==manifest_sha256==record.get("authorized_manifest_sha256"),"Authorization Manifest mismatch")
    authorization=manifest.get("authorization",{})
    require(record.get("authorization_id")==authorization_id,"Authorization ID mismatch")
    require(authorization.get("authorization_id")==authorization_id,
            "Manifest authorization reference mismatch")
    require(record.get("state")=="AUTHORIZATION_GENERATED","Authorization state mismatch")
    require(manifest.get("status")=="AUTHORIZATION_GENERATED"
            and manifest.get("real_execution_authorized") is True,"Manifest is not authorized")
    require(record.get("authorized_manifest_path")==str(Path(manifest_path)),"Authorized Manifest path mismatch")
    require(record.get("source_manifest_sha256")==authorization.get("source_manifest_sha256"),
            "Authorization source Manifest mismatch")
    require(authorization.get("record_path")==str(Path(record_path)),"Authorization record path mismatch")
    require(record.get("single_use") is True and record.get("paid_execution") is True,
            "Authorization is not single-use paid scope")
    scope=record.get("scope") or {}
    require(scope.get("methods")==list(PAIR_METHODS) and scope.get("task_ids")==["aa8502b_2"],
            "Authorization task/method mismatch")
    require(scope.get("seeds")==[0] and scope.get("provider")==manifest.get("provider")
            and scope.get("model_id")==manifest.get("model_id")
            and scope.get("python_executable")==manifest.get("python_executable"),
            "Authorization runtime scope mismatch")
    require(scope.get("parser_arms")==manifest.get("parser_arms")
            and scope.get("controlled_t1_fixture")==manifest.get("controlled_t1_fixture"),
            "Authorization parser/fixture scope mismatch")
    require(scope.get("max_task_executions")==2 and scope.get("actor_call_cap")==48,
            "Authorization execution cap mismatch")
    require(scope.get("actor_calls_per_arm")==24 and scope.get("memory_calls_per_task")==4
            and scope.get("aggregate_calls_per_task")==28,"Authorization call budget mismatch")
    require(scope.get("experiment_total_usd")==.06 and scope.get("per_task_usd")==.03
            and scope.get("per_method_usd")==.03,
            "Authorization USD mismatch")
    require(scope.get("automatic_retry") is False,"Authorization retry policy mismatch")
    require(scope.get("output")==str(output) and str(output)==manifest.get("result_directory")
            and not Path(output).exists(),"Authorization output mismatch")
    return record
