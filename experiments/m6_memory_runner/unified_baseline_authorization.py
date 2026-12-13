"""Single-use authorization artifacts bound only to Unified Baseline v3.

Importing this module performs no I/O. Production grants are created only by an
explicit tool invocation after a separately approved pre-authorization hash.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import threading

from csem.schema import require
from .authorization import validate_authorization
from .runtime_config import BASELINE_METHODS
from .unified_baseline import TASK_IDS,sha256,validate_unified_manifest


ALLOWED_MANIFEST_CHANGES={"manifest_version","status","real_execution_authorized","authorization"}
_GENERATION_LOCK=threading.Lock()


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))


def _bytes(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode("utf-8")


def _exclusive_write(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        os.write(fd,payload);os.fsync(fd)
    finally:os.close(fd)


def _claim_path(source_path):
    source_path=Path(source_path)
    return source_path.with_name(source_path.name+".authorization-generated.json")


def _scope(source,frozen_sha):
    mapping=source["runtime_call_budget_mapping"]
    return {"benchmark":source["benchmark"],"protocol_id":source["protocol_id"],
      "provider":source["provider"],"model_id":source["model_id"],
      "python_executable":source["python_executable"],"task_ids":source["task_ids"],
      "seeds":source["seeds"],"methods":source["methods"],
      "max_task_executions":source["task_execution_cap"],
      "execution_calls_per_task":mapping["execution_calls_per_task"],
      "memory_calls_per_task":mapping["memory_calls_per_task"],
      "task_model_calls":mapping["task_model_calls"],
      "method_model_calls":mapping["method_model_calls_for_two_tasks"],
      "experiment_actor_call_cap":source["experiment_actor_call_cap"],
      "experiment_aggregate_call_cap":source["experiment_aggregate_call_cap"],
      "per_task_usd":source["per_task_usd"],"per_method_usd":source["per_method_usd"],
      "experiment_total_usd":source["experiment_total_usd"],
      "memory_injection_tokens":source["memory_injection_tokens"],
      "automatic_retry":source["automatic_retry"],"evaluation_protocol":source["evaluation_protocol"],
      "initial_memory_policy":source["initial_memory_policy"],
      "official_scoring_isolation":source["official_scoring_isolation"],
      "snapshot_policy":source["snapshot_policy"],"source_hashes":source["source_hashes"],
      "task_spec_hashes":source["task_spec_hashes"],"frozen_config":source["pilot_config"],
      "frozen_config_sha256":frozen_sha,"output":source["result_directory"],
      "excluded":["automatic retries","additional tasks","additional seeds","additional methods",
                  "other benchmarks","ablations"]}


def validate_pre_authorization_contract(source_path,expected_source_sha256):
    source_path=Path(source_path)
    require(sha256(source_path)==expected_source_sha256,"Pre-authorization SHA256 mismatch")
    source=json.loads(source_path.read_text(encoding="utf-8"))
    require(source.get("manifest_version")=="m6-unified-baseline-v3-preauthorization",
            "Source is not the v3 pre-authorization manifest")
    require(source.get("status")=="READY_TO_REQUEST_REAUTHORIZATION","Source is not v3-ready")
    require(source.get("real_execution_authorized") is False and source.get("authorization") is None,
            "Source is already authorized")
    require(tuple(source.get("methods",()))==BASELINE_METHODS,"Method contract changed")
    require(tuple(source.get("task_ids",()))==TASK_IDS and source.get("seeds")==[0],
            "Task/order/seed contract changed")
    require(source.get("protocol_id")=="m6-unified-baseline-v1"
            and source.get("evaluation_protocol")=="online_prequential_predict_then_update",
            "Protocol changed")
    require(source.get("provider")=="DeepSeek Official API" and source.get("model_id")=="deepseek-flash",
            "Provider/model changed")
    require(source.get("python_executable")=="/home/angel/miniconda3/envs/m6-rb-production-env/bin/python",
            "Python runtime changed")
    require(source.get("task_execution_cap")==6 and source.get("experiment_actor_call_cap")==144
            and source.get("experiment_aggregate_call_cap")==168,"Execution cap changed")
    require(source.get("per_task_usd")==.03 and source.get("per_method_usd")==.06
            and source.get("experiment_total_usd")==.18,"USD cap changed")
    require(source.get("memory_injection_tokens")==4000 and source.get("automatic_retry") is False,
            "Memory/retry contract changed")
    frozen=source.get("pilot_config") or {}
    require(sha256(frozen["path"])==frozen["sha256"],"Frozen config SHA256 mismatch")
    frozen_data=json.loads(Path(frozen["path"]).read_text(encoding="utf-8"))
    for key in ("protocol_id","task_ids","seeds","methods","evaluation_protocol",
                "initial_memory_policy","automatic_retry","memory_injection_tokens","result_directory"):
        require(frozen_data.get(key)==source.get(key),"Frozen config contract mismatch: "+key)
    require(frozen_data.get("actor_call_cap_global")==source["experiment_actor_call_cap"]
            and frozen_data.get("aggregate_model_call_cap_global")==source["experiment_aggregate_call_cap"],
            "Frozen global call cap mismatch")
    require(frozen_data.get("per_task_usd")==source["per_task_usd"]
            and frozen_data.get("per_method_usd")==source["per_method_usd"]
            and frozen_data.get("experiment_total_usd")==source["experiment_total_usd"],
            "Frozen USD contract mismatch")
    return source


def generate_unified_baseline_authorization(*,source_path,expected_source_sha256,
        manifest_path,record_path,diff_path,authorized_at,authorization_source,
        repo_root,appworld_root):
    """Generate one grant; IDs are internal and the source contract is single-grant."""
    require(type(authorization_source) is str and bool(authorization_source.strip()),
            "Explicit authorization source is required")
    source_path=Path(source_path);paths=tuple(map(Path,(manifest_path,record_path,diff_path)))
    require(len(set(map(str,paths)))==3,"Authorization output paths must be distinct")
    claim=_claim_path(source_path)
    with _GENERATION_LOCK:
        require(not claim.exists(),"This pre-authorization contract already generated a grant")
        require(not any(x.exists() for x in paths),"Authorization output already exists")
        source=validate_unified_manifest(source_path,repo_root=repo_root,appworld_root=appworld_root)
        source=validate_pre_authorization_contract(source_path,expected_source_sha256)
        authorization_id="m6-unified-baseline-"+secrets.token_hex(16)
        # The claim is first and exclusive. A crash leaves a safe blocking record, never a second grant.
        _exclusive_write(claim,_bytes({"state":"GENERATION_CLAIMED","authorization_id":authorization_id,
          "source_manifest_sha256":expected_source_sha256}))
        created=[]
        try:
            authorized=json.loads(json.dumps(source))
            authorized["manifest_version"]="m6-unified-baseline-v3-authorized"
            authorized["status"]="AUTHORIZATION_GENERATED"
            authorized["real_execution_authorized"]=True
            authorized["authorization"]={"authorization_id":authorization_id,
              "record_path":str(paths[1]),"authorized_at":authorized_at,
              "source_manifest_path":str(source_path),
              "source_manifest_sha256":expected_source_sha256,"single_use":True}
            changed=sorted(k for k in set(source)|set(authorized)
                           if canonical(source.get(k))!=canonical(authorized.get(k)))
            require(set(changed)==ALLOWED_MANIFEST_CHANGES,"Unauthorized manifest field diff")
            manifest_bytes=_bytes(authorized);manifest_sha=hashlib.sha256(manifest_bytes).hexdigest()
            frozen_sha=source["pilot_config"]["sha256"]
            record={"authorization_id":authorization_id,"state":"AUTHORIZATION_GENERATED",
              "source_type":"explicit_user_message_in_current_MSBD6910_M6_thread",
              "source_statement":authorization_source.strip(),"authorized_at":authorized_at,
              "source_manifest_path":str(source_path),"source_manifest_sha256":expected_source_sha256,
              "authorized_manifest_path":str(paths[0]),"authorized_manifest_sha256":manifest_sha,
              "single_use":True,"paid_execution":True,"scope":_scope(source,frozen_sha)}
            diff={"source_manifest_path":str(source_path),"source_manifest_sha256":expected_source_sha256,
              "authorized_manifest_path":str(paths[0]),"authorized_manifest_sha256":manifest_sha,
              "authorization_id":authorization_id,"changed_top_level_fields":changed,
              "unchanged_protocol_fields":sorted(set(source)-set(changed))}
            for path,payload in ((paths[0],manifest_bytes),(paths[1],_bytes(record)),(paths[2],_bytes(diff))):
                _exclusive_write(path,payload);created.append(path)
            claim_payload={"state":"AUTHORIZATION_GENERATED","authorization_id":authorization_id,
              "source_manifest_sha256":expected_source_sha256,"authorized_manifest_sha256":manifest_sha,
              "authorized_manifest_path":str(paths[0]),"record_path":str(paths[1])}
            tmp=claim.with_suffix(claim.suffix+".tmp")
            _exclusive_write(tmp,_bytes(claim_payload));os.replace(tmp,claim)
            return {"manifest":str(paths[0]),"sha256":manifest_sha,"authorization_id":authorization_id,
                    "record":str(paths[1]),"diff":str(paths[2]),"claim":str(claim),
                    "state":"AUTHORIZATION_GENERATED"}
        except Exception:
            for path in reversed(created):
                try:path.unlink()
                except FileNotFoundError:pass
            # Remove only a claim from this failed in-process generation.
            try:claim.unlink()
            except FileNotFoundError:pass
            raise


def validate_unified_authorization(manifest_path,manifest,record_path,authorization_id,
                                   manifest_sha256,appworld_root,output):
    """Add Unified-specific scope checks, then use the existing Production validator."""
    record=validate_authorization(manifest_path,manifest,record_path,authorization_id,
                                  manifest_sha256,appworld_root,output)
    require(record.get("state")=="AUTHORIZATION_GENERATED","Authorization state mismatch")
    scope=record.get("scope") or {};mapping=manifest["runtime_call_budget_mapping"]
    require(scope.get("protocol_id")==manifest["protocol_id"]
            and scope.get("seeds")==manifest["seeds"]
            and scope.get("python_executable")==manifest["python_executable"],
            "Unified runtime scope mismatch")
    require(scope.get("experiment_actor_call_cap")==manifest["experiment_actor_call_cap"]
            and scope.get("experiment_aggregate_call_cap")==manifest["experiment_aggregate_call_cap"],
            "Unified global call cap mismatch")
    require(scope.get("memory_injection_tokens")==manifest["memory_injection_tokens"]
            and scope.get("automatic_retry") is False,"Unified memory/retry scope mismatch")
    require(scope.get("evaluation_protocol")==manifest["evaluation_protocol"]
            and scope.get("official_scoring_isolation")==manifest["official_scoring_isolation"]
            and scope.get("snapshot_policy")==manifest["snapshot_policy"],
            "Unified evaluation/snapshot scope mismatch")
    require(scope.get("frozen_config_sha256")==manifest["pilot_config"]["sha256"],
            "Unified frozen config scope mismatch")
    require(scope.get("task_model_calls")==mapping["task_model_calls"],"Unified call mapping mismatch")
    return record
