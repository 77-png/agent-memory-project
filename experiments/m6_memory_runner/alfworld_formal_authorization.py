"""Single-use authorization contract for the isolated 100-task formal evaluation."""
from __future__ import annotations
import hashlib, json, secrets, threading
from pathlib import Path
from csem.schema import require
from .alfworld_authorization import ALLOWED_CHANGES, _bytes, _exclusive, consume, sha256
from .alfworld_formal_evaluation import validate_formal_plan

VERSION = "alfworld-formal-main-v1-preauthorization"
_LOCK = threading.Lock()

def _formal_scope(source):
    keys=("benchmark","benchmark_version","python_executable","provider","api_base_url","model_id",
          "model_version","thinking_mode","tool_calling","temperature","prompt_sha256","methods","seed",
          "task_order","task_count","task_executions","limits","memory_injection_tokens","automatic_retries",
          "execution_order","evaluation_order","result_directory","held_out_manifest","source_hashes",
          "protocol","memory_initialization","success_feedback_to_formation")
    return {key:source[key] for key in keys}

def validate_pre_authorization(path, expected_sha256, policy, repo_root="."):
    require(sha256(path) == expected_sha256, "Pre-authorization SHA256 mismatch")
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    require(source.get("manifest_version") == VERSION and source.get("status") == "READY_TO_REQUEST_AUTHORIZATION"
            and source.get("real_execution_authorized") is False and source.get("authorization") is None,
            "Formal Manifest is not authorization-ready only")
    validate_formal_plan(source, policy, repo_root)
    return source

def generate_authorization(*, source_path, expected_source_sha256, policy, manifest_path,
                           record_path, diff_path, authorized_at, authorization_source,
                           authorization_source_sha256=None, repo_root="."):
    raw = authorization_source.encode("utf-8"); raw_sha = hashlib.sha256(raw).hexdigest()
    require(bool(authorization_source.strip()), "Explicit authorization required")
    if authorization_source_sha256 is not None: require(raw_sha == authorization_source_sha256, "Approval hash mismatch")
    paths = tuple(Path(x) for x in (manifest_path, record_path, diff_path)); claim = Path(str(source_path)+".authorization-generated.json")
    with _LOCK:
        require(not claim.exists() and not any(x.exists() for x in paths), "Authorization already generated or occupied")
        source = validate_pre_authorization(source_path, expected_source_sha256, policy, repo_root)
        auth_id = "alfworld-formal-" + secrets.token_hex(16); _exclusive(claim, _bytes({"state":"GENERATION_CLAIMED","authorization_id":auth_id}))
        created=[]
        try:
            authorized=json.loads(json.dumps(source)); authorized.update({"manifest_version":VERSION.replace("-preauthorization","-authorized"),
                "status":"AUTHORIZATION_GENERATED","real_execution_authorized":True,
                "authorization":{"authorization_id":auth_id,"record_path":str(paths[1]),"authorized_at":authorized_at,
                 "source_manifest_path":str(source_path),"source_manifest_sha256":expected_source_sha256,"single_use":True}})
            changed=sorted(k for k in set(source)|set(authorized) if source.get(k)!=authorized.get(k)); require(set(changed)==ALLOWED_CHANGES,"Unauthorized field change")
            manifest_bytes=_bytes(authorized); manifest_sha=hashlib.sha256(manifest_bytes).hexdigest()
            record={"authorization_id":auth_id,"state":"AUTHORIZATION_GENERATED","authorization_source":authorization_source,
                "authorization_source_sha256":raw_sha,"source_manifest_sha256":expected_source_sha256,
                "authorized_manifest_sha256":manifest_sha,"scope":_formal_scope(source),"single_use":True,"paid_execution":True}
            diff={"authorization_id":auth_id,"changed_top_level_fields":changed,"source_manifest_sha256":expected_source_sha256,"authorized_manifest_sha256":manifest_sha}
            for path,payload in ((paths[0],manifest_bytes),(paths[1],_bytes(record)),(paths[2],_bytes(diff))): _exclusive(path,payload);created.append(path)
            return {"authorization_id":auth_id,"manifest_sha256":manifest_sha}
        except BaseException:
            for path in reversed(created):
                try:path.unlink()
                except FileNotFoundError:pass
            try:claim.unlink()
            except FileNotFoundError:pass
            raise

def validate_authorization(manifest_path, record_path, manifest_sha256, authorization_id, policy, repo_root="."):
    require(sha256(manifest_path)==manifest_sha256,"Authorized Manifest hash mismatch")
    manifest=json.loads(Path(manifest_path).read_text(encoding="utf-8"));record=json.loads(Path(record_path).read_text(encoding="utf-8"))
    require(manifest.get("authorization",{}).get("authorization_id")==authorization_id
            and record.get("authorization_id")==authorization_id
            and record.get("authorized_manifest_sha256")==manifest_sha256,"Formal authorization mismatch")
    require(record.get("scope")==_formal_scope(manifest),"Formal authorization scope mismatch")
    validate_pre_authorization(manifest["authorization"]["source_manifest_path"],
        manifest["authorization"]["source_manifest_sha256"],policy,repo_root)
    return manifest,record
