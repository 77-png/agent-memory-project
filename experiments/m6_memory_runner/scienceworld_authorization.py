"""ScienceWorld immutable validation and one-time authorization primitives."""
from __future__ import annotations
import hashlib,json,os,secrets
from pathlib import Path
from csem.schema import require
from .scienceworld_deepseek import prompt_sha256

METHODS=("No Memory","Basic Strategy Memory","CSEM Full")
SMOKE_METHODS=("No Memory",)
ALLOWED_CHANGES={"manifest_version","status","real_execution_authorized","authorization"}
def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _wire(value):return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()
def _exclusive(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,"O_BINARY",0),0o600)
    try:os.write(fd,payload);os.fsync(fd)
    finally:os.close(fd)

def validate_pre_authorization(path,expected_sha256):
    require(sha256(path)==expected_sha256,"ScienceWorld Manifest SHA256 mismatch")
    source=json.loads(Path(path).read_text(encoding="utf-8"))
    schema=source.get("schema_version")
    require(schema in {"scienceworld-production-pilot-v1","scienceworld-actor-smoke-v1","scienceworld-conductivity-two-task-v1"},
            "Wrong ScienceWorld schema")
    require(source.get("status")=="READY_TO_REQUEST_AUTHORIZATION"
        and source.get("real_execution_authorized") is False and source.get("authorization") is None,
        "ScienceWorld Manifest is not authorization-ready")
    require(source.get("initial_state_protocol_confirmed") is True,"Native randomized protocol not confirmed")
    expected_methods=(SMOKE_METHODS if schema=="scienceworld-actor-smoke-v1" else
                      ("CSEM Full",) if schema=="scienceworld-conductivity-two-task-v1" else METHODS)
    require(tuple(source.get("methods",()))==expected_methods and source.get("seed")==0,"Method/seed drift")
    require(source.get("provider")=="DeepSeek Official API" and source.get("model_id")=="deepseek-flash"
        and source.get("thinking_mode")=="disabled" and source.get("tool_calling")=="disabled",
        "Provider/model drift")
    require(source.get("prompt_sha256")==prompt_sha256(),"Prompt hash mismatch")
    require(source.get("automatic_retries") is False and source.get("held_out_access") is False,"Safety drift")
    tasks=source.get("tasks")
    if schema=="scienceworld-actor-smoke-v1":
        require(isinstance(tasks,list)and len(tasks)==1
            and tasks[0].get("task_id")=="find-plant:151"
            and tasks[0].get("task_name")=="find-plant"
            and tasks[0].get("variation_id")==151,
            "Actor smoke task drift")
    elif schema=="scienceworld-conductivity-two-task-v1":
        require(isinstance(tasks,list) and [x.get('task_id') for x in tasks]==['test-conductivity:450','test-conductivity:451']
            and all(x.get('task_name')=='test-conductivity' and x.get('split')=='dev' for x in tasks),'Two-task identity/order drift')
        require(source.get('memory_initialization')=='independent_empty' and source.get('formation_model_calls')==0
            and source.get('other_model_calls')==0,'Memory or model-call contract drift')
    else:
        require(isinstance(tasks,list)and len(tasks)==6
            and len({x["task_id"] for x in tasks})==6,"Task matrix drift")
    candidate_binding=source.get("candidate_manifest")or{};candidate_path=Path(candidate_binding.get("path",""))
    ledger_binding=source.get("exposure_ledger")or{};ledger_path=Path(ledger_binding.get("path",""))
    require(candidate_path.is_file()and sha256(candidate_path)==candidate_binding.get("sha256"),"Candidate Manifest mismatch")
    require(ledger_path.is_file()and sha256(ledger_path)==ledger_binding.get("sha256"),"Exposure Ledger mismatch")
    candidate=json.loads(candidate_path.read_text(encoding="utf-8"));rows=candidate.get("rows")or[]
    require([x.get("task_id") for x in rows]==[x.get("task_id") for x in tasks],"Candidate task order drift")
    ledger=json.loads(ledger_path.read_text(encoding="utf-8"));ledger_rows=ledger.get("rows")or[]
    classes={x.get("task_id"):x.get("classification") for x in ledger_rows}
    allowed_classifications=({"development_exposed_engineering_only"}
        if schema=="scienceworld-actor-smoke-v1" else {"development_exposed"})
    require(all(classes.get(x["task_id"]) in allowed_classifications for x in tasks),"Non-development task denied")
    limits=source.get("limits")or{}
    if schema=="scienceworld-actor-smoke-v1":
        require(limits.get("max_steps")==16 and limits.get("calls_per_task")==16
            and limits.get("calls_per_method")==16 and limits.get("calls_experiment")==16,
            "Actor smoke call budget drift")
        require(limits.get("usd_per_task")==.10 and limits.get("usd_per_method")==.10
            and limits.get("usd_experiment")==.10,"Actor smoke USD budget drift")
        require(source.get("official_success_criterion")=="native_score_equals_100"
            and source.get("gold_path_access") is False
            and source.get("oracle_access") is False
            and source.get("scripted_solver") is False,
            "Actor smoke evaluation contract drift")
    elif schema=="scienceworld-conductivity-two-task-v1":
        require(limits.get('max_steps')==40 and limits.get('calls_per_task')==40
            and limits.get('calls_per_method')==80 and limits.get('calls_experiment')==80,'Two-task call budget drift')
        require(limits.get('usd_per_task')==1.5 and limits.get('usd_per_method')==3.0
            and limits.get('usd_experiment')==3.0,'Two-task USD budget drift')
        require(limits.get('max_output_tokens')==512 and source.get('context_tokens')==1000000,
            'Two-task context/output drift')
    else:
        require(limits.get("max_steps")==64 and limits.get("calls_per_task")==64
            and limits.get("calls_per_method")==384 and limits.get("calls_experiment")==1152,
            "Call budget drift")
        require(limits.get("usd_per_task")==.05 and limits.get("usd_per_method")==.30
            and limits.get("usd_experiment")==.90,"USD budget drift")
    source_hashes=source.get("source_hashes")
    require(isinstance(source_hashes,dict)and bool(source_hashes),"Source hashes missing")
    if schema=='scienceworld-conductivity-two-task-v1':
        required={str(path).replace('\\','/') for base in (Path('csem'),Path('experiments/m6_memory_runner'))
                  for path in base.rglob('*.py')}
        require(set(source_hashes)==required,'Incomplete project source closure')
        lock=source.get('environment_lock') or {};lock_path=Path(lock.get('path',''))
        require(lock_path.is_file() and sha256(lock_path)==lock.get('sha256'),'Environment lock mismatch')
        if source.get('manifest_version')=='scienceworld-8l-v3-preauthorization':
            inventory=source.get('bounded_runtime_inventory') or {};inventory_path=Path(inventory.get('path',''))
            require(inventory_path.is_file() and sha256(inventory_path)==inventory.get('sha256'),'Runtime inventory mismatch')
    for relative,expected in source_hashes.items():
        target=Path(relative);require(target.is_file()and sha256(target)==expected,"Source hash mismatch: "+relative)
    require(not Path(source["result_directory"]).exists(),"Output directory occupied")
    return source

def generate_authorization(*,source_path,expected_sha256,manifest_path,record_path,approval,approval_sha256):
    require(hashlib.sha256(approval.encode()).hexdigest()==approval_sha256,"Approval UTF-8 mismatch")
    source=validate_pre_authorization(source_path,expected_sha256)
    if source.get("schema_version")=="scienceworld-actor-smoke-v1":
        required=(expected_sha256,"find-plant:151","16 Provider calls",
                  "$0.10 per task","$0.10 per method","$0.10 global")
        require(all(value in approval for value in required),"Actor smoke approval scope incomplete")
    elif source.get('schema_version')=='scienceworld-conductivity-two-task-v1':
        required=(expected_sha256,'test-conductivity:450','test-conductivity:451',
                  '40 calls/task','$1.50/task','$3.00/global')
        require(all(value in approval for value in required),'Two-task approval scope incomplete')
    require(not Path(manifest_path).exists()and not Path(record_path).exists(),"Authorization output occupied")
    authorization_id="scienceworld-pilot-"+secrets.token_hex(16)
    authorized=json.loads(json.dumps(source));authorized.update(manifest_version=source["manifest_version"].replace("preauthorization","authorized"),
        status="AUTHORIZATION_GENERATED",real_execution_authorized=True,
        authorization={"authorization_id":authorization_id,"source_manifest_sha256":expected_sha256,
                       "source_manifest_path":str(source_path),"record_path":str(record_path),"single_use":True})
    require({k for k in set(source)|set(authorized) if source.get(k)!=authorized.get(k)}==ALLOWED_CHANGES,
            "Unauthorized field change")
    manifest_wire=_wire(authorized);manifest_sha=hashlib.sha256(manifest_wire).hexdigest()
    _exclusive(manifest_path,manifest_wire)
    _exclusive(record_path,_wire({"authorization_id":authorization_id,"state":"AUTHORIZATION_GENERATED",
        "authorized_manifest_sha256":manifest_sha,"source_manifest_sha256":expected_sha256,
        "approval_sha256":approval_sha256,"scope":source,"single_use":True}))
    return authorization_id,manifest_sha

def validate_and_consume(manifest_path,record_path,manifest_sha,authorization_id):
    require(sha256(manifest_path)==manifest_sha,"Authorized Manifest mismatch")
    manifest=json.loads(Path(manifest_path).read_text(encoding="utf-8"));record=json.loads(Path(record_path).read_text(encoding="utf-8"))
    require(record.get("authorization_id")==authorization_id
        and record.get("authorized_manifest_sha256")==manifest_sha,"Authorization mismatch")
    require(manifest.get("authorization",{}).get("authorization_id")==authorization_id,"Manifest ID mismatch")
    source=validate_pre_authorization(manifest["authorization"]["source_manifest_path"],
        manifest["authorization"]["source_manifest_sha256"])
    require(record.get("scope")==source,"Authorization scope mismatch")
    marker=Path(str(record_path)+".consumed.json")
    _exclusive(marker,_wire({"state":"CONSUMED_FOR_SINGLE_ATTEMPT","authorization_id":authorization_id,
                             "manifest_sha256":manifest_sha}))
    return manifest,marker
