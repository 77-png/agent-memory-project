"""Four-method AppWorld formal comparison contract; no imports initialize AppWorld."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from csem.schema import require

METHODS=("No Memory","Basic Strategy Memory","ReasoningBank-Adapted","CSEM Full")
def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_formal_manifest(path,repo_root,appworld_root,output=None,real=False):
    path=Path(path);root=Path(repo_root);app=Path(appworld_root);data=json.loads(path.read_text(encoding='utf-8'))
    require(data.get('manifest_version')=='appworld-formal-main-v1-preauthorization','AppWorld formal version drift')
    require(tuple(data.get('methods',()))==METHODS and data.get('seed')==0,'AppWorld method/seed drift')
    require(data.get('protocol')=='sequential_online_prequential_predict_update_evaluate'
            and data.get('initial_memory_policy')=='independent_empty_per_method','AppWorld online protocol drift')
    require(data.get('automatic_retry') is False,'AppWorld retry must be disabled')
    candidate=data.get('candidate_manifest') or {};candidate_path=root/candidate.get('path','')
    require(candidate_path.is_file() and sha256(candidate_path)==candidate.get('sha256'),'AppWorld candidate mismatch')
    frozen=json.loads(candidate_path.read_text(encoding='utf-8'))
    require(tuple(data.get('task_ids',()))==tuple(frozen['task_order']) and len(frozen['task_order'])==100,
            'AppWorld task order drift')
    require(frozen['category_counts']=={'information_oriented':50,'state_changing':50},'AppWorld category drift')
    require(data.get('task_executions')==400,'AppWorld execution count drift')
    external={'v11_agent.py':app/'experiments/memory_benchmark_v11/agent.py',
      'v11_runner.py':app/'experiments/memory_benchmark_v11/runner.py','v11_learning.py':app/'experiments/memory_benchmark_v11/learning.py',
      'base_provider_llm.py':app/'experiments/memory_benchmark/llm.py','v11_metering.py':app/'experiments/memory_benchmark_v11/metering.py'}
    require(set(external).issubset(data.get('source_hashes',{})),
            'Mandatory external ACE source bindings missing')
    for relative,expected in data.get('source_hashes',{}).items():
        target=external.get(relative,root/relative);require(target.is_file() and sha256(target)==expected,'Source hash mismatch: '+relative)
    for task_id,expected in data.get('task_spec_hashes',{}).items():
        target=app/'data/tasks'/task_id/'specs.json';require(target.is_file() and sha256(target)==expected,'Task spec mismatch: '+task_id)
    require(set(data.get('task_spec_hashes',{}))==set(data['task_ids']),'Task hash coverage drift')
    require(data.get('real_execution_authorized') is real and (data.get('authorization') is not None)==real,
            'Authorization state mismatch')
    target=Path(data['result_directory']);
    if output is not None:require(Path(output)==target,'Output path drift')
    require(not target.exists(),'Output already exists')
    return data

def run_authorized_formal(manifest,bundle,output,authorization_id,runtime_configs):
    from .six_method_runtime import run_authorized_six_method_pilot
    return run_authorized_six_method_pilot(manifest,bundle,output,authorization_id,runtime_configs,methods=METHODS)
