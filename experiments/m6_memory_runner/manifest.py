"""Strict experiment manifest validation. UNKNOWN always blocks real mode."""
import json
from pathlib import Path
from csem.schema import canonical,require

UNKNOWN='UNKNOWN'
REQUIRED=(
 'provider','model_id','python_executable','python_version','tokenizer','tokenizer_version','token_counting','base_prompt_sha256','method_template_sha256',
 'generator_max_calls','memory_operation_max_calls','max_react_rounds','memory_injection_tokens',
 'model_max_input_tokens','model_max_output_tokens','input_usd_per_million','output_usd_per_million',
 'cached_input_usd_per_million','per_task_usd','per_method_usd','experiment_total_usd',
 'task_ids','seeds','source_revision','source_hashes','snapshot_policy','official_scoring_isolation')

def unknown_paths(value,path=''):
    found=[]
    if value==UNKNOWN: found.append(path or '$')
    elif isinstance(value,dict):
        for k,v in value.items(): found.extend(unknown_paths(v,path+'.'+k if path else k))
    elif isinstance(value,list):
        for i,v in enumerate(value): found.extend(unknown_paths(v,f'{path}[{i}]'))
    return found

def validate_manifest(data,real=False):
    require(type(data) is dict and set(REQUIRED)<=set(data),'Manifest fields missing')
    blockers=unknown_paths(data)
    require(not real or not blockers,'UNKNOWN manifest fields block real execution')
    old=data['task_ids']==['b7a9ee9_2','3ab5b8b_2'] and data['experiment_total_usd']==0.42
    rb=data['task_ids']==['aa8502b_3','aa8502b_2'] and data['experiment_total_usd']==0.36 and \
       data.get('methods',[])[-1:]==['ReasoningBank-Adapted']
    require((old or rb) and len(data['seeds'])>0,'Frozen task order/seeds/budget invalid')
    require(data['per_task_usd']==0.03 and data['per_method_usd']==0.10,'Budget drift')
    require(data.get('execution_usd',0)+data.get('memory_usd',0)<=data['per_task_usd']+1e-12,'Phase budget drift')
    require(data['official_scoring_isolation']['score_to_memory'] is False,'Score leakage')
    require(data.get('real_execution_authorized') is False or real,'Authorization flag misuse')
    return blockers

def load_manifest(path,real=False):
    data=json.loads(Path(path).read_text(encoding='utf-8')); validate_manifest(data,real=real); return data
