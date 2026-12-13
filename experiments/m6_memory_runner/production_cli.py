"""Fail-closed M6 entry point. Mock/static modes never read credentials."""
import argparse,json,socket,sys
from pathlib import Path
from .manifest import load_manifest
from .production_glue import audit_frozen_v11
from .factories import bind_production_factories,assert_bundle

def main():
    modes=('static','config','world','tokens','mock','real','pair-static','pair-config','pair-world','pair-mock','pair-real',
           'baseline-static','baseline-config','baseline-world','baseline-mock','baseline-real')
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=modes,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--appworld-root',type=Path,required=True)
    p.add_argument('--method');p.add_argument('--authorization-id');p.add_argument('--authorization-record',type=Path)
    p.add_argument('--manifest-sha256');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.mode.startswith('baseline-'):
        from .unified_baseline import (validate_unified_manifest,unified_mock_preflight,
            run_authorized_unified_baseline)
        repo_root=Path(__file__).resolve().parents[2];baseline_real=a.mode=='baseline-real'
        manifest=validate_unified_manifest(a.manifest,repo_root=repo_root,appworld_root=a.appworld_root,
            output=a.output if baseline_real else None,real=baseline_real)
        if sys.executable!=manifest['python_executable']:
            raise SystemExit(f'RUNTIME PYTHON MISMATCH: expected {manifest["python_executable"]}; got {sys.executable}')
        audit=audit_frozen_v11(a.appworld_root)
        if audit.prompt_sha256!=manifest['base_prompt_sha256']:
            raise SystemExit('BASELINE EXECUTION BLOCKED: prompt hash mismatch')
        from .runtime_config import validate_all_runtime_configs
        configs=validate_all_runtime_configs(manifest,a.appworld_root)
        if a.mode=='baseline-static':
            print(json.dumps({'status':'UNIFIED_BASELINE_STATIC_READY','methods':manifest['methods'],
              'task_ids':manifest['task_ids'],'paid_calls':0,'provider_initialized':False}));return
        if a.mode=='baseline-config':
            print(json.dumps({'status':'UNIFIED_BASELINE_CONFIG_READY','methods':{m:{
              'execution_calls':c.execution_calls,'memory_calls':c.memory_calls,
              'task_model_calls':c.task_model_calls,'max_model_calls':c.max_model_calls,
              'per_task_usd':c.per_task_usd,'overall_usd':c.overall_usd} for m,c in configs.items()},
              'paid_calls':0,'provider_initialized':False}));return
        bundle=bind_production_factories(a.appworld_root,manifest);assert_bundle(bundle)
        if a.mode=='baseline-world':
            from .world_preflight import preflight_world_initialization
            print(json.dumps(preflight_world_initialization(manifest,bundle,a.appworld_root)));return
        if a.mode=='baseline-mock':
            from .token_counting import bind_token_counters
            count=bind_token_counters(bundle.tokenizer_factory(manifest['model_id'])).count_text
            result=unified_mock_preflight(manifest,appworld_root=a.appworld_root,count_tokens=count)
            if a.output:
                a.output.mkdir(parents=True,exist_ok=False)
                (a.output/'preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            print(json.dumps(result,ensure_ascii=False));return
        if not a.authorization_id or not a.authorization_record or not a.manifest_sha256 or not a.output:
            raise SystemExit('BASELINE REAL EXECUTION BLOCKED: authorization arguments required')
        from .authorization import consume_authorization,validate_credential_environment
        from .unified_baseline_authorization import validate_unified_authorization
        validate_unified_authorization(a.manifest,manifest,a.authorization_record,a.authorization_id,
                                       a.manifest_sha256,a.appworld_root,a.output)
        from .world_preflight import preflight_world_initialization
        preflight_world_initialization(manifest,bundle,a.appworld_root)
        from .token_preflight import run_token_contract_preflight
        run_token_contract_preflight(manifest,bundle)
        validate_credential_environment(manifest)
        if a.method not in (None,'all'):
            raise SystemExit('BASELINE REAL EXECUTION BLOCKED: all three methods must run together')
        consume_authorization(a.authorization_record,a.authorization_id,a.manifest_sha256)
        run_authorized_unified_baseline(manifest,bundle,a.output,a.authorization_id,configs);return
    if a.mode.startswith('pair-'):
        from .parser_pair import (validate_pair_manifest,parser_pair_memory_preflight,
            validate_pair_authorization)
        repo_root=Path(__file__).resolve().parents[2]
        pair_real=a.mode=='pair-real'
        manifest,bindings=validate_pair_manifest(a.manifest,repo_root=repo_root,
            appworld_root=a.appworld_root,output=a.output if pair_real else None,real=pair_real)
        expected=manifest.get('python_executable')
        if expected and sys.executable!=expected:raise SystemExit(f'RUNTIME PYTHON MISMATCH: expected {expected}; got {sys.executable}')
        audit=audit_frozen_v11(a.appworld_root)
        if audit.prompt_sha256!=manifest['base_prompt_sha256']:raise SystemExit('PAIR EXECUTION BLOCKED: prompt hash mismatch')
        from .runtime_config import validate_parser_pair_runtime_configs
        configs=validate_parser_pair_runtime_configs(manifest,a.appworld_root)
        if a.mode=='pair-static':
            print(json.dumps({'status':'PAIR_STATIC_READY','manifest_authorized':False,
              'parser_ids':{m:b.parser_id for m,b in bindings.items()},'paid_calls':0}));return
        if a.mode=='pair-config':
            print(json.dumps({'status':'PAIR_CONFIG_READY','methods':{m:{'execution_calls':c.execution_calls,
              'memory_calls':c.memory_calls,'task_model_calls':c.task_model_calls,'overall_usd':c.overall_usd}
              for m,c in configs.items()},'paid_calls':0}));return
        bundle=bind_production_factories(a.appworld_root,manifest);assert_bundle(bundle)
        if a.mode=='pair-world':
            from .world_preflight import preflight_world_initialization
            print(json.dumps(preflight_world_initialization(manifest,bundle,a.appworld_root)));return
        counters=bundle.tokenizer_factory(manifest['model_id'])
        from .token_counting import bind_token_counters
        count_text=bind_token_counters(counters).count_text
        memory_preflight=parser_pair_memory_preflight(manifest,bindings,repo_root,count_text)
        if a.mode=='pair-mock':
            print(json.dumps(memory_preflight,ensure_ascii=False));return
        if not a.authorization_id or not a.authorization_record or not a.manifest_sha256 or not a.output:
            raise SystemExit('PAIR REAL EXECUTION BLOCKED: authorization arguments required')
        validate_pair_authorization(a.manifest,manifest,a.authorization_record,a.authorization_id,
                                    a.manifest_sha256,a.output)
        from .world_preflight import preflight_world_initialization
        preflight_world_initialization(manifest,bundle,a.appworld_root)
        from .authorization import validate_credential_environment,consume_authorization
        validate_credential_environment(manifest)
        consume_authorization(a.authorization_record,a.authorization_id,a.manifest_sha256)
        from .parser_pair_runtime import run_authorized_parser_pair
        run_authorized_parser_pair(manifest,bundle,a.output,a.authorization_id,configs,bindings,repo_root);return
    manifest=load_manifest(a.manifest,real=a.mode in ('config','world','tokens','real'))
    expected=manifest.get('python_executable')
    if expected and expected!='UNKNOWN' and sys.executable!=expected:
        raise SystemExit(f'RUNTIME PYTHON MISMATCH: expected {expected}; got {sys.executable}')
    audit=audit_frozen_v11(a.appworld_root)
    if a.mode=='config':
        from .runtime_config import validate_all_runtime_configs
        configs=validate_all_runtime_configs(manifest,a.appworld_root)
        print(json.dumps({'status':'CONFIG_READY','methods':{method:{
          'max_steps':cfg.max_steps,'execution_calls':cfg.execution_calls,'memory_calls':cfg.memory_calls,
          'task_model_calls':cfg.task_model_calls,'max_model_calls':cfg.max_model_calls,
          'execution_usd':cfg.execution_usd,'memory_usd':cfg.memory_usd,
          'per_task_usd':cfg.per_task_usd,'overall_usd':cfg.overall_usd}
          for method,cfg in configs.items()},'provider_initialized':False,'world_initialized':False,'paid_calls':0}));return
    if a.mode=='world':
        from .world_preflight import preflight_world_initialization
        bundle=bind_production_factories(a.appworld_root,manifest);assert_bundle(bundle)
        print(json.dumps(preflight_world_initialization(manifest,bundle,a.appworld_root)));return
    if a.mode=='tokens':
        bundle=bind_production_factories(a.appworld_root,manifest);assert_bundle(bundle)
        if 'ReasoningBank-Adapted' in manifest.get('methods',[]):
            from .reasoningbank_preflight import run_reasoningbank_preflight
            print(json.dumps(run_reasoningbank_preflight(manifest,bundle,a.appworld_root)));return
        from .token_preflight import run_token_contract_preflight
        print(json.dumps(run_token_contract_preflight(manifest,bundle)));return
    if a.mode=='static':
        print(json.dumps({'status':'STATIC_READY','prompt_sha256':audit.prompt_sha256,'checks':audit.checks,
                          'real_authorized':manifest.get('real_execution_authorized',False)}));return
    if a.mode=='mock':
        if 'ReasoningBank-Adapted' in manifest.get('methods',[]):
            from .reasoningbank_preflight import run_reasoningbank_preflight
            bundle=bind_production_factories(a.appworld_root,manifest);assert_bundle(bundle)
            result=run_reasoningbank_preflight(manifest,bundle,a.appworld_root)
            print(json.dumps(result,ensure_ascii=False));return
        from .production_preflight import run_preflight
        from litellm import token_counter
        count=lambda text: token_counter(model=manifest['model_id'],messages=[{'role':'user','content':text}])
        original_socket=socket.socket
        socket.socket=lambda *x,**y: (_ for _ in ()).throw(RuntimeError('network forbidden in mock'))
        try:
            result=run_preflight(a.appworld_root,methods=[a.method] if a.method else None,count_tokens=count,
                                 python_executable=sys.executable)
        finally:socket.socket=original_socket
        if a.output:
            a.output.mkdir(parents=True,exist_ok=False)
            (a.output/'preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False));return
    if not a.authorization_id or not a.authorization_record or not a.manifest_sha256 or not manifest.get('real_execution_authorized'):
        raise SystemExit('REAL EXECUTION BLOCKED: separate authorization and frozen manifest required')
    if not a.output:raise SystemExit('REAL EXECUTION BLOCKED: --output is required')
    from .authorization import validate_authorization,consume_authorization,validate_credential_environment
    validate_authorization(a.manifest,manifest,a.authorization_record,a.authorization_id,
                           a.manifest_sha256,a.appworld_root,a.output)
    if audit.prompt_sha256!=manifest['base_prompt_sha256']:
        raise SystemExit('REAL EXECUTION BLOCKED: prompt hash mismatch')
    from .runtime_config import validate_all_runtime_configs
    runtime_configs=validate_all_runtime_configs(manifest,a.appworld_root)
    bundle=bind_production_factories(a.appworld_root,manifest);assert_bundle(bundle)
    from .world_preflight import preflight_world_initialization
    preflight_world_initialization(manifest,bundle,a.appworld_root)
    if 'ReasoningBank-Adapted' in manifest.get('methods',[]):
        from .reasoningbank_preflight import run_reasoningbank_preflight
        rb_preflight=run_reasoningbank_preflight(manifest,bundle,a.appworld_root)
        if rb_preflight.get('status')!='READY_TO_REQUEST_AUTHORIZATION':
            raise SystemExit('REAL EXECUTION BLOCKED: ReasoningBank production dependency preflight failed')
    else:
        from .token_preflight import run_token_contract_preflight
        run_token_contract_preflight(manifest,bundle)
    validate_credential_environment(manifest)
    if a.method not in (None,'all'):
        raise SystemExit('REAL EXECUTION BLOCKED: all frozen methods must run in one controller for the global cap')
    consume_authorization(a.authorization_record,a.authorization_id,a.manifest_sha256)
    if 'ReasoningBank-Adapted' in manifest.get('methods',[]):
        from .six_method_runtime import run_authorized_six_method_pilot
        run_authorized_six_method_pilot(manifest,bundle,a.output,a.authorization_id,runtime_configs)
    else:
        from .production_runtime import run_authorized_smoke
        run_authorized_smoke(manifest,bundle,a.output,a.authorization_id,runtime_configs)

if __name__=='__main__':main()
