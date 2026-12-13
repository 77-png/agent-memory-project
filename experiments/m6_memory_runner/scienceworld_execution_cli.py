"""Authorization-gated ScienceWorld Production entry; no automatic retry."""
from __future__ import annotations
import argparse,json,os,sys,importlib.metadata,subprocess
from pathlib import Path
from csem.schema import require
from csem.scienceworld_benchmark import ScienceWorldBenchmarkAdapter
from csem.scienceworld_memory import ScienceWorldBasicStrategyMemory,ScienceWorldCSEMMemory,ScienceWorldNoMemory
from .alfworld_production_runner import HardBudget,RunnerLimits
from .scienceworld_authorization import validate_and_consume,validate_pre_authorization,sha256
from .scienceworld_deepseek import ScienceWorldDeepSeekProvider
from .scienceworld_native_binding import NativeScienceWorldFactory
from .scienceworld_production_runner import (
    ScienceWorldProductionRunner, sanitized_exception_message,
)

def _append(path,value):
    with Path(path).open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(value,ensure_ascii=False,sort_keys=True)+"\n");stream.flush();os.fsync(stream.fileno())
def _claim(path):path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.mkdir(exist_ok=False);return path
def _transport(manifest, *, api_key=None, http_client=None):
    api_key = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY")
    require(bool(api_key),"DEEPSEEK_API_KEY missing")
    from openai import OpenAI
    client_options={"api_key":api_key,"base_url":manifest["api_base_url"],"max_retries":0}
    if http_client is not None:
        client_options["http_client"]=http_client
    client=OpenAI(**client_options)
    return lambda **kwargs:client.chat.completions.create(**kwargs).model_dump()
def _memory(method,count_tokens,memory_tokens):
    cls={"No Memory":ScienceWorldNoMemory,"Basic Strategy Memory":ScienceWorldBasicStrategyMemory,
         "CSEM Full":ScienceWorldCSEMMemory}[method]
    return cls() if method=="No Memory" else cls(count_tokens,memory_tokens)

def _verify_two_task_environment(source):
    identity=source.get('environment_identity') or {}
    path=Path(identity.get('path',''))
    require(path.is_file() and sha256(path)==identity.get('sha256'),'Environment identity mismatch')
    expected=json.loads(path.read_text(encoding='utf8'))
    require(sys.executable==expected['python_executable'] and sys.version==expected['python_version'],'Python environment drift')
    java=subprocess.run(['java','-version'],capture_output=True,text=True,check=True)
    require(java.stderr.strip()==expected['java_version'],'Java environment drift')
    jar=Path(expected['jar_path'])
    require(jar.is_file() and sha256(jar)==expected['jar_sha256'],'ScienceWorld jar drift')
    freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,check=True).stdout
    import hashlib
    require(hashlib.sha256(freeze).hexdigest()==expected['pip_freeze_sha256'],'Installed dependency drift')
    require(expected['pip_freeze_sha256']==source['environment_lock']['sha256'],'Environment lock/identity mismatch')
    if source.get('bounded_runtime_inventory'):
        import importlib,platform,shutil
        binding=source['bounded_runtime_inventory'];inventory_path=Path(binding['path'])
        require(sha256(inventory_path)==binding['sha256'],'Runtime inventory mismatch')
        inventory=json.loads(inventory_path.read_text(encoding='utf8'))
        require(str(Path(sys.executable).resolve())==inventory['python_resolved'] and sha256(Path(sys.executable).resolve())==inventory['python_binary_sha256'],'Python binary drift')
        java_path=Path(shutil.which('java')).resolve()
        require(str(java_path)==inventory['java_path'] and sha256(java_path)==inventory['java_binary_sha256'],'Java binary drift')
        require(platform.release()==inventory['kernel'] and Path('/etc/os-release').read_text(encoding='utf8')==inventory['os_release'],'WSL environment drift')
        for name,info in inventory['modules'].items():
            module=importlib.import_module(name);module_path=Path(module.__file__).resolve()
            require(str(module_path)==info['path'] and sha256(module_path)==info['sha256'] and importlib.metadata.version(name)==info['version'],'Runtime module drift: '+name)
    return expected

def execute_authorized(args,provider_factory=_transport,native_factory=NativeScienceWorldFactory,
                       token_counter_factory=None):
    # Do not spend a one-use grant on missing credentials, a stale contract or
    # an already occupied output. The authorization primitive performs the
    # authoritative checks again immediately before its atomic consumption.
    require(sha256(args.manifest)==args.manifest_sha256,'Authorized Manifest mismatch')
    preview=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    binding=preview.get('authorization') or {}
    require(binding.get('authorization_id')==args.authorization_id,'Manifest ID mismatch')
    source=validate_pre_authorization(binding['source_manifest_path'],binding['source_manifest_sha256'])
    if source.get('schema_version')=='scienceworld-conductivity-two-task-v1':_verify_two_task_environment(source)
    require(not Path(source['result_directory']).exists(),'Output directory occupied')
    require(bool(os.environ.get('DEEPSEEK_API_KEY')),'DEEPSEEK_API_KEY missing')
    if token_counter_factory is None:
        from litellm import token_counter
        count_tokens=lambda text:token_counter(model=source['model_id'],messages=[{'role':'user','content':text}])
    else:count_tokens=token_counter_factory(source)
    require(callable(count_tokens),'Token counter unavailable')
    limits=RunnerLimits(**source['limits'])
    worlds=native_factory(limits.max_steps)
    require(callable(worlds),'Native World factory unavailable')
    manifest,marker=validate_and_consume(args.manifest,args.authorization_record,args.manifest_sha256,args.authorization_id)
    output=_claim(manifest["result_directory"])
    _append(output/"execution_audit.jsonl",{"event":"authorization_consumed","marker":str(marker)})
    versions={}
    for package in ('scienceworld','py4j','openai','litellm'):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    _append(output/'execution_audit.jsonl',{'event':'runtime_attestation','source_hashes':{p:sha256(p) for p in source['source_hashes']},
        'source_manifest_sha256':binding['source_manifest_sha256'],'prompt_sha256':source['prompt_sha256'],
        'python_executable':sys.executable,'python_version':sys.version,'package_versions':versions})
    # Provider construction is impossible before authorization validation,
    # consumption and atomic output claim.
    provider=ScienceWorldDeepSeekProvider(provider_factory(manifest))
    budget=HardBudget(limits)
    budget.settlement_sink=lambda row:_append(output/"usage_settlements.jsonl",row)
    budget.usage_observation_sink=lambda row:_append(output/"provider_usage.jsonl",row)
    try:
        for method in manifest["methods"]:
            memory=_memory(method,count_tokens,manifest["memory_injection_tokens"])
            _append(output/'memory_journal.jsonl',{'event':'initial_memory','method':method,'snapshot':memory.snapshot()})
            adapter=lambda:ScienceWorldBenchmarkAdapter(worlds,seed=manifest["seed"])
            runner=ScienceWorldProductionRunner(method=method,adapter_factory=adapter,provider=provider,
                memory=memory,budget=budget,max_steps=limits.max_steps,count_tokens=count_tokens,
                model_id=manifest["model_id"],max_output_tokens=limits.max_output_tokens,
                journal=lambda event:_append(output/"step_journal.jsonl",event))
            for task in manifest["tasks"]:
                row=runner.run_task(task);_append(output/"results.jsonl",row)
                _append(output/'memory_journal.jsonl',{'event':'after_task','method':method,'task_id':task['task_id'],
                    'memory':row['memory'],'snapshot':row['snapshot']})
                _append(output/"world_lifecycle.jsonl",{"task_id":task["task_id"],"method":method,
                    "status":row["status"],"native_moves":row.get("native_moves"),
                    "close_succeeded":row["world_close"],
                    "close_failure_reason":row.get("close_failure_reason")})
                if row.get("halt_experiment"):
                    raise RuntimeError("ScienceWorld stopped after Provider/accounting failure")
    except BaseException as error:
        try:_append(output/"execution_audit.jsonl",{"event":"failed_no_retry","error_type":type(error).__name__,
            "sanitized_exception_message":sanitized_exception_message(error)})
        except BaseException:pass
        raise
    _append(output/"execution_audit.jsonl",{"event":"completed"});return output

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("validate-only","real"),required=True)
    p.add_argument("--manifest",required=True);p.add_argument("--manifest-sha256",required=True)
    p.add_argument("--authorization-record");p.add_argument("--authorization-id");a=p.parse_args(argv)
    if a.mode=="validate-only":
        validate_pre_authorization(a.manifest,a.manifest_sha256)
        print(json.dumps({"status":"PASS","provider_constructed":False,"authorization_consumed":False}));return 0
    require(a.authorization_record and a.authorization_id,"Real mode requires authorization")
    execute_authorized(a);return 0
if __name__=="__main__":raise SystemExit(main())
