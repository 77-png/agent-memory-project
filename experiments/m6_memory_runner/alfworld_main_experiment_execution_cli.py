"""Authorization-gated 30-task x three-method ALFWorld Main Experiment."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from csem.schema import require
from .alfworld_authorization import consume
from .alfworld_basic_strategy_runner import ALFWorldBasicStrategyRunner
from .alfworld_deepseek import DeepSeekActorProvider
from .alfworld_execution_cli import _append, _exclusive_directory, openai_transport_factory
from .alfworld_main_experiment_authorization import validate_authorization
from .alfworld_main_experiment_runner import MAIN_METHODS, validate_main_plan_before_provider
from .alfworld_native_binding import NativeALFWorldFactory
from .alfworld_production_runner import (ALFWorldEvaluationBinding, ALFWorldProductionRunner,
    HardBudget, RunnerLimits, TaskAccessPolicy)


def execute_authorized(args,provider_factory=openai_transport_factory):
    policy=TaskAccessPolicy(args.held_out_manifest,args.exposure_ledger)
    manifest,_=validate_authorization(args.manifest,args.authorization_record,
        args.manifest_sha256,args.authorization_id,policy)
    source=json.loads(Path(manifest["authorization"]["source_manifest_path"]).read_text())
    tasks=validate_main_plan_before_provider(source,policy)
    marker=consume(args.authorization_record,args.authorization_id,args.manifest_sha256)
    output=_exclusive_directory(manifest["result_directory"])
    _append(output/"execution_audit.jsonl",{"event":"authorization_consumed","marker":str(marker),
                                            "authorization_id":args.authorization_id})
    provider=DeepSeekActorProvider(provider_factory(manifest));limits=RunnerLimits(**manifest["limits"])
    budget=HardBudget(limits);worlds=NativeALFWorldFactory(args.cache_root,limits.max_steps,manifest["cache_revision"])
    try:
        for method in MAIN_METHODS:
            cls=ALFWorldBasicStrategyRunner if method=="Basic Strategy Memory" else ALFWorldProductionRunner
            runner=cls(method=method,seed=manifest["seed"],world_factory=worlds,provider=provider,
                evaluator_binding=ALFWorldEvaluationBinding(simulated=False),task_policy=policy,budget=budget,
                count_tokens=args.count_tokens,model_id=manifest["model_id"],max_steps=limits.max_steps,
                max_output_tokens=limits.max_output_tokens,memory_tokens=manifest["memory_injection_tokens"])
            for task in tasks:
                result=runner.run_task(task)
                _append(output/"results.jsonl",result.to_dict())
                _append(output/"world_lifecycle.jsonl",worlds.sessions[-1].lifecycle)
    except BaseException as error:
        try:_append(output/"execution_audit.jsonl",{"event":"failed_no_retry",
            "error_type":type(error).__name__,"error":str(error),"cost_state_may_be_incomplete":True})
        except BaseException:pass
        raise
    _append(output/"execution_audit.jsonl",{"event":"completed","worlds":len(worlds.sessions),
                                             "all_worlds_closed":all(x.closed for x in worlds.sessions)})
    return output


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--mode",choices=("validate-only","real"),required=True)
    p.add_argument("--manifest",required=True);p.add_argument("--manifest-sha256");p.add_argument("--authorization-id")
    p.add_argument("--authorization-record");p.add_argument("--held-out-manifest",default="configs/alfworld_held_out_freeze_v1.json")
    p.add_argument("--exposure-ledger",default="artifacts/alfworld_phase2c_a_20261121/exposure_ledger.json")
    p.add_argument("--cache-root",default="/home/angel/.cache/alfworld/json_2.1.1");a=p.parse_args(argv)
    policy=TaskAccessPolicy(a.held_out_manifest,a.exposure_ledger)
    if a.mode=="validate-only":
        validate_main_plan_before_provider(json.loads(Path(a.manifest).read_text()),policy)
        print(json.dumps({"status":"PASS","provider_constructed":False,"authorization_consumed":False}));return 0
    require(all((a.manifest_sha256,a.authorization_id,a.authorization_record)),"Real mode authorization incomplete")
    from litellm import token_counter
    a.count_tokens=lambda text:token_counter(model="deepseek-flash",messages=[{"role":"user","content":text}])
    execute_authorized(a);return 0


if __name__=="__main__":raise SystemExit(main())
