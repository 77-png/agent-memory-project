"""Single-attempt, explicitly authorized exposed-development comparison."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

from csem.schema import require
from reports.m17_d_pace_final_acceptance import recorded

HERE = Path(__file__).parent
OUTPUT = Path("artifacts/m17_d_pace_dev32_attempt_v1")
APPROVAL = Path("artifacts/m17_d_pace_dev32_approval_v1.json")
ARMS = (("Original CSEM","CSEM Full",None),("Trajectory",recorded.TRAJECTORY,None),
        ("PACE-Static","CSEM Full",False),("PACE-Lite","CSEM Full",True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("preflight","authorize","real"))
    p.add_argument("--sha256",required=True)
    args=p.parse_args()
    cli=recorded.cli
    manifest=HERE/"manifest.json"
    require(cli.sha(manifest)==args.sha256,"Manifest hash drift")
    contract=cli.read(manifest)
    require(contract["status"]=="READY_TO_REQUEST_AUTHORIZATION" and
            sys.executable==contract["python"],"Contract or interpreter mismatch")
    require(not OUTPUT.exists() and not Path(str(APPROVAL)+".consumed.json").exists(),"Attempt already used")
    for path,sha in contract["bindings"].items():
        require(cli.sha(path)==sha,"Source or evidence drift: "+path)
    plan=cli.read(contract["parent"])
    from importlib.metadata import version
    require(all(version(name)==expected for name,expected in plan["packages"].items()) and
            cli.native_bindings()==cli.read(cli.read(cli.ANCHOR)["boundary_evidence"])["native_bindings"] and
            cli.prompt_sha256()==plan["prompt_sha256"],"Native or Actor runtime drift")
    tasks=recorded.qualify(plan)
    require([vars(t) for t in tasks]==contract["tasks"],"Development cohort drift")
    limits=dict(max_steps=64,calls_per_task=64,calls_per_method=512,calls_experiment=512,
                usd_per_task=.05,usd_per_method=.40,usd_experiment=.40,max_output_tokens=512)
    require(contract["limits"]==limits,"Limits drift")
    phrase=f"APPROVE M17-D PACE DEV32 {args.sha256} USD 1.60 ONE ATTEMPT NO RETRY"
    identity=dict(authorization_id="m17-d-"+args.sha256,manifest_sha256=args.sha256,budget_usd=1.60,output=OUTPUT.as_posix())
    if args.mode=="preflight":
        print("PREFLIGHT_PASS 8 EXPOSED DEVELOPMENT TASKS",flush=True)
        return
    if args.mode=="authorize":
        require(sys.stdin.isatty() and input(phrase+"\nApproval> ")==phrase,"Approval mismatch")
        with APPROVAL.open("x",encoding="utf8") as f:
            json.dump(identity,f);f.flush();os.fsync(f.fileno())
        print("APPROVAL_CREATED",flush=True)
        return
    require(cli.read(APPROVAL)==identity,"Approval mismatch")
    from litellm import token_counter
    count=lambda text:token_counter(model=plan["model_id"],messages=[{"role":"user","content":text}])
    transport=cli.openai_transport_factory(plan)
    cli.consume(APPROVAL,identity["authorization_id"],args.sha256)
    out=cli._exclusive_directory(OUTPUT)
    cli._append(out/"audit.jsonl",dict(event="authorization_consumed",identity=identity))
    completed=0
    try:
        for label,method,dynamic in ARMS:
            folder=cli._exclusive_directory(out/label)
            worlds=recorded.frozen.DevelopmentWorlds(plan["cache"],64,plan["cache_revision"],tasks)
            def traced(**request):
                from csem.schema import digest
                prompt=request["messages"][0]["content"]
                block=prompt.split("entities):\n",1)[1].split("\n\nAvailable actions:",1)[0]
                tokens=count(block) if block!="(empty)" else 0
                require(tokens<=4000,"Memory token budget exceeded before send")
                cli._append(folder/"sent.jsonl",dict(prompt_hash=digest(prompt),memory=block,memory_tokens=tokens))
                return transport(**request)
            context=recorded.with_runner(dynamic,folder) if dynamic is not None else nullcontext()
            with context,recorded.actor_diagnostics(folder):
                rows=recorded.run_arm(plan,method,tasks,worlds,folder,traced,count,None,
                                      limit_overrides=limits,length_policy=recorded.length_proof)
            require(len(rows)==8 and all(w.closed for w in worlds.sessions),"Incomplete arm")
            completed+=len(rows)
        cli._append(out/"audit.jsonl",dict(event="completed",attempts=completed))
    except BaseException as error:
        cli._append(out/"audit.jsonl",dict(event="stopped_no_retry",error=type(error).__name__,completed_arms_attempts=completed))
        raise


if __name__=="__main__":
    main()
