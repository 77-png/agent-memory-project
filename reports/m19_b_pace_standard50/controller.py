"""One-arm-at-a-time M19-B contracts using the accepted M17-D PACE runner."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

from csem.schema import require
from reports.m17_d_pace_final_acceptance import recorded

HERE = Path(__file__).parent
CAPACITY = 8 * 1024 * 1024
ARMS = {
    "lite": ("lite_manifest.json", True),
    "static": ("static_manifest.json", False),
}


def verify_lite_completion(cli, lite):
    output = Path(lite["output"])
    approval = Path(lite["authorization_path"])
    require(Path(str(approval) + ".consumed.json").is_file(), "PACE-Lite authorization was not consumed")
    results = recorded.read_jsonl(output / "results.jsonl")
    audits = recorded.read_jsonl(output / "audit.jsonl")
    task_ids = [row["task_id"] for row in cli.read(lite["parent_manifest"])["tasks"]]
    require(len(results) == 50 and [row["task_id"] for row in results] == task_ids,
            "PACE-Lite did not complete the frozen ordered 50 tasks")
    require(any(row.get("event") == "completed" and row.get("worlds") == 50 for row in audits)
            and any(row.get("event") == "m19_arm_completed" and row.get("attempts") == 50
                    for row in audits), "PACE-Lite completion marker missing")


def check_attempt_state(cli, mode, output, approval, identity):
    require(not output.exists() and not Path(str(approval) + ".consumed.json").exists(),
            "Attempt already used")
    if mode == "authorize":
        require(not approval.exists(), "Authorization already exists")
    elif mode == "real":
        require(approval.is_file() and cli.read(approval) == identity, "Authorization mismatch")
    elif approval.exists():
        require(approval.is_file() and cli.read(approval) == identity, "Authorization mismatch")


def load_contract(arm, sha256, mode):
    cli = recorded.cli
    manifest = HERE / ARMS[arm][0]
    require(cli.sha(manifest) == sha256, "Manifest hash drift")
    contract = cli.read(manifest)
    require(contract["schema"] == "m19-b-pace-standard50-v1"
            and contract["status"] in {"READY_TO_REQUEST_AUTHORIZATION", "READY_AFTER_LITE_COMPLETION"},
            "Contract not ready")
    require(contract["arm"] == ("PACE-Lite" if arm == "lite" else "PACE-Static")
            and contract["dynamic_retrieval"] is ARMS[arm][1], "Arm mismatch")
    for path, digest in contract["source_hashes"].items():
        require(cli.sha(path) == digest, "Frozen source drift: " + path)

    pace_manifest = cli.read(contract["pace_acceptance_manifest"])
    require(cli.sha(contract["pace_acceptance_manifest"]) ==
            contract["source_hashes"]["reports/m17_d_pace_final_acceptance/manifest.json"],
            "M17-D manifest drift")
    for path, digest in pace_manifest["bindings"].items():
        require(cli.sha(path) == digest, "M17-D frozen binding drift: " + path)

    plan = cli.read(contract["parent_manifest"])
    anchor = cli.read(cli.ANCHOR)
    m16 = cli.read(contract["m16_manifest"])
    selected = cli.read(plan["selection"])
    require(plan["tasks"] == anchor["tasks"] and len(plan["tasks"]) == 50
            and [row["task_id"] for row in plan["tasks"]] == selected["task_order"]
            and cli.sha(plan["selection"]) == contract["task_order_sha256"]
            and m16["parent_manifest"] == contract["parent_manifest"]
            and m16["task_order_sha256"] == contract["task_order_sha256"],
            "M16 Standard50 task identity or order drift")
    require(plan["python"] == contract["python"] and sys.executable == contract["python"]
            and cli.prompt_sha256() == plan["prompt_sha256"]
            and all(version(name) == expected for name, expected in plan["packages"].items())
            and cli.native_bindings() == cli.read(anchor["boundary_evidence"])["native_bindings"],
            "Target runtime, Actor, or Native binding drift")

    limits = plan["limits"]
    require(limits["max_steps"] == 64 and limits["calls_per_task"] == 64
            and limits["max_output_tokens"] == 512 and limits["usd_per_task"] == 0.05
            and limits["usd_per_method"] == 2.5 and limits["calls_per_method"] == 3200
            and plan["memory_injection_tokens"] == 4000 and plan["automatic_retries"] is False,
            "Actor protocol drift")
    actor = contract["actor"]
    memory = contract["memory"]
    require(actor == dict(per_task_usd=0.05, per_arm_usd=2.5, output_tokens=512,
                          calls_per_task=64, steps_per_task=64, calls_per_arm=3200)
            and memory == dict(injection_tokens=4000, serialized_bytes_per_partition=CAPACITY,
                               independent_empty_bank=True, paid_memory_calls=0)
            and contract["attempts"] == 50 and contract["automatic_retries"] is False,
            "M19 resource contract drift")
    tasks = tuple(cli.FormalTaskSpec(**task) for task in plan["tasks"])
    require([task.task_id for task in tasks] == selected["task_order"], "Task specification order drift")
    worlds = cli.Standard50NativeFactory(plan["cache"], 64, plan["cache_revision"], tasks)
    for task in tasks:
        worlds.resolve_task_files(task)

    output = Path(contract["output"])
    approval = Path(contract["authorization_path"])
    identity = dict(authorization_id="m19-b-" + arm + "-" + sha256,
                    manifest_sha256=sha256, budget_usd=2.50, output=output.as_posix())
    if arm == "lite":
        legacy = Path("artifacts/m19_b_pace_lite_standard50_approval_v1.json.consumed.json")
        require(not legacy.exists(), "Original PACE-Lite authorization already consumed")
    check_attempt_state(cli, mode, output, approval, identity)
    if arm == "static":
        verify_lite_completion(cli, cli.read(HERE / "lite_manifest.json"))
    return cli, manifest, contract, plan, tasks, worlds, output, approval


def with_pace_runner(dynamic, output):
    def factory(**kwargs):
        runner = recorded.PaceRunner(
            dynamic=dynamic,
            emit=lambda **row: recorded.cli._append(output / "routing.jsonl", row),
            **kwargs,
        )
        require(runner.count_tokens is not None, "PACE token counter missing")
        require(set(runner.partitions) == {"alf_state_transform", "alf_placement"},
                "Unexpected PACE partition layout")
        for partition in runner.partitions.values():
            bank = partition.adapter
            require(not bank.rows, "PACE Bank must start empty")
            bank.capacity = CAPACITY
            require(bank.capacity == CAPACITY, "PACE partition capacity mismatch")
        return runner
    return factory


def execute(contract, plan, tasks, worlds, output, dynamic):
    cli = recorded.cli
    from litellm import token_counter

    count = lambda text: token_counter(model=plan["model_id"], messages=[{"role": "user", "content": text}])
    transport = cli.openai_transport_factory(plan)

    def traced(**request):
        prompt = request["messages"][0]["content"]
        require("entities):\n" in prompt and "\n\nAvailable actions:" in prompt,
                "Could not locate PACE memory slot")
        memory = prompt.split("entities):\n", 1)[1].split("\n\nAvailable actions:", 1)[0]
        tokens = count(memory) if memory else 0
        require(tokens <= 4000, "PACE memory injection exceeds 4,000 tokens")
        cli._append(output / "sent.jsonl", dict(memory=memory, memory_tokens=tokens))
        return transport(**request)

    factory = with_pace_runner(dynamic, output)
    try:
        from unittest.mock import patch
        with patch.object(cli, "ALFWorldProductionRunner", factory), recorded.actor_diagnostics(output):
            rows = recorded.run_arm(plan, "CSEM Full", tasks, worlds, output, traced, count, None,
                                    limit_overrides=dict(
                                        max_steps=64,
                                        calls_per_task=64,
                                        calls_per_method=3200,
                                        calls_experiment=3200,
                                        usd_per_task=0.05,
                                        usd_per_method=2.5,
                                        usd_experiment=2.5,
                                        max_output_tokens=512,
                                    ),
                                    capacity=CAPACITY,
                                    length_policy=recorded.length_proof)
        task_ids = [task.task_id for task in tasks]
        require(len(rows) == 50 and [row["task_id"] for row in rows] == task_ids
                and len(worlds.sessions) == 50 and all(world.closed for world in worlds.sessions),
                "Incomplete PACE arm or Native lifecycle failure")
        cli._append(output / "audit.jsonl", dict(event="m19_arm_completed", attempts=50,
                                                  arm=contract["arm"]))
    except BaseException as error:
        cli._append(output / "audit.jsonl", dict(event="stopped_no_retry",
                                                  error=type(error).__name__))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=tuple(ARMS))
    parser.add_argument("mode", choices=("preflight", "authorize", "real"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    cli, manifest, contract, plan, tasks, worlds, output, approval = load_contract(args.arm, args.sha256, args.mode)
    identity = dict(authorization_id="m19-b-" + args.arm + "-" + args.sha256,
                    manifest_sha256=args.sha256, budget_usd=2.50, output=output.as_posix())
    phrase = (f"APPROVE M19-B PACE-{args.arm.upper()} STANDARD50 {args.sha256} "
              "USD 2.50 50 TASKS ONE ATTEMPT NO RETRY")
    if args.mode == "preflight":
        print("PREFLIGHT_PASS", contract["arm"], "50 EXPOSED STANDARD50 TASKS", flush=True)
        return
    if args.mode == "authorize":
        require(sys.stdin.isatty() and input(phrase + "\nApproval> ") == phrase,
                "Approval mismatch")
        with approval.open("x", encoding="utf8") as stream:
            json.dump(identity, stream)
            stream.flush()
            os.fsync(stream.fileno())
        print("APPROVAL_CREATED", flush=True)
        return
    require(cli.read(approval) == identity, "Authorization mismatch")
    cli.consume(approval, identity["authorization_id"], args.sha256)
    os.umask(0o077)
    output = cli._exclusive_directory(output)
    cli._append(output / "audit.jsonl", dict(event="authorization_consumed", identity=identity))
    execute(contract, plan, tasks, worlds, output, contract["dynamic_retrieval"])


if __name__ == "__main__":
    main()
