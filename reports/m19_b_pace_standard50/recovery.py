"""Independent Lite Standard50 attempt with a placement-only runner adapter."""
import argparse
from decimal import Decimal
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from csem.alfworld_contract import parse_placement_public
from csem.schema import require
from reports.m17_c_pace_native_runner import runner as prior
from reports.m17_d_pace_final_acceptance import runner as pace
from reports.m19_b_pace_standard50 import controller as base

HERE = Path(__file__).parent
FrozenBank = pace.PaceBank


class PlacementCompatibleBank(FrozenBank):
    def update(self, trajectory):
        goal = trajectory.view.get(trajectory.task_source_id).content
        if prior.contract(goal) is not None or parse_placement_public(goal).issues:
            return super().update(trajectory)
        before = self.snapshot()
        try:
            result = prior.PaceBank.update(self, trajectory)
            if result["added"]:
                require(all(unit["kind"] == "Local Segment" for unit in self.rows[-1]["units"]),
                        "Unexpected placement memory granularity")
            return result
        except Exception:
            self.restore(before)
            raise


def audit_previous(cli, contract, old, plan):
    output = Path(old["output"])
    read = base.recorded.read_jsonl
    results = read(output / "results.jsonl")
    settlements = read(output / "usage_settlement.jsonl")
    diagnostics = read(output / "actor_diagnostics.jsonl")
    sent = read(output / "sent.jsonl")
    worlds = read(output / "world_lifecycle.jsonl")
    audit = read(output / "audit.jsonl")
    prior = contract["previous_attempt"]
    require(len(results) == 5 and [r["task_id"] for r in results] ==
            [t["task_id"] for t in plan["tasks"][:5]]
            and results[-1]["failure_reason"] == "system_integrity_failure:KeyError"
            and results[-1]["provenance"]["memory_rollback_verified"]
            and not results[-1]["provenance"]["memory_rollback_failure"]
            and not results[-1]["provenance"]["cost_state_may_be_incomplete"]
            and any(row.get("event") == "stopped_no_retry" for row in audit),
            "Previous failure or rollback evidence mismatch")
    require(len(worlds) == 5 and all(w and w[-1]["event"] == "close_succeeded" for w in worlds),
            "Previous World closure evidence mismatch")
    responses = [row for row in diagnostics if row.get("raw_response")]
    ids = [row["request_id"] for row in settlements]
    require(len(sent) == len(responses) == len(settlements) == 49
            and len(set(ids)) == 49
            and {row.get("settlement_request_id") for row in responses} == set(ids)
            and all(row["status"] == "settled" and all(row["checks"].values()) for row in settlements)
            and abs(sum((Decimal(str(row["actual_usd"])) for row in settlements), Decimal(0))
                    - Decimal(str(prior["modeled_usd"]))) < Decimal("0.000000000001"),
            "Previous usage settlement evidence mismatch")
    old_sha = cli.sha(contract["original_manifest"])
    approval = cli.read(old["authorization_path"])
    consumed = cli.read(old["authorization_path"] + ".consumed.json")
    require(approval["manifest_sha256"] == consumed["manifest_sha256"] == old_sha
            and approval["authorization_id"] == consumed["authorization_id"]
            and consumed["state"] == "CONSUMED_FOR_SINGLE_ATTEMPT",
            "Previous authorization evidence mismatch")


def validate(sha, mode):
    cli = base.recorded.cli
    manifest = HERE / "recovery_manifest.json"
    require(cli.sha(manifest) == sha, "Recovery manifest hash drift")
    contract = cli.read(manifest)
    require(contract["schema"] == "m19-b-lite-independent-recovery-v1"
            and contract["status"] == "READY_TO_REQUEST_AUTHORIZATION"
            and contract["arm"] == "PACE-Lite"
            and contract["new_attempt_budget_usd"] == 2.5
            and contract["previous_attempt"]["unknown_cost"] is False,
            "Recovery contract mismatch")
    for path, digest in contract["bindings"].items():
        require(cli.sha(path) == digest, "Recovery source or evidence drift: " + path)
    old = cli.read(contract["original_manifest"])
    for path, digest in old["source_hashes"].items():
        require(cli.sha(path) == digest, "Original source drift: " + path)
    frozen = cli.read(old["pace_acceptance_manifest"])
    for path, digest in frozen["bindings"].items():
        require(cli.sha(path) == digest, "M17-D frozen binding drift: " + path)
    require(old["arm"] == "PACE-Lite" and old["dynamic_retrieval"] is True
            and old["attempts"] == 50 and old["automatic_retries"] is False
            and old["actor"] == dict(per_task_usd=0.05, per_arm_usd=2.5, output_tokens=512,
                                     calls_per_task=64, steps_per_task=64, calls_per_arm=3200)
            and old["memory"] == dict(injection_tokens=4000, serialized_bytes_per_partition=base.CAPACITY,
                                      independent_empty_bank=True, paid_memory_calls=0),
            "Original Lite resource contract drift")
    plan = cli.read(old["parent_manifest"])
    anchor = cli.read(cli.ANCHOR)
    m16 = cli.read(old["m16_manifest"])
    selection = cli.read(plan["selection"])
    require(len(plan["tasks"]) == 50 and plan["tasks"] == anchor["tasks"]
            and [task["task_id"] for task in plan["tasks"]] == selection["task_order"]
            and cli.sha(plan["selection"]) == m16["task_order_sha256"] == old["task_order_sha256"]
            and plan["memory_injection_tokens"] == 4000 and plan["automatic_retries"] is False,
            "Standard50 order or resource drift")
    audit_previous(cli, contract, old, plan)
    require(sys.executable == plan["python"] == old["python"]
            and all(version(name) == expected for name, expected in plan["packages"].items())
            and cli.prompt_sha256() == plan["prompt_sha256"]
            and cli.native_bindings() == cli.read(anchor["boundary_evidence"])["native_bindings"],
            "Target runtime drift")
    tasks = tuple(cli.FormalTaskSpec(**task) for task in plan["tasks"])
    worlds = cli.Standard50NativeFactory(plan["cache"], 64, plan["cache_revision"], tasks)
    for task in tasks:
        worlds.resolve_task_files(task)
    output = Path(contract["output"])
    approval = Path(contract["authorization_path"])
    require(output != Path(old["output"]) and approval != Path(old["authorization_path"]),
            "Recovery must use independent paths")
    identity = dict(authorization_id="m19-b-lite-recovery-" + sha, manifest_sha256=sha,
                    budget_usd=2.50, output=output.as_posix())
    base.check_attempt_state(cli, mode, output, approval, identity)
    return cli, contract, plan, tasks, worlds, output, approval, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "authorize", "real"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    cli, contract, plan, tasks, worlds, output, approval, identity = validate(args.sha256, args.mode)
    phrase = (f"APPROVE M19-B PACE-LITE INDEPENDENT RECOVERY {args.sha256} "
              "USD 2.50 50 TASKS ONE ATTEMPT NO RETRY")
    if args.mode == "preflight":
        print("PREFLIGHT_PASS INDEPENDENT LITE 50", flush=True)
        return
    if args.mode == "authorize":
        require(sys.stdin.isatty() and input(phrase + "\nApproval> ") == phrase, "Approval mismatch")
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
    with patch.object(pace, "PaceBank", PlacementCompatibleBank):
        base.execute(contract, plan, tasks, worlds, output, True)


if __name__ == "__main__":
    main()
