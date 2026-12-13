"""Single-attempt ALFWorld development pilot, gated by a human approval file."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

from baselines.reasoningbank.local_embedding import TransformersBGEBackend
from csem.schema import require
from .alfworld_deepseek import DeepSeekActorProvider
from .alfworld_execution_cli import _append, _exclusive_directory, openai_transport_factory
from .alfworld_native_binding import NativeALFWorldFactory
from .alfworld_production_runner import (
    ALFWorldEvaluationBinding, ALFWorldProductionRunner, HardBudget, RunnerLimits,
    TaskAccessPolicy, TaskSpec, prompt_sha256,
)
from .metering import BudgetLedger
from .reasoningbank_glue import RB_METHOD, bind_embodied_reasoningbank_factory

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/m11_b_alfworld_reasoningbank_pilot.json"
ARMS = ("No Memory", RB_METHOD)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_contract(expected):
    require(digest(MANIFEST) == expected, "Manifest SHA256 mismatch")
    plan = json.loads(MANIFEST.read_text(encoding="utf-8"))
    require(plan["authorization"] is None and tuple(plan["methods"]) == ARMS,
            "Invalid development contract")
    require(prompt_sha256() == plan["prompt_sha256"], "Actor prompt drift")
    for name, checksum in plan["bindings"].items():
        require(digest(ROOT / name) == checksum, f"Binding hash mismatch: {name}")
    tasks = [TaskSpec(**row) for row in plan["tasks"]]
    require(len(tasks) == 2 and len({r.task_id for r in tasks}) == 2
            and all(r.split == "train" and r.seed == 0 for r in tasks)
            and len({r.category for r in tasks}) == 1, "Invalid development task order")
    policy = TaskAccessPolicy(ROOT / plan["held_out_guard"], ROOT / plan["exposure_ledger"])
    for task in tasks:
        policy.validate(task)
    return plan, tasks, policy


def preflight(plan, tasks):
    require(Path(sys.executable) == Path(plan["python"]), "Target Python path mismatch")
    worlds = NativeALFWorldFactory(plan["cache_root"], plan["limits"]["max_steps"])
    for task in tasks:
        worlds.resolve_task_files(task)
    require(version("alfworld") == "0.4.2", "ALFWorld package version drift")
    version("textworld")
    version("openai")
    backend = TransformersBGEBackend(plan["reasoningbank"]["embedding_snapshot_path"])
    try:
        output = backend(["Inspect the room."])
        require(len(output["vectors"][0]) == 1024, "Local embedding dimension mismatch")
    except BaseException:
        backend.close()
        raise
    return worlds, backend


def approval_phrase(checksum):
    return f"I APPROVE M11-B ALFWORLD RB DEV4 SHA256 {checksum} MAX USD 0.44 ONE ATTEMPT"


def execute(plan, tasks, policy, worlds, backend, checksum):
    output = _exclusive_directory(ROOT / plan["output_dir"])
    _append(output / "events.jsonl", {"event": "attempt_started", "manifest_sha256": checksum})
    limits = RunnerLimits(**plan["limits"])
    budget = HardBudget(limits)
    ledger = BudgetLedger(.12, .24, .44)
    budget.bind_shared_ledger(ledger)
    usage_path = output / "actor_usage.jsonl"
    budget.usage_observation_sink = lambda row: _append(usage_path, row)
    transport = openai_transport_factory(plan)

    def count_text(text):
        return len(text.encode("utf-8"))

    def count_messages(messages):
        return len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 512

    make_memory = bind_embodied_reasoningbank_factory(
        plan, chat_transport=transport, count_messages=count_messages, count_text=count_text,
        ledger=ledger, local_embedding_backend=backend)
    for method in ARMS:
        runner = ALFWorldProductionRunner(
            method=method, seed=0, world_factory=worlds, provider=DeepSeekActorProvider(transport),
            evaluator_binding=ALFWorldEvaluationBinding(simulated=False), task_policy=policy,
            budget=budget, count_tokens=count_text, model_id=plan["model_id"],
            max_steps=limits.max_steps, max_output_tokens=limits.max_output_tokens,
            memory_tokens=plan["memory_injection_tokens"], reasoningbank_factory=make_memory)
        for task in tasks:
            result = runner.run_task(task).to_dict()
            _append(output / "results.jsonl", result)
            require(not ledger.usage_unknown and
                    result["provenance"].get("failure_class") in (None, "model_output_failure"),
                    "Pilot stopped after usage or integrity failure")
    _append(output / "events.jsonl", {"event": "complete", "usage": ledger.summary()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("static", "preflight", "real"))
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--approval-file", type=Path)
    args = parser.parse_args()
    plan, tasks, policy = read_contract(args.sha256)
    output = ROOT / plan["output_dir"]
    require(not output.exists(), "Output already claimed")
    if args.mode == "static":
        print("STATIC_PASS")
        return
    if args.mode == "real":
        require(args.approval_file is not None and
                args.approval_file.read_text(encoding="utf-8").strip() == approval_phrase(args.sha256),
                "Exact human approval phrase required")
    worlds, backend = preflight(plan, tasks)
    try:
        if args.mode == "preflight":
            print("READY TO REQUEST AUTHORIZATION")
        else:
            execute(plan, tasks, policy, worlds, backend, args.sha256)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
