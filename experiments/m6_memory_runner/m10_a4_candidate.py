"""M10-A4 candidate bindings. Callers supply the frozen native dependencies.

The CLI verifies the design manifest only and never constructs a provider.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from csem.schema import require
from csem.scienceworld_memory import (
    ScienceWorldBasicStrategyMemory, ScienceWorldCSEMMemory, ScienceWorldNoMemory,
)
from experiments.m6_memory_runner.alfworld_deepseek import DeepSeekActorProvider
from experiments.m6_memory_runner.alfworld_production_runner import ALFWorldProductionRunner
from experiments.m6_memory_runner.scienceworld_deepseek import ScienceWorldDeepSeekProvider
from experiments.m6_memory_runner.scienceworld_local_runner import ScienceWorldLocalEvidenceRunner
from experiments.m6_memory_runner.scienceworld_production_runner import ScienceWorldProductionRunner
from sa_csem_pilot.adaptive_appworld_native import bind_adaptive_native

ARMS = ("No Memory", "Basic Strategy Memory", "Original CSEM", "A-CSEM")


def forward(journal):
    def emit(row):
        event = row["event"]
        journal.emit(event, **{k: v for k, v in row.items() if k not in {"event", "method"}})
    return emit


def log_settlement(budget, journal):
    require(budget.settlement_sink is None, "Budget already has a settlement sink")
    budget.settlement_sink = lambda row: journal.emit("provider_settlement", settlement=row)


def bind_appworld(bundle, arm, journal_factory):
    require(arm in ARMS, "Unknown arm")
    if arm not in {"Original CSEM", "A-CSEM"}:
        return bundle
    return bind_adaptive_native(bundle, "B+C" if arm == "A-CSEM" else arm,
                                lambda *args: forward(journal_factory(*args)))


def bind_scienceworld(arm, *, transport, journal, count_tokens, budget, **native):
    require(arm in ARMS, "Unknown arm")
    log_settlement(budget, journal)
    common = dict(provider=ScienceWorldDeepSeekProvider(transport), budget=budget,
                  count_tokens=count_tokens, journal=forward(journal), **native)
    if arm == "A-CSEM":
        return ScienceWorldLocalEvidenceRunner(arm="extended_local", **common)
    kind = {
        "No Memory": ScienceWorldNoMemory,
        "Basic Strategy Memory": ScienceWorldBasicStrategyMemory,
        "Original CSEM": ScienceWorldCSEMMemory,
    }[arm]
    memory = kind() if arm == "No Memory" else kind(count_tokens)
    method = "CSEM Full" if arm == "Original CSEM" else arm
    return ScienceWorldProductionRunner(method=method, memory=memory, **common)


def bind_alfworld(arm, *, transport, budget, journal, **native):
    require(arm in ARMS[:-1], "ALFWorld is an Original CSEM regression candidate")
    log_settlement(budget, journal)
    method = "CSEM Full" if arm == "Original CSEM" else arm
    return ALFWorldProductionRunner(method=method, provider=DeepSeekActorProvider(transport),
                                    budget=budget, **native)


def verify(path):
    plan = json.loads(path.read_text(encoding="utf8"))
    require(plan["real_execution_authorized"] is False and plan["authorization"] is None,
            "Expected an unauthorized design")
    mismatches = []
    for name, expected in plan["sha256"].items():
        source = Path(name)
        actual = sha256(source.read_bytes()).hexdigest() if source.is_file() else None
        if actual != expected:
            mismatches.append(f"{name} (expected {expected}, actual {actual or 'missing'})")
    require(not mismatches, "Hash drift:\n" + "\n".join(mismatches))
    pools = json.loads(Path(plan["pool"]).read_text(encoding="utf8"))["pools"]
    qualification = None
    if plan["schema"] == "m10-a5-development-design-v1":
        require(plan["qualification"] in plan["sha256"], "Unbound qualification")
        qualification = json.loads(Path(plan["qualification"]).read_text(encoding="utf8"))
        require(set(plan["task_order"]) == {"AppWorld", "ScienceWorld"}, "Benchmark scope drift")
        require(plan["arms"] == list(ARMS), "Arm drift")
    for name, ids in plan["task_order"].items():
        expected = (qualification[name]["development_selection"] if qualification is not None
                    else pools[name]["llm_primary"][:8])
        count = 3 if qualification is not None and name == "ScienceWorld" else 8
        require(ids == expected and len(set(ids)) == count,
                "Development order drift: " + name)
        require(not set(ids).intersection(pools[name]["mechanism_reserved"]),
                "Mechanism overlap: " + name)
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--validate-only", required=True, type=Path, metavar="MANIFEST")
    args = cli.parse_args()
    verify(args.validate_only)
    print(json.dumps(dict(status="DESIGN_HASHES_VERIFIED", provider_constructed=False)))
