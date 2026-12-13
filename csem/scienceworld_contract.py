"""Actor-visible ScienceWorld task contracts.

Only the public task name and public goal are accepted.  Runtime score,
gold paths, internal objects and oracle state are deliberately absent.
"""
from dataclasses import dataclass

from .schema import require


_FAMILIES = {
    "phase_change": frozenset({"boil", "melt", "freeze", "change-the-state-of-matter-of"}),
    "electrical_circuits": frozenset({"power-component", "power-component-renewable-vs-nonrenewable-energy",
                                      "test-conductivity", "test-conductivity-of-unknown-substances"}),
    "measurement_identification": frozenset({"use-thermometer", "measure-melting-point-known-substance",
                                              "measure-melting-point-unknown-substance", "find-living-thing",
                                              "find-non-living-thing", "find-plant", "find-animal"}),
}


@dataclass(frozen=True)
class ScienceWorldContract:
    task_name: str
    family: str
    public_goal: str
    operation: str
    target_text: str | None
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScienceWorldCompatibility:
    status: str
    reasons: tuple[str, ...]

    def __post_init__(self):
        require(self.status in {"Compatible", "Conflict", "Unknown"}, "Invalid ScienceWorld gate status")


def task_family(task_name):
    for family, names in _FAMILIES.items():
        if task_name in names:
            return family
    return None


def parse_scienceworld_contract(task_name, public_goal):
    if type(task_name) is not str or type(public_goal) is not str or not public_goal.strip():
        return ScienceWorldContract(str(task_name), "unknown", str(public_goal), "unknown", None,
                                    ("missing_public_contract",))
    family = task_family(task_name)
    if family is None:
        return ScienceWorldContract(task_name, "unknown", public_goal, "unknown", None,
                                    ("unsupported_task_family",))
    operation = {
        "phase_change": "change_state",
        "electrical_circuits": "test_or_power_circuit",
        "measurement_identification": "measure_or_identify",
    }[family]
    # The target remains public text.  Entity grounding is intentionally not
    # guessed from private simulator state.
    return ScienceWorldContract(task_name, family, public_goal, operation, public_goal.strip(), ())


def compare_scienceworld_contracts(historical, current, *, evidence_status):
    require(isinstance(historical, ScienceWorldContract) and isinstance(current, ScienceWorldContract),
            "Invalid ScienceWorld contracts")
    require(evidence_status in {"source_supported", "unknown", "invalid"}, "Invalid evidence status")
    if historical.issues or current.issues:
        return ScienceWorldCompatibility("Unknown", ("scienceworld_contract_unparsed",))
    if historical.family != current.family or historical.operation != current.operation:
        return ScienceWorldCompatibility("Conflict", ("scientific_operation_conflict",))
    if evidence_status != "source_supported":
        return ScienceWorldCompatibility("Unknown", ("source_evidence_unconfirmed",))
    return ScienceWorldCompatibility("Compatible", ())

