"""Independent ScienceWorld local memory built from bound public evidence."""

import json
import re
from dataclasses import asdict, dataclass

from .schema import digest, require
from .scienceworld_memory import ScienceWorldCSEMMemory

GOAL = re.compile(r"determine if .+? is electrically conductive", re.I)
JOIN = re.compile(
    r"connect (anode|cathode) in battery to (anode|cathode) in "
    r"((?:green|orange|violet) light bulb)"
)
SELF_POUR = "pour table into table"
SELF_POUR_ERROR = "You can't move something into itself."


@dataclass(frozen=True)
class LocalEvidence:
    action: str
    source_task_id: str
    record_hash: str
    step: int
    observation_hash: str
    kind: str

    @property
    def text(self):
        if self.kind == "corrective":
            return ("Avoid 'pour table into table'. Native ScienceWorld rejects this command "
                    "because the source and destination are the same object.")
        return (f"For a conductivity setup with this connection currently available, "
                f"execute '{self.action}' and check the returned endpoint confirmation.")


def local_events(task, envelope):
    if (envelope.benchmark_id != "scienceworld" or envelope.task_id != task["task_id"]
            or envelope.instruction != task["public_goal"]
            or task["task_name"] != "test-conductivity" or not GOAL.search(envelope.instruction)):
        return ()
    rows = envelope.metadata.get("executed_public_actions")
    if not isinstance(rows, list) or envelope.omitted_steps:
        return ()
    if len(rows) != len(envelope.actions) or len(rows) != len(envelope.feedback):
        return ()
    goal_source = next(source for source in envelope.evidence
                       if source.source_id == envelope.task_source_id)
    record = {
        "task": envelope.task_id, "goal": goal_source.source_hash,
        "actions": [action.action_sha256 for action in envelope.actions],
        "observations": [feedback.source_hash for feedback in envelope.feedback],
    }
    if goal_source.task_id != envelope.task_id or digest(record) != envelope.record_hash:
        return ()
    seen = set()
    verified = []
    for index, (row, action, feedback) in enumerate(
            zip(rows, envelope.actions, envelope.feedback), 1):
        command = row.get("action") if isinstance(row, dict) else None
        if (not isinstance(command, str) or row.get("step") != index
                or action.step != index or feedback.step != index
                or not action.executed or row.get("admissible_before_execution") is not True
                or feedback.task_id != task["task_id"]
                or row.get("observation_source_id") != feedback.source_id
                or row.get("observation_sha256") != feedback.source_hash
                or row.get("action_sha256") != action.action_sha256
                or digest(command) != action.action_sha256):
            return ()
        first_attempt = command not in seen
        seen.add(command)
        if not first_attempt:
            continue
        match = JOIN.fullmatch(command)
        if match:
            if row.get("native_reported_valid") is False:
                continue
            battery_port, bulb_port, bulb = match.groups()
            expected = f"{battery_port} on battery is now connected to {bulb_port} on {bulb}"
            kind = "connection"
        elif command == SELF_POUR:
            expected, kind = SELF_POUR_ERROR, "corrective"
        else:
            continue
        if feedback.content.strip() == expected:
            verified.append(LocalEvidence(command, task["task_id"], envelope.record_hash,
                                          index, feedback.source_hash, kind))
    return tuple(verified)


class ScienceWorldLocalMemory(ScienceWorldCSEMMemory):
    def snapshot(self):
        return json.dumps([asdict(unit) for unit in self.units], sort_keys=True)

    def restore(self, wire):
        units = [LocalEvidence(**row) for row in json.loads(wire)]
        require(all((unit.kind == "connection" and JOIN.fullmatch(unit.action))
                    or (unit.kind == "corrective" and unit.action == SELF_POUR) for unit in units),
                "Invalid local evidence bank")
        self.units = units

    def update(self, task, envelope, success=None):
        events = local_events(task, envelope)
        stored = {unit.action for unit in self.units}
        added = [unit for unit in events if unit.action not in stored]
        self.units.extend(added)
        return {"formation": len(events), "storage_added": len(added),
                "verified_events": [asdict(unit) for unit in events],
                "reason": "verified_local_evidence" if events else "no_verified_local_evidence"}

    def retrieve(self, task):
        return self.retrieve_public(task, ())

    def retrieve_public(self, task, actions):
        audit = dict(retrieval=len(self.units), compatible=0, conflict=0, unknown=0,
                     injection=0, injection_tokens=0)
        conductivity = task["task_name"] == "test-conductivity" and GOAL.search(task["public_goal"])
        rendered = []
        for unit in self.units:
            if not conductivity:
                audit["conflict"] += 1
            elif unit.action not in actions or unit.source_task_id == task["task_id"]:
                audit["unknown"] += 1
            else:
                audit["compatible"] += 1
                candidate = "\n".join([*rendered, unit.text])
                tokens = self.count_tokens(candidate)
                if tokens <= self.memory_tokens:
                    rendered.append(unit.text)
                    audit["injection"] += 1
                    audit["injection_tokens"] = tokens
        return "\n".join(rendered), audit
