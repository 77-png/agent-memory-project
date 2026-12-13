"""Ground atomic facts in an Actor-visible trajectory before abstraction.

Grounding establishes occurrence and provenance only.  It never establishes
task success, causal usefulness, or that an attempted API call succeeded.
"""
from dataclasses import dataclass, asdict

from .abstraction import documentation_candidates
from .schema import canonical, digest, require
from .task_contract import parse_public


@dataclass(frozen=True)
class GroundedFact:
    id: str
    kind: str
    value: object
    task_id: str
    record_hash: str
    location: str
    source_id: str | None
    source_hash: str
    evidence_type: str
    status: str = "grounded"

    def __post_init__(self):
        require(self.kind in {"task_constraint", "api_document", "endpoint_attempt"}, "Invalid grounded fact kind")
        require(self.status == "grounded" and type(self.location) is str and bool(self.location), "Invalid grounding status")
        require(type(self.source_hash) is str and len(self.source_hash) == 64, "Invalid grounding hash")


def ground_trajectory(trajectory, parser=None):
    """Return only facts attested by the trusted bridge and visible source set."""
    task = trajectory.view.get(trajectory.task_source_id)
    require(trajectory.view.is_public_visible(task), "Task is not Actor-visible")
    facts = []

    def add(kind, value, location, source_id, source_hash, evidence_type):
        payload = [trajectory.record_hash, kind, value, location, source_id, source_hash]
        facts.append(GroundedFact("gf_" + digest(payload)[:24], kind, value, task.task_id,
                                  trajectory.record_hash, location, source_id, source_hash, evidence_type))

    parser = parse_public if parser is None else parser
    require(callable(parser), "Invalid task parser")
    parsed = parser(task.content)
    for fact in parsed.facts:
        add("task_constraint", {"path": fact.path, "value": fact.value,
             "start": fact.start, "end": fact.end}, "episode.instruction", task.id,
            task.digest(), "actor_visible_task_span")
    for doc in documentation_candidates(trajectory):
        add("api_document", {"endpoint": doc["endpoint"], "start": doc["start"], "end": doc["end"]},
            doc["location"], doc["source_id"], doc["source_hash"], "consumed_public_documentation")
    for action in trajectory.actions:
        for order, endpoint in enumerate(action["endpoints"]):
            add("endpoint_attempt", {"endpoint": endpoint, "step": action["historical_step"], "order": order,
                 "executed": action["executed"]}, action["location"], None,
                action["action_sha256"], "actor_generated_action_hash")
    return tuple(facts), tuple(parsed.issues)


def grounding_manifest(facts):
    return canonical([asdict(f) for f in facts])
