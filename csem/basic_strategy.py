"""Independent Basic Strategy baseline (not ReasoningBank and not CSEM).

It abstracts only the ordered endpoint *names* exposed by the trusted trajectory
bridge.  It deliberately has no constraint contract, evidence verdict, typed
binding, or compatibility gate.
"""
from dataclasses import asdict, dataclass
import json
import re

from .schema import canonical, digest, require


@dataclass(frozen=True)
class BasicStrategyRecord:
    id: str
    text: str
    apps: tuple[str, ...]
    endpoint_sequence: tuple[str, ...]
    retrieval_terms: tuple[str, ...]
    source_task_id: str
    source_record_hash: str
    version: int = 1

    def __post_init__(self):
        require(bool(self.id) and bool(self.text) and bool(self.apps) and
                bool(self.endpoint_sequence) and self.version == 1, "Invalid basic strategy")


def _terms(text):
    stop = {"the", "all", "from", "with", "that", "have", "only", "into", "your", "my"}
    return tuple(sorted({x for x in re.findall(r"[a-z][a-z0-9_]+", text.lower())
                         if len(x) > 2 and x not in stop}))


def form_basic_strategy(trajectory):
    """Produce a generic procedure from actor-visible endpoint structure only."""
    sequence = []
    for action in trajectory.actions:
        if not action.get("executed"):
            continue
        for endpoint in action.get("endpoints", ()):
            parts = endpoint.split(".")
            if len(parts) == 3 and parts[0] == "apis" and parts[1] not in {"api_docs", "supervisor"}:
                name = parts[1] + "." + parts[2]
                if name not in sequence:
                    sequence.append(name)
    if not sequence:
        return ()
    apps = tuple(dict.fromkeys(x.split(".")[0] for x in sequence))
    # Endpoint arguments, entity IDs, answers, and observations are absent.
    text = "Reusable procedure: " + " -> ".join(sequence) + ". Re-read current task data; never reuse historical parameters."
    task = trajectory.view.get(trajectory.task_source_id)
    terms = tuple(sorted(set(_terms(task.content)) | set(apps)))
    record = BasicStrategyRecord("bs_" + digest([trajectory.record_hash, sequence])[:24], text,
        apps, tuple(sequence), terms, task.task_id, trajectory.record_hash)
    return (record,)


class BasicStrategyStore:
    def __init__(self, owner):
        require(type(owner) is str and bool(owner), "Invalid basic store owner")
        self.owner, self._records = owner, ()

    @property
    def records(self):
        return self._records

    def add(self, records):
        prior = {(x.endpoint_sequence, x.apps) for x in self._records}
        additions = tuple(x for x in records if (x.endpoint_sequence, x.apps) not in prior)
        self._records += additions
        return len(additions)

    def retrieve(self, instruction, top_k=2):
        query = set(_terms(instruction))
        scored = []
        for record in self._records:
            overlap = len(query & set(record.retrieval_terms))
            app_overlap = len(query & set(record.apps))
            if overlap or app_overlap:
                scored.append((overlap + 2 * app_overlap, record.id, record))
        return tuple(x[2] for x in sorted(scored, key=lambda x: (-x[0], x[1]))[:top_k])

    def snapshot_data(self):
        return {"owner": self.owner, "records": [asdict(x) for x in self._records]}

    def snapshot(self):
        return canonical(self.snapshot_data())

    @classmethod
    def restore(cls, wire, owner):
        data = json.loads(wire)
        require(type(data) is dict and data.get("owner") == owner and type(data.get("records")) is list,
                "Foreign basic strategy snapshot")
        store = cls(owner)
        records = []
        for raw in data["records"]:
            raw = dict(raw)
            for key in ("apps", "endpoint_sequence", "retrieval_terms"):
                raw[key] = tuple(raw[key])
            records.append(BasicStrategyRecord(**raw))
        store._records = tuple(records)
        require(store.snapshot() == canonical(data), "Non-canonical basic strategy snapshot")
        return store
