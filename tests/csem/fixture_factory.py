"""Build deterministic, label-free runtime fixtures. Evaluation labels live apart.

All synthetic records are explicitly synthetic; docs are not actual API docs.
Historical public instructions are copied only from already-exposed M5 material.
"""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from csem.evidence import ActorView, Source, render
from csem.schema import MemoryEntry, canonical
from csem.task_contract import parse_public

ROOT = Path(__file__).resolve().parents[2] / "fixtures" / "csem"

BASE = '\n'.join([
    'Tool: spotify.', 'Source collection: "Library A".', 'Target collection: "Playlist A".',
    'Entity set: ["song1","song2"].', 'Set relation: union.', 'Filter field: date.',
    'Filter comparison: lt.', 'Filter value: "2024-01-01".', 'Operation: add.',
    'Order: ["filter","add"].', 'Frame: ["non_target_unchanged"].', 'Completion: state.',
    'Multiplicity: unique_items.',
])


def make_input(historical=BASE, current=None, domain="synthetic", selected=None, template=None):
    parsed = parse_public(historical)
    if parsed.issues:
        raise ValueError("Fixture history must use supported public grammar")
    selected = selected or [f.path for f in parsed.facts]
    slots, contract, evidence = {}, {}, []
    source = Source("historical_task", "history", "public_task", historical)
    slot_specs = {"selection.source": ("source", "collection"), "mutation.target": ("target", "collection"),
                  "selection.entities": ("entities", "set[entity]"), "selection.genre": ("genre", "text"),
                  "selection.predicate.value": ("cutoff", "date")}

    def cite(target, start, end, src=source):
        eid = "e" + str(len(evidence))
        evidence.append(dict(id=eid, target=target, source_id=src.id, source_hash=src.digest(),
                             start=start, end=end, quote=src.content[start:end]))
        return [eid]

    for path in selected:
        fact = parsed.get(path)
        if path in slot_specs:
            name, kind = slot_specs[path]
            slots[name] = dict(type=kind, binding="current_instruction", historical_value=fact.value,
                               evidence=cite("slot." + name, fact.start, fact.end))
            value = "$" + name
        else:
            value = fact.value
        contract[path] = dict(value=value, evidence=cite("contract." + path, fact.start, fact.end))
    # A parameterized directive whose historical expansion is literally supported
    # by a public synthetic documentation fixture, not a claimed successful plan.
    template = template or ("Enumerate $source; filter before modifying $target." if "source" in slots and "target" in slots
                            else "Apply the current task operation using the current public tool.")
    import re
    used = set(re.findall(r"\$([a-z][a-z0-9_]*)", template))
    # Include all slots needed by contract dependencies, with explicit template uses.
    for name in slots:
        if name not in used:
            template += " Bind " + name + "=$" + name + "."
    values = {s: v["historical_value"] for s, v in slots.items()}
    doc = Source("historical_doc", "history", "public_documentation", render(template, values), 1)
    unit_ref = cite("unit.u1", 0, len(doc.content), doc)
    data = dict(schema_version="csem-0.1-offline", id="experience", version=1, domain=domain,
                intent="constraint_transfer", slots=slots, contract=contract,
                strategy_units=[dict(id="u1", text=template, requires=selected, slots=list(slots),
                                     evidence=unit_ref, validation_status="unknown")], evidence=evidence,
                pitfalls=[], outcome=dict(public_proxy="unknown", official_label_available_to_memory=False),
                lineage=dict(source_task_ids=["history"], source_hashes=[source.digest(), doc.digest()], parent_versions=[]), state="candidate")
    MemoryEntry(data)
    now = Source("current_task", "current", "public_task", current or historical)
    return dict(memory=data, historical_sources=[asdict(source), asdict(doc)],
                historical_messages=[dict(role="user", content=source.content), dict(role="user", content=doc.content)],
                current_sources=[asdict(now)], current_messages=[dict(role="user", content=now.content)],
                task_source_id=now.id)


def load_runtime(payload):
    # No expected acceptance or case category is passed to the core.
    entry = MemoryEntry(payload["memory"])
    history = ActorView.from_messages([Source(**s) for s in payload["historical_sources"]], payload["historical_messages"])
    current = ActorView.from_messages([Source(**s) for s in payload["current_sources"]], payload["current_messages"])
    return entry, history, current, payload["task_source_id"]


def build():
    cases, labels = [], []

    def add(name, category, payload, expected, origin="synthetic"):
        cases.append(dict(id=name, origin=origin, input=payload))
        labels.append(dict(id=name, expected_accept=expected, category=category,
                           rationale="Accept only supported, compatible, fully bound strategy dependencies.",
                           annotation="developer-authored; not independently human-reviewed"))

    for name, old, new in [
        ("source_entity_change", 'Library A', 'Library B'),
        ("target_entity_change", 'Playlist A', 'Playlist B'),
        ("entity_set_change", '["song1","song2"]', '["song8","song9"]'),
        ("threshold_rebinding", '2024-01-01', '2025-06-01'),
    ]:
        add(name, "compatible_rebinding", make_input(current=BASE.replace(old, new)), True)
    add("identical", "compatible", make_input(), True)
    for name, old, new in [
        ("set_intersection", 'Set relation: union.', 'Set relation: intersection.'),
        ("set_difference", 'Set relation: union.', 'Set relation: difference.'),
        ("comparison_change", 'Filter comparison: lt.', 'Filter comparison: ge.'),
        ("field_change", 'Filter field: date.', 'Filter field: duration.'),
        ("api_change", 'Tool: spotify.', 'Tool: webshop.'),
        ("operation_reverse", 'Operation: add.', 'Operation: remove.'),
        ("order_reverse", '["filter","add"]', '["add","filter"]'),
        ("frame_change", '["non_target_unchanged"]', '["target_only"]'),
        ("delivery_change", 'Completion: state.', 'Completion: answer.'),
    ]:
        add(name, "explicit_conflict", make_input(current=BASE.replace(old, new)), False)
    payload = make_input(); payload["memory"]["contract"]["tool"]["evidence"] = []
    add("missing_constraint_evidence", "insufficient_evidence", payload, False)
    payload = make_input(); payload["memory"]["strategy_units"][0]["evidence"] = []
    add("missing_strategy_evidence", "insufficient_evidence", payload, False)
    payload = make_input(); payload["historical_messages"] = []
    add("history_not_seen", "insufficient_evidence", payload, False)
    payload = make_input(); payload["memory"]["contract"]["tool"]["value"] = "webshop"
    # Current matches the unsupported claim, exposing evidence-vs-compatibility separation.
    payload["current_sources"][0]["content"] = BASE.replace('Tool: spotify.', 'Tool: webshop.')
    payload["current_messages"][0]["content"] = payload["current_sources"][0]["content"]
    add("unsupported_claim_matches_current", "insufficient_evidence", payload, False)
    payload = make_input(); payload["memory"]["slots"]["source"]["binding"] = "current_public_lookup"
    add("unresolved_current_id", "unknown_binding", payload, False)
    add("missing_current_tool", "unknown_current", make_input(current=BASE.replace('Tool: spotify.\n', '')), False)
    add("ambiguous_current", "unknown_current", make_input(current=BASE + '\nTool: spotify.'), False)
    add("unsupported_current", "unknown_current", make_input(current="Do whatever is best."), False)
    payload = make_input(); payload["memory"]["state"] = "quarantined"
    add("quarantined", "inactive_version", payload, False)
    # A procedural unit does not depend on an unrelated comparison operator.
    add("irrelevant_constraint_change", "dependency_locality", make_input(
        current=BASE.replace('Filter comparison: lt.', 'Filter comparison: ge.'),
        selected=["selection.source", "mutation.target", "tool"]), True)
    add("type_error_current_cutoff", "unknown_binding", make_input(current=BASE.replace('"2024-01-01"', '17')), False)
    public = json.loads((Path(__file__).resolve().parents[2] / "artifacts/m5_overnight_20261101/preregistration.json").read_text(encoding="utf-8"))
    instruction = next(t["instruction"] for t in public["tasks"] if t["task_id"] == "b7a9ee9_1")
    add("public_appworld_follow", "public_compatible", make_input(historical=instruction, domain="appworld"), True,
        "artifacts/m5_overnight_20261101/preregistration.json:tasks[b7a9ee9_1].instruction; strategy doc synthetic")
    add("public_appworld_genre_rebind", "public_derived", make_input(historical=instruction,
        current=instruction.replace("classical", "jazz"), domain="appworld"), True,
        "synthetic variation of already-exposed b7a9ee9_1 instruction")
    memories = json.loads((Path(__file__).resolve().parents[2] / "strategy_memories.json").read_text(encoding="utf-8"))
    instruction = next(m["task"].split("Your task is to: ", 1)[1] for m in memories if "put a book in desk." in m["task"])
    add("public_alfworld_place", "public_compatible", make_input(historical=instruction, domain="alfworld"), True,
        "strategy_memories.json:public task instruction suffix only; strategy doc synthetic")
    add("public_alfworld_entity_rebind", "public_derived", make_input(historical=instruction,
        current=instruction.replace("book", "candle").replace("desk", "shelf"), domain="alfworld"), True,
        "synthetic variation of already-exposed ALFWorld public instruction")
    add("public_complex_unparsed", "parser_limitation", make_input(current=next(
        t["instruction"] for t in public["tasks"] if t["task_id"] == "229360a_1")), False,
        "already-exposed 229360a_1 instruction; historical memory synthetic")
    return cases, labels


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    cases, labels = build()
    for name, value in (("inputs.json", cases), ("evaluation_labels.json", labels)):
        path = ROOT / name
        if path.exists():
            raise SystemExit("Refusing to overwrite existing fixture: " + name)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Created {len(cases)} label-separated offline cases")
