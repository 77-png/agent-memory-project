"""Deterministic strategy abstraction and typed three-way adaptation.

Rules prove a relation between grounded facts; they do not prove task success or
optimality.  LLM proposals may nominate rules/premises, but this verifier alone
assigns rule_supported.
"""
from dataclasses import dataclass, asdict
import json

from .grounding import ground_trajectory
from .schema import canonical, digest, require
from .task_contract import parse_public

READ_PREFIXES = ("show_", "search_", "get_", "list_")
MUTATIONS = {"follow_artist", "unfollow_artist", "download_song", "create_playlist", "add_song_to_playlist",
             "remove_song_from_library", "remove_album_from_library", "send_text_message", "place"}
CONTROL_APPS = {"api_docs", "supervisor"}


@dataclass(frozen=True)
class StrategyRecord:
    id: str
    rule: str
    text: str
    applicability: dict
    premises: tuple[str, ...]
    source_task_id: str
    source_record_hash: str
    abstraction_status: str
    limitations: tuple[str, ...]
    version: int = 1

    def __post_init__(self):
        require(self.rule in {"inspect_docs_before_use", "authenticate_before_operation",
                              "read_before_mutation", "verify_after_mutation",
                              "state_transform_before_place"}, "Invalid abstraction rule")
        require(self.abstraction_status in {"rule_supported", "unknown"}, "Invalid abstraction status")
        require(type(self.applicability) is dict and type(self.premises) is tuple and bool(self.premises), "Invalid strategy support")


@dataclass(frozen=True)
class StrategyDecision:
    strategy_id: str
    status: str
    accepted: bool
    reasons: tuple[str, ...]
    rendered_text: str
    binding_audit: dict


def _endpoint(value):
    parts = value.split(".")
    return (parts[1], parts[2]) if len(parts) == 3 and parts[0] == "apis" else (None, None)


def abstract_strategies(trajectory, parser=None):
    parser = parse_public if parser is None else parser
    require(callable(parser), "Invalid task parser")
    facts, parse_issues = ground_trajectory(trajectory, parser)
    by_id = {f.id: f for f in facts}
    attempts = [f for f in facts if f.kind == "endpoint_attempt" and f.value["executed"]]
    docs = [f for f in facts if f.kind == "api_document"]
    task_constraints = {f.value["path"]: f.value["value"] for f in facts if f.kind == "task_constraint"}
    tool = task_constraints.get("tool")
    records, findings = [], []

    def add(rule, text, applicability, premises, limitations=()):
        support = tuple(dict.fromkeys(premises))
        status = "rule_supported" if support and not parse_issues else "unknown"
        rid = "sr_" + digest([trajectory.record_hash, rule, applicability, support])[:24]
        records.append(StrategyRecord(rid, rule, text, applicability, support,
            trajectory.view.get(trajectory.task_source_id).task_id, trajectory.record_hash,
            status, tuple(limitations)))

    domain = [(f, *_endpoint(f.value["endpoint"])) for f in attempts]
    domain = [(f, app, api) for f, app, api in domain if app and app not in CONTROL_APPS]
    doc_by_endpoint = {f.value["endpoint"]: f for f in docs}
    docs_attempts = [f for f in attempts if _endpoint(f.value["endpoint"])[0] == "api_docs"]
    if docs_attempts and domain:
        first = min(domain, key=lambda x: (x[0].value["step"], x[0].value["order"]))[0]
        prior = [f for f in docs_attempts if f.value["step"] < first.value["step"]]
        if prior:
            add("inspect_docs_before_use", "Inspect current public API documentation before using task-relevant application APIs.",
                {"tool": tool, "operation_class": "any"}, [prior[0].id, first.id],
                ("Does not assert that every endpoint needs a separate documentation call.",))
    for app in sorted({app for _, app, _ in domain}):
        app_ops = [(f, api) for f, a, api in domain if a == app]
        login = next((f for f, api in app_ops if api == "login"), None)
        protected = next((f for f, api in app_ops if api != "login" and not api.startswith(READ_PREFIXES)), None)
        if login and protected and login.value["step"] < protected.value["step"]:
            premises = [login.id, protected.id]
            doc = doc_by_endpoint.get(f"apis.{app}.login")
            if doc: premises.append(doc.id)
            add("authenticate_before_operation", "Authenticate with current credentials before protected application operations.",
                {"tool": app, "operation_class": "protected", "precondition": "public_docs_require_auth"}, premises,
                ("Authentication requirement must be rechecked in current public documentation.",))
        reads = [(f, api) for f, api in app_ops if api.startswith(READ_PREFIXES)]
        muts = [(f, api) for f, api in app_ops if api in MUTATIONS]
        for mutation, api in muts:
            before = [f for f, _ in reads if f.value["step"] < mutation.value["step"]]
            after = [f for f, _ in reads if f.value["step"] > mutation.value["step"]]
            if before:
                add("read_before_mutation", "Read the current source state before mutation and derive affected items from current observations.",
                    {"tool": app, "operation_class": "mutation"}, [before[-1].id, mutation.id],
                    ("Historical entity IDs and task-specific constants must never be reused.",))
            if after:
                add("verify_after_mutation", "After mutation, read the current state again to check the local effect.",
                    {"tool": app, "operation_class": "mutation"}, [mutation.id, after[0].id],
                    ("A post-read is a local check, not evidence of official task success.",))
    used = {p for r in records for p in r.premises}
    for fact in facts:
        if fact.id not in used and fact.kind in {"api_document", "endpoint_attempt"}:
            findings.append({"fact_id": fact.id, "kind": fact.kind, "status": "Unknown",
                             "reason": "grounded_fact_not_used_by_supported_abstraction_rule"})
    return tuple(records), facts, tuple(findings)


def verify_strategy(record, facts):
    """Recompute each deterministic proof; never trust serialized status."""
    by_id = {f.id: f for f in facts}
    if any(pid not in by_id or by_id[pid].status != "grounded" for pid in record.premises):
        return "unknown", ("missing_or_ungrounded_premise",)
    ps = [by_id[x] for x in record.premises]
    attempts = [p for p in ps if p.kind == "endpoint_attempt"]
    if record.rule == "inspect_docs_before_use":
        ok = len(attempts) >= 2 and any(_endpoint(p.value["endpoint"])[0] == "api_docs" for p in attempts)
        ok = ok and min(p.value["step"] for p in attempts if _endpoint(p.value["endpoint"])[0] == "api_docs") < max(p.value["step"] for p in attempts)
    elif record.rule == "authenticate_before_operation":
        login = [p for p in attempts if _endpoint(p.value["endpoint"])[1] == "login"]
        other = [p for p in attempts if _endpoint(p.value["endpoint"])[1] != "login"]
        ok = bool(login and other and min(p.value["step"] for p in login) < max(p.value["step"] for p in other))
    elif record.rule in {"read_before_mutation", "verify_after_mutation"}:
        reads = [p for p in attempts if _endpoint(p.value["endpoint"])[1].startswith(READ_PREFIXES)]
        muts = [p for p in attempts if _endpoint(p.value["endpoint"])[1] in MUTATIONS]
        ok = bool(reads and muts)
        if ok and record.rule == "read_before_mutation": ok = min(p.value["step"] for p in reads) < max(p.value["step"] for p in muts)
        if ok and record.rule == "verify_after_mutation": ok = max(p.value["step"] for p in reads) > min(p.value["step"] for p in muts)
    elif record.rule == "state_transform_before_place":
        picks = [p for p in attempts if _endpoint(p.value["endpoint"])[1] == "get_object"]
        transforms = [p for p in attempts if _endpoint(p.value["endpoint"])[1]
                      == record.applicability.get("transformation_endpoint")]
        placements = [p for p in attempts if _endpoint(p.value["endpoint"])[1] == "place"]
        ok = bool(picks and transforms and placements and
                  min(p.value["step"] for p in picks) < min(p.value["step"] for p in transforms)
                  < max(p.value["step"] for p in placements))
    else:
        ok = False
    return ("rule_supported", ()) if ok else ("unknown", ("premises_do_not_entail_rule",))


def adapt_strategy(record, current_view, task_source_id, *, evidence_validation=True, compatibility_gate=True,
                   parser=None, adaptation_context=None):
    source = current_view.get(task_source_id)
    if not current_view.is_public_visible(source) or source.kind != "public_task":
        return StrategyDecision(record.id, "Unknown", False, ("current_task_not_actor_visible",), "", {})
    parser = parse_public if parser is None else parser
    require(callable(parser), "Invalid task parser")
    parsed = parser(source.content)
    if parsed.issues:
        return StrategyDecision(record.id, "Unknown", False, ("current_contract_unparsed",), "", {})
    facts = {f.path: f.value for f in parsed.facts}
    source_text=str(facts.get("selection.source", ""))
    entity_type=facts.get("selection.entity_type")
    if entity_type is None:
        entity_type=("song" if "song" in source_text or facts.get("selection.genre") else
                     "album" if "album" in source_text else
                     "artist" if facts.get("mutation.op") in {"follow","unfollow"} else None)
    filters={k:v for k,v in facts.items() if k.startswith("selection.predicate") or
        k.startswith("selection.aggregate") or k in {"selection.genre","selection.rank",
        "selection.quantifier","selection.relation","selection.related_entity_type","selection.operator"}}
    temporal={k:v for k,v in filters.items() if "date" in k or "time" in k or
              (isinstance(v,str) and __import__('re').fullmatch(r'\d{4}-\d{2}-\d{2}',v))}
    constants={k:v for k,v in facts.items() if k in {"mutation.target","selection.entities","selection.genre",
        "selection.predicate.value","delivery.recipient_role"}}
    binding_audit=dict(entity_type=dict(value=entity_type, policy="current_task_only"),
        target_set=dict(value={"scope":facts.get("selection.scope"),"target":facts.get("mutation.target")},
                        policy="current_task_only"),
        filters=dict(value=filters, policy="current_task_only"),
        temporal_constraints=dict(value=temporal, policy="current_task_only_missing_is_unknown_when_required"),
        tool_preconditions=dict(value=record.applicability.get("precondition"), policy="must_be_currently_confirmed"),
        operation_order=dict(value=facts.get("order"), policy="check_explicit_conflict"),
        task_specific_constants=dict(value=constants, policy="never_transfer_historical_values"))
    reasons, conflict, unknown = [], False, False
    expected_tool = record.applicability.get("tool")
    if expected_tool and facts.get("tool") is None:
        unknown = True; reasons.append("missing_tool")
    elif expected_tool and facts["tool"] != expected_tool:
        conflict = True; reasons.append("tool_conflict")
    op_class = record.applicability.get("operation_class")
    operation = facts.get("mutation.op")
    if op_class in {"mutation", "protected"}:
        if operation is None:
            unknown = True; reasons.append("missing_operation")
        elif operation == "query":
            conflict = True; reasons.append("operation_class_conflict")
    if record.applicability.get("precondition") == "public_docs_require_auth":
        # Task text alone cannot attest a current API precondition.
        unknown = True; reasons.append("current_auth_precondition_unconfirmed")
    expected_count = record.applicability.get("placement_count")
    current_count = facts.get("placement.required_count")
    if expected_count is not None:
        if current_count is None:
            unknown = True; reasons.append("missing_placement_count")
        elif current_count != expected_count:
            conflict = True; reasons.append("placement_count_conflict")
    expected_relation = record.applicability.get("placement_relation")
    current_relation = facts.get("placement.relation")
    if expected_relation is not None:
        if current_relation is None:
            unknown = True; reasons.append("missing_placement_relation")
        elif current_relation != expected_relation:
            conflict = True; reasons.append("placement_relation_conflict")
    expected_placement_preconditions = record.applicability.get("placement_preconditions")
    current_placement_preconditions = facts.get("placement.preconditions")
    if expected_placement_preconditions is not None:
        if current_placement_preconditions is None:
            unknown = True; reasons.append("missing_placement_preconditions")
        elif current_placement_preconditions != expected_placement_preconditions:
            conflict = True; reasons.append("placement_precondition_conflict")
    order=facts.get("order")
    if record.rule=="read_before_mutation" and order:
        read_positions=[i for i,x in enumerate(order) if x in {"read","filter","select","pick"}]
        mutation_positions=[i for i,x in enumerate(order) if x in {"add","remove","follow","download","place","create","share"}]
        if read_positions and mutation_positions and min(mutation_positions)<min(read_positions):
            conflict=True; reasons.append("operation_order_conflict")
    support_unknown=record.abstraction_status != "rule_supported"
    if support_unknown:
        unknown = True; reasons.append("strategy_support_unknown")
    status = "Conflict" if conflict else "Unknown" if unknown else "Compatible"
    evidence_ok = (not support_unknown) or not evidence_validation
    semantic_unknown=unknown and not (support_unknown and reasons == ["strategy_support_unknown"])
    compatibility_ok = (not conflict and not semantic_unknown) or not compatibility_gate
    accepted = evidence_ok and compatibility_ok
    return StrategyDecision(record.id, status, accepted, tuple(reasons), record.text if accepted else "", binding_audit)


def strategy_to_json(record):
    return canonical(asdict(record))


def strategy_from_json(value):
    data = json.loads(value)
    data["premises"] = tuple(data["premises"]); data["limitations"] = tuple(data["limitations"])
    return StrategyRecord(**data)
