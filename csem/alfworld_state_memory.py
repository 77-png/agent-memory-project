"""State-transformation binding for the existing CSEM strategy-memory core."""
from dataclasses import dataclass, replace

from .alfworld_state_contract import ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY
from .appworld_adapter import CSEMAppWorldAdapter
from .evidence import ActorView
from .grounding import ground_trajectory
from .schema import digest, require
from .strategy import StrategyDecision, StrategyRecord, adapt_strategy, verify_strategy


_OPERATION_ENDPOINT = {"clean": "clean_object", "cool": "cool_object", "heat": "heat_object"}
_PROTOCOL_TEXT = {
    "cleaning_appliance": "ALFWorld public action protocol: cleaning_appliance supports clean.",
    "cooling_appliance": "ALFWorld public action protocol: cooling_appliance supports cool.",
    "heating_appliance": "ALFWorld public action protocol: heating_appliance supports heat.",
}


@dataclass(frozen=True)
class StateToolEvidence:
    actor_view: ActorView
    source_id: str

    def __post_init__(self):
        require(isinstance(self.actor_view, ActorView) and type(self.source_id) is str
                and bool(self.source_id), "Invalid state tool evidence")


def public_protocol_text(tool_type):
    require(tool_type in _PROTOCOL_TEXT, "Unknown state tool type")
    return _PROTOCOL_TEXT[tool_type]


def abstract_state_transform_strategies(trajectory, parser):
    facts, parse_issues = ground_trajectory(trajectory, parser)
    task = trajectory.view.get(trajectory.task_source_id)
    constraints = {fact.value["path"]: fact.value["value"]
                   for fact in facts if fact.kind == "task_constraint"}
    operation = constraints.get("transformation.operation")
    endpoint = _OPERATION_ENDPOINT.get(operation)
    attempts = [fact for fact in facts if fact.kind == "endpoint_attempt"
                and fact.value.get("executed")]

    def action(api):
        return [fact for fact in attempts if fact.value.get("endpoint") == "apis.alfworld." + api]

    picks = action("get_object")
    transforms = action(endpoint) if endpoint else []
    placements = action("place")
    ordered = bool(picks and transforms and placements and
                   min(x.value["step"] for x in picks) < min(x.value["step"] for x in transforms)
                   < max(x.value["step"] for x in placements))
    if parse_issues or not ordered:
        reason = "state_contract_unparsed" if parse_issues else "state_transform_order_not_grounded"
        return (), facts, ({"status": "Unknown", "reason": reason},)

    premises = (min(picks, key=lambda x: x.value["step"]).id,
                min(transforms, key=lambda x: x.value["step"]).id,
                max(placements, key=lambda x: x.value["step"]).id)
    applicability = {
        "tool": "alfworld",
        "operation_class": "state_transformation",
        "required_state": constraints.get("transformation.required_state"),
        "transformation_operation": operation,
        "transformation_endpoint": endpoint,
        "transformation_tool_type": constraints.get("transformation.tool_type"),
        "transformation_preconditions": constraints.get("transformation.preconditions"),
        "operation_order": constraints.get("order"),
        "placement_relation": constraints.get("placement.relation"),
        "target_type": "receptacle",
        "entity_type": constraints.get("selection.entity_type"),
    }
    record = StrategyRecord(
        "sr_" + digest([trajectory.record_hash, "state_transform_before_place",
                         applicability, premises])[:24],
        "state_transform_before_place",
        "Confirm a current public transformation capability, pick the current object, "
        "apply the required state transformation, then place it in/on the current target receptacle.",
        applicability,
        premises,
        task.task_id,
        trajectory.record_hash,
        "unknown",
        ("Never reuse historical object IDs, receptacle IDs, or concrete appliances.",
         "Current public tool capability must be confirmed before injection."),
    )
    support, reasons = verify_strategy(record, facts)
    record = replace(record, abstraction_status=support)
    findings = () if support == "rule_supported" else ({"status": "Unknown", "reason": ",".join(reasons)},)
    return (record,), facts, findings


def _tool_evidence_status(context, expected_tool_type):
    if context is None:
        return "unknown", "current_tool_precondition_unconfirmed"
    if not isinstance(context, StateToolEvidence):
        return "invalid", "invalid_current_tool_precondition_evidence"
    source = context.actor_view.get(context.source_id)
    if (not context.actor_view.is_public_visible(source)
            or source.kind not in {"public_documentation", "public_observation"}):
        return "invalid", "invalid_current_tool_precondition_evidence"
    if source.content != _PROTOCOL_TEXT.get(expected_tool_type):
        return "unknown", "current_tool_precondition_unconfirmed"
    return "source_supported", ""


def adapt_state_transform_strategy(record, current_view, task_source_id, *, evidence_validation=True,
                                   compatibility_gate=True, parser=None, adaptation_context=None):
    base = adapt_strategy(record, current_view, task_source_id,
        evidence_validation=evidence_validation, compatibility_gate=compatibility_gate,
        parser=parser, adaptation_context=adaptation_context)
    source = current_view.get(task_source_id)
    if not current_view.is_public_visible(source):
        return base
    parsed = parser(source.content)
    if parsed.issues:
        return base
    facts = {fact.path: fact.value for fact in parsed.facts}
    reasons = list(base.reasons)
    conflict = base.status == "Conflict"
    unknown = base.status == "Unknown"

    checks = (
        ("required_state", "transformation.required_state", "required_state_conflict"),
        ("transformation_operation", "transformation.operation", "transformation_operation_conflict"),
        ("transformation_endpoint", None, None),
        ("transformation_tool_type", "transformation.tool_type", "transformation_tool_type_conflict"),
        ("operation_order", "order", "operation_order_conflict"),
        ("placement_relation", "placement.relation", "placement_relation_conflict"),
    )
    for applicability_key, fact_path, conflict_reason in checks:
        if fact_path is None:
            continue
        expected = record.applicability.get(applicability_key)
        current = facts.get(fact_path)
        if expected is None or current is None:
            unknown = True
            reasons.append("missing_state_constraint:" + fact_path)
        elif expected != current:
            conflict = True
            reasons.append(conflict_reason)

    current_target = facts.get("mutation.target")
    if not isinstance(current_target, str) or not current_target:
        unknown = True
        reasons.append("missing_current_target_receptacle")

    # Evidence must attest the *current* public tool protocol.  Comparing it to
    # the historical tool type would turn an otherwise explicit operation
    # conflict into an Evidence-Unknown and make the compatibility ablation
    # impossible to isolate.
    evidence_status, evidence_reason = _tool_evidence_status(
        adaptation_context, facts.get("transformation.tool_type"))
    if evidence_status != "source_supported":
        unknown = True
        reasons.append(evidence_reason)

    status = "Conflict" if conflict else "Unknown" if unknown else "Compatible"
    # Conflict is the optional research gate.  Missing current constraints and
    # unverified tool preconditions remain hard fail-closed conditions in every
    # variant; disabling the gate must not turn Unknown into Compatible.
    compatibility_ok = not conflict or not compatibility_gate
    accepted = bool(base.accepted and compatibility_ok and not unknown)
    binding_audit = dict(base.binding_audit)
    binding_audit.update({
        "required_state": {"value": facts.get("transformation.required_state"),
                           "policy": "must_match_current_public_contract"},
        "transformation_operation": {"value": facts.get("transformation.operation"),
                                     "policy": "must_match_current_public_contract"},
        "operation_order": {"value": facts.get("order"), "policy": "must_match"},
        "target_receptacle": {"value": current_target, "policy": "current_task_rebinding_only"},
        "placement_relation": {"value": facts.get("placement.relation"), "policy": "must_match"},
        "tool_precondition": {"value": record.applicability.get("transformation_tool_type"),
                              "evidence_status": evidence_status,
                              "policy": "source_supported_public_evidence_required"},
        "task_specific_constants": {
            "value": {"object": facts.get("selection.entities"), "target": current_target},
            "policy": "never_transfer_historical_values"},
    })
    return StrategyDecision(record.id, status, accepted, tuple(dict.fromkeys(reasons)),
                            record.text if accepted else "", binding_audit)


def make_alfworld_state_memory(owner, config, count_tokens):
    parser = ALFWORLD_STATE_TRANSFORMATION_PARSER_REGISTRY.get("alfworld")
    return CSEMAppWorldAdapter(owner, config, count_tokens, parser_binding=parser,
        formation_binding=abstract_state_transform_strategies,
        adaptation_binding=adapt_state_transform_strategy)
