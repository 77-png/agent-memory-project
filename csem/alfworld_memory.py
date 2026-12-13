"""ALFWorld placement binding for the existing CSEM strategy memory core."""
from dataclasses import replace

from .alfworld_contract import ALFWORLD_PLACEMENT_PARSER_REGISTRY
from .appworld_adapter import CSEMAppWorldAdapter
from .strategy import abstract_strategies, verify_strategy


def abstract_placement_strategies(trajectory, parser):
    records, facts, findings = abstract_strategies(trajectory, parser)
    parsed = parser(trajectory.view.get(trajectory.task_source_id).content)
    constraints = {fact.path: fact.value for fact in parsed.facts}
    applicability = {
        "placement_count": constraints.get("placement.required_count"),
        "placement_relation": constraints.get("placement.relation"),
        "placement_preconditions": constraints.get("placement.preconditions"),
        "entity_type": constraints.get("selection.entity_type"),
    }
    enriched = []
    for record in records:
        support, _reasons = verify_strategy(record, facts)
        enriched.append(replace(record,
            abstraction_status=support,
            applicability={**record.applicability, **applicability},
            limitations=record.limitations + (
                "Placement count and spatial relation must be confirmed from the current public goal.",)))
    return tuple(enriched), facts, findings


def make_alfworld_placement_memory(owner, config, count_tokens):
    parser = ALFWORLD_PLACEMENT_PARSER_REGISTRY.get("alfworld")
    return CSEMAppWorldAdapter(owner, config, count_tokens, parser_binding=parser,
                               formation_binding=abstract_placement_strategies)
