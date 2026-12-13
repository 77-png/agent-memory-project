"""Source integrity and semantic strategy abstraction are separate judgments.

This module locates public documentation in consumed observations. It does not
assert that a documented API was executed, worked, or is available on a new task.
"""
import json
import re


def documentation_candidates(trajectory):
    candidates = []
    decoder = json.JSONDecoder()
    for source in trajectory.view.sources:
        if not source.step or not trajectory.view.is_public_visible(source):
            continue
        offset = 0
        while offset < len(source.content):
            while offset < len(source.content) and source.content[offset].isspace():
                offset += 1
            if offset == len(source.content):
                break
            try:
                value, end = decoder.raw_decode(source.content, offset)
            except ValueError:
                break  # No recovery that could invent JSON/document provenance.
            if (type(value) is dict and {'app_name', 'api_name', 'description', 'parameters', 'response_schemas'} <= set(value)
                    and all(type(value[k]) is str for k in ('app_name', 'api_name', 'description'))
                    and all(re.fullmatch(r'[a-z][a-z0-9_]*', value[k]) for k in ('app_name', 'api_name'))):
                candidates.append(dict(kind='documented_operation',
                    endpoint=f"apis.{value['app_name']}.{value['api_name']}",
                    abstraction=f"Consult the current public documentation before using {value['app_name']}.{value['api_name']}; bind arguments from the current task.",
                    applicability='Requires current API availability, parameter types and task semantics; not inferred from historical availability',
                    prohibited_transfer='No historical argument values, identifiers, response answers or credentials',
                    source_id=source.id, source_hash=source.digest(), start=offset, end=end,
                    location=f"source:{source.id}[{offset}:{end}]",
                    evidence_status='source_supported', strategy_status='Unknown', status='Unknown',
                    reason='Document presence verified; procedural abstraction and current API prerequisite not semantically verified'))
            offset = end
    return candidates
