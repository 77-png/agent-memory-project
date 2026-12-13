"""Label-free candidate formation. Finite rules plus an injectable extractor API.

Task directives are NOT trajectory-derived successful procedures. Observation
content is retained as evidence but never promoted by keyword/endpoint guesses.
"""
from dataclasses import dataclass
from typing import Protocol
import re

from .schema import MemoryEntry, digest, require
from .task_contract import parse_public
from .formation import form
from .abstraction import documentation_candidates


@dataclass(frozen=True)
class FormationBatch:
    entries: tuple[MemoryEntry, ...]
    findings: tuple[dict, ...]
    extractor_model_calls: int = 0


class CandidateExtractor(Protocol):
    def propose(self, trajectory) -> list[dict]:
        """Only ActorView/provenance in; untrusted schema proposals out. No labels."""


def verify_extractor(trajectory, extractor):
    proposals = extractor.propose(trajectory)
    require(type(proposals) is list, 'Invalid extractor response')
    # An extractor cannot set its own verification status or bypass form().
    return tuple(form(p, trajectory.view) for p in proposals)


def form_candidates(trajectory, domain='appworld'):
    require(domain == 'appworld', 'Automatic trajectory formation currently supports AppWorld only')
    source = trajectory.view.get(trajectory.task_source_id)
    parsed = parse_public(source.content)
    observations = [s for s in trajectory.view.sources if s.step]
    findings = documentation_candidates(trajectory)
    findings += [dict(kind='operation_attempt', status='Unknown', endpoints=a['endpoints'],
        historical_step=a['historical_step'], action_sha256=a['action_sha256'],
        reason='Syntactic attempt only; effect, ordering necessity and reusable applicability not established',
        prohibited_transfer='Arguments, IDs, credentials and literal answers omitted') for a in trajectory.actions]
    findings += [dict(kind='observation_procedure', status='Unknown', source_id=s.id,
                     reason='No verified procedural abstraction rule; endpoint execution does not establish reusable success')
                for s in observations]
    if parsed.issues:
        return FormationBatch((), tuple(findings + [dict(kind='task_contract', status='Unknown',
                                  reason='unsupported_or_ambiguous_public_instruction')]))
    # Conservatively support the existing natural Spotify grammar only. DSL and
    # ALFWorld remain supported by the core but not automatic trajectory formation.
    match = re.fullmatch(r'Follow all artists of all ([a-z]+)-genre songs in any of my playlists on Spotify\.', source.content)
    if not match:
        return FormationBatch((), tuple(findings + [dict(kind='task_directive', status='Unknown', reason='no_safe_template_rule')]))
    evidence = []
    def cite(target, start=0, end=None):
        end = len(source.content) if end is None else end
        eid = 'e' + str(len(evidence))
        evidence.append(dict(id=eid, target=target, source_id=source.id, source_hash=source.digest(),
                             start=start, end=end, quote=source.content[start:end]))
        return [eid]
    slots = {'genre': dict(type='text', binding='current_instruction', historical_value=match[1],
                           evidence=cite('slot.genre'))}
    contract = {f.path: dict(value='$genre' if f.path == 'selection.genre' else f.value,
                            evidence=cite('contract.' + f.path, f.start, f.end)) for f in parsed.facts}
    template = source.content[:match.start(1)] + '$genre' + source.content[match.end(1):]
    proposal = dict(schema_version='csem-0.1-offline', id='directive_' + digest(source.digest())[:24],
                    version=1, domain=domain, intent='public_task_directive', slots=slots, contract=contract,
                    strategy_units=[dict(id='directive', text=template, requires=list(contract), slots=['genre'],
                                         evidence=cite('unit.directive'), validation_status='unknown')],
                    evidence=evidence, pitfalls=[], outcome=dict(public_proxy='unknown', official_label_available_to_memory=False),
                    lineage=dict(source_task_ids=[source.task_id], source_hashes=[source.digest()], parent_versions=[]), state='candidate')
    entry, report = form(proposal, trajectory.view)
    findings.append(dict(kind='task_directive', status=report.status,
                         reason='Verbatim parameterized task directive; NOT learned operational strategy',
                         forbidden_transfer='historical genre rebound; no IDs, credentials, tool arguments or answers extracted'))
    return FormationBatch((entry,), tuple(findings))
