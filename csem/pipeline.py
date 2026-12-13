"""Offline end-to-end orchestration. No benchmark or model imports."""
from dataclasses import asdict
import json
from time import perf_counter

from .adaptation import CONFIGS, adapt, pack
from .extraction import form_candidates
from .schema import canonical, digest, require
from .store import MemoryBank


def replay(history, current, *, token_budget, count_tokens, byte_budget, config=CONFIGS[0]):
    """One historical trajectory, task-start current view; isolated bank each call.

    Tokens use the caller's tokenizer; offline tests use UTF-8 byte count as a
    deliberately conservative surrogate, explicitly not provider token usage.
    """
    ledger = {}
    def timed(name, function):
        start = perf_counter()
        result = function()
        ledger[name + '_seconds'] = perf_counter() - start
        return result
    batch = timed('formation_and_evidence', lambda: form_candidates(history))
    task_id = history.view.get(history.task_source_id).task_id
    bank = MemoryBank('offline_replay', frozenset({task_id}), byte_budget)
    timed('storage_write', lambda: [bank.write(e, history.view) for e in batch.entries])
    before = bank.digest()
    # Deterministic complete candidate retrieval, separately timed from adaptation.
    candidates = timed('retrieval', bank.candidates)
    results = timed('adaptation_and_compatibility', lambda: tuple(
        adapt(e, history.view, current.view, current.task_source_id, config) for e in candidates))
    context = timed('injection_packing', lambda: pack(results, token_budget, count_tokens))
    require(bank.digest() == before, 'Frozen replay mutated memory')
    wire = bank.snapshot()
    referenced = {r['source_id'] for e in candidates for r in e.data['evidence']}
    active_provenance = [p for p in history.provenance if p['source_id'] in referenced]
    memory_unit = canonical(dict(bank=json.loads(wire), provenance=active_provenance))
    # The origin mapping needed to trace a source back to the host record is
    # persistent memory overhead too, not a free external provenance archive.
    require(len(memory_unit.encode()) <= byte_budget, 'Storage envelope budget exceeded; no injection')
    ledger.update(model_calls=0, billed_input_tokens=0, billed_output_tokens=0, paid_cost_usd=0,
                  formation_source_bytes=sum(len(s.content.encode()) for s in history.view.sources),
                  formation_proposal_bytes=sum(len(e.to_json().encode()) for e in batch.entries),
                  retrieval_candidates=len(candidates), storage_snapshot_bytes=len(wire.encode()),
                  active_memory_envelope_bytes=len(memory_unit.encode()),
                  injection_count=count_tokens(context) if context else 0,
                  token_budget=token_budget, tokenizer='caller_supplied', storage_budget=byte_budget)
    ledger['transient_candidate_summary_bytes'] = len(canonical(list(batch.findings)).encode())
    ledger['provenance_audit_bytes'] = len(canonical(list(history.provenance)).encode())
    ledger['local_stage_seconds_sum'] = sum(v for k, v in ledger.items() if k.endswith('_seconds'))
    return dict(config=config.name, context=context, continue_base_agent=True,
                decisions=[asdict(d) for r in results for d in r.decisions],
                formation_findings=list(batch.findings), entries=[e.data for e in batch.entries],
                provenance=list(history.provenance), omitted_steps=list(history.omitted_steps),
                snapshot_hash=before, memory_unit_hash=digest(json.loads(memory_unit)), costs=ledger,
                pipeline_status='completed' if candidates else 'Unknown:no_verified_candidate')
