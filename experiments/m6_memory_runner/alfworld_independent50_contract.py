"""Independent 50-task contract validation; no authorization or execution side effects.

This module is deliberately not wired to the 100-task production entry point.
Passing this validator is necessary, not sufficient, for production readiness.
"""
from __future__ import annotations
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from csem.schema import require

METHODS = ('No Memory', 'Basic Strategy Memory', 'CSEM Full')
VERSION = 'alfworld-independent50-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_contract(plan, dataset_path, *, dataset_sha256, repo_root, required_sources):
    require(plan.get('contract_version') == VERSION, 'Wrong contract version')
    require(plan.get('dataset_sha256') == dataset_sha256 and digest(dataset_path) == dataset_sha256, 'Dataset hash binding mismatch')
    dataset = json.loads(Path(dataset_path).read_text(encoding='utf-8'))
    tasks = dataset.get('tasks', [])
    ids = [row.get('task_id') for row in tasks]
    require(len(tasks) == 50 and len(set(ids)) == 50 and all(isinstance(x,str) and x for x in ids), 'Expected 50 distinct task identities')
    require(all(r.get('category') == 'alf_state_transform' and r.get('split') in ('valid_seen','valid_unseen') for r in tasks), 'Task category or split mismatch')
    for key in ('gamefile_sha256', 'trajectory_sha256', 'initial_state_sha256'):
        require(all(isinstance(r.get(key), str) and len(r[key]) == 64 and all(c in '0123456789abcdef' for c in r[key]) for r in tasks), 'Missing or malformed '+key)
    require(len({r['gamefile_sha256'] for r in tasks}) == 50, 'Gamefile alias in task set')
    require(plan.get('task_order') == ids and plan.get('task_count') == 50, 'Task identity/order mismatch')
    require(tuple(plan.get('methods', ())) == METHODS and plan.get('planned_executions') == 150, 'Method/order/count mismatch')
    require(plan.get('seed') == 0 and plan.get('execution_order') == 'method_major', 'Seed/order mismatch')
    require(plan.get('memory_initialization') == 'independent_empty_store_per_method' and plan.get('protocol') == 'sequential_online_prequential', 'Memory protocol mismatch')
    for field in ('actor_visible_formation_only','no_future_task_access','no_cross_method_sharing','no_historical_memory_import'):
        require(plan.get(field) is True, 'Missing mandatory memory policy: '+field)
    require(plan.get('automatic_retries') is False, 'Automatic retries forbidden')
    limits=plan.get('limits',{})
    require(tuple(limits.get(k) for k in ('max_steps','calls_per_task','calls_per_method','calls_experiment')) == (64,64,3200,9600), 'Call limits mismatch')
    require(tuple(Decimal(str(limits.get(k))) for k in ('usd_per_task','usd_per_method','usd_experiment')) == (Decimal('0.05'),Decimal('2.50'),Decimal('7.50')), 'Budget mismatch')
    require(limits.get('max_output_tokens')==512 and tuple(Decimal(str(limits.get(k))) for k in
        ('input_usd_per_million','cached_input_usd_per_million','output_usd_per_million')) ==
        (Decimal('0.3'),Decimal('0.006'),Decimal('1.2')), 'Output or peak price contract mismatch')
    sources=plan.get('source_hashes',{})
    require(bool(required_sources) and set(sources) == set(required_sources), 'Incomplete source closure')
    root=Path(repo_root).resolve()
    for name, expected in sources.items():
        path=(root/name).resolve()
        require(path.is_relative_to(root) and path.is_file() and digest(path)==expected, 'Source hash mismatch: '+name)
    require(plan.get('real_execution_authorized') is False and plan.get('authorization') is None, 'Candidate must be unauthorized')
    return tuple(ids)


def verify_approval_bytes(approval_bytes, *, expected_approval_sha256, candidate_sha256):
    """Validate supplied bytes only; this does not attest the identity of the author."""
    require(hashlib.sha256(approval_bytes).hexdigest() == expected_approval_sha256, 'Approval byte hash mismatch')
    text=approval_bytes.decode('utf-8', errors='strict')
    require(candidate_sha256 in text and all(x in text for x in ('$0.05','$2.50','$7.50')), 'Approval scope incomplete')
    return True


class OrderedExecutionGuard:
    """Reject wrong method, task order and duplicate start within this process."""
    def __init__(self, task_ids):
        require(len(task_ids)==50 and len(set(task_ids))==50, 'Invalid task order')
        self.expected=tuple((method,task) for method in METHODS for task in task_ids)
        self.position=0

    def claim_next(self, method, task_id):
        require(self.position < len(self.expected) and self.expected[self.position] == (method,task_id), 'Duplicate or out-of-order execution')
        self.position += 1
