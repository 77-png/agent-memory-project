"""Non-invasive glue for the frozen v11.1 lifecycle.

No AppWorld/model import occurs here. Production dependencies are injected;
offline tests use stubs. Official evaluation is deliberately last and its
return value has no path to memory formation.
"""
from dataclasses import dataclass
import ast
import hashlib
import inspect
import json
from pathlib import Path

from csem.appworld_adapter import CSEMAppWorldAdapter, RuntimeConfig
from csem.schema import canonical, require
from csem.benchmark import EpisodeEnvelope
from .metering import BudgetLedger, Usage


@dataclass(frozen=True)
class FrozenV11Audit:
    agent_sha256: str
    runner_sha256: str
    learning_sha256: str
    prompt_sha256: str
    solve_signature: tuple[str, ...]
    checks: dict


def _sha(data): return hashlib.sha256(data).hexdigest()


def audit_frozen_v11(root):
    root=Path(root); base=root/'experiments/memory_benchmark_v11'
    paths={k:base/f for k,f in {'agent':'agent.py','runner':'runner.py','learning':'learning.py'}.items()}
    raw={k:p.read_bytes() for k,p in paths.items()}; text={k:v.decode('utf-8') for k,v in raw.items()}
    tree=ast.parse(text['agent']); solve=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='solve')
    prompt=next(x.value.value for x in tree.body if isinstance(x,ast.Assign) and
                any(isinstance(t,ast.Name) and t.id=='PROMPT' for t in x.targets) and isinstance(x.value,ast.Constant))
    positions={needle:text['runner'].find(needle) for needle in
        ('episode,solve_seconds=solve(', 'learning_view(episode', 'memory.propose(', 'evaluator(task,experiment)', 'memory.commit()')}
    checks={
      'solve_signature_exact':tuple(x.arg for x in solve.args.args)==('world','memory','llm','config'),
      'retrieval_inside_standard_react':"memory.retrieve_audited(public['instruction'],clip)" in text['agent'],
      'actor_view_before_memory_update_before_evaluator':0 <= positions['learning_view(episode'] < positions['memory.propose('] < positions['evaluator(task,experiment)'],
      'official_score_not_argument_to_memory':"memory.propose(view,view_audit,llm,clip)" in text['runner'],
      'commit_after_evaluator_health_check':positions['evaluator(task,experiment)'] < positions['memory.commit()'],
      'credential_scrubber_present':"[credential redacted]" in text['learning'] and "captured_returns_forwarded=False" in text['learning']}
    require(all(checks.values()),'Frozen v11 contract mismatch')
    return FrozenV11Audit(_sha(raw['agent']),_sha(raw['runner']),_sha(raw['learning']),
                          _sha(prompt.encode()),tuple(x.arg for x in solve.args.args),checks)


from baselines.trajectory_memory import METHOD as TRAJECTORY_MEMORY, TrajectoryMemory

from .m10_e_logging import measure_retrieval


class ProductionMemoryHook:
    """Exact v11 retrieval hook plus end-of-task actor-view update."""
    def __init__(self,owner,method,count_tokens,ledger,memory_tokens=4000,parser_binding=None):
        if method == TRAJECTORY_MEMORY:
            self.adapter = TrajectoryMemory(owner, count_tokens, memory_tokens)
        else:
            self.adapter=CSEMAppWorldAdapter(owner,RuntimeConfig(method,memory_context_tokens=memory_tokens),count_tokens,
                                         parser_binding)
        self.ledger=ledger; self.method=method
        self._trusted=[]

    def retrieve_audited(self,instruction,clip=None):
        return measure_retrieval(self.adapter.retrieve_audited, instruction, clip)

    def update_actor_view(self,envelope,namespace,task_id):
        # Normalize through the environment-neutral envelope, then reconstruct
        # the exact trusted CSEM trajectory.  The round trip is parity-tested;
        # no evaluator fields or additional observations are introduced.
        normalized=EpisodeEnvelope.from_appworld_learning_view(envelope,namespace)
        trajectory=normalized.to_bridged()
        if self.method == TRAJECTORY_MEMORY:
            result = self.adapter.update(normalized)
            if result["embedding_operations"]:
                self.ledger.record(Usage("embedding", task_id, self.method,
                    latency_seconds=result["embedding_seconds"], model=result["embedding_model"]))
        else:
            result=self.adapter.update(trajectory)
            self._trusted.append(trajectory)
        size=len(self.adapter.snapshot().encode())
        for role in ('formation','update','storage'):
            self.ledger.record(Usage(role,task_id,self.method,storage_bytes=size))
        return result,trajectory


def mock_v11_lifecycle(*,task_id,instruction,hook,solve_stub,learning_view_stub,evaluator_stub):
    """Retrieval -> ReAct -> actor-view -> formation -> snapshot -> evaluator."""
    before=hook.adapter.snapshot(); before_rows=len(hook.ledger.rows); before_trusted=tuple(hook._trusted)
    try:
        context,audit=hook.retrieve_audited(instruction)
        hook.ledger.record(Usage('retrieval',task_id,hook.method,input_tokens=len(instruction)))
        hook.ledger.record(Usage('adaptation',task_id,hook.method))
        hook.ledger.record(Usage('injection',task_id,hook.method,input_tokens=len(context)))
        episode,actor_messages,usage=solve_stub(instruction,context)
        hook.ledger.record(Usage('generator',task_id,hook.method,**usage))
        envelope=learning_view_stub(episode,actor_messages)
        formation,trajectory=hook.update_actor_view(envelope,'m6-production-mock',task_id)
        snapshot=hook.adapter.snapshot()
        # Evaluator sees only a detached episode, after snapshot formation.
        score=evaluator_stub(json.loads(canonical(episode)))
        hook.ledger.record(Usage('official_evaluation',task_id,hook.method))
        return {'audit':audit,'formation':formation,'snapshot':json.loads(snapshot),
                'snapshot_hash':hook.adapter.snapshot_hash(),'score_report_only':score,
                'record_hash':trajectory.record_hash,'continue_base_agent':audit['continue_base_agent']}
    except Exception:
        hook.adapter=CSEMAppWorldAdapter.restore(before,hook.adapter.owner,hook.adapter.config,
            hook.adapter.count_tokens,before_trusted,hook.adapter.parser_binding)
        hook._trusted=list(before_trusted)
        hook.ledger.rows=hook.ledger.rows[:before_rows]
        raise
