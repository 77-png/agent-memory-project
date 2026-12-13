"""Dependency-injected Standard ReAct runner shell; tested with offline stubs.

The runner never imports AppWorld, a model SDK, credentials, or an evaluator.
Future WSL wiring supplies those dependencies. Official evaluation receives an
immutable episode copy only after memory update and its output is never fed to
memory.
"""
from dataclasses import dataclass
import json

from csem.appworld_adapter import CSEMAppWorldAdapter, RuntimeConfig
from csem.schema import canonical, digest, require, SchemaError
from .metering import BudgetLedger, Usage


@dataclass(frozen=True)
class RunnerConfig:
    method: str
    memory_context_tokens: int=4000
    per_task_usd: float=.03
    per_method_usd: float=.10
    total_usd: float=.42
    mock_only: bool=True


class AgentStub:
    def __call__(self,instruction,memory_context):
        return {"termination":"trace_end","output":"mock_agent_completed",
                "memory_seen":bool(memory_context),"input_tokens":len(instruction)+len(memory_context),
                "output_tokens":1,"api_calls":0,"usd":0.0,"latency_seconds":0.0}


class M6Runner:
    def __init__(self,run_id,config,count_tokens=len,agent=None,evaluator=None,ledger=None):
        require(type(run_id) is str and bool(run_id) and isinstance(config,RunnerConfig),"Invalid runner")
        require(config.mock_only,"Real execution requires a separately authorized WSL entry point")
        self.run_id,self.config=run_id,config
        self.owner=run_id+":"+config.method
        self.adapter=CSEMAppWorldAdapter(self.owner,RuntimeConfig(config.method,
            memory_context_tokens=config.memory_context_tokens),count_tokens)
        self.ledger=ledger or BudgetLedger(config.per_task_usd,config.per_method_usd,config.total_usd)
        self.agent=agent or AgentStub(); self.evaluator=evaluator
        self.completed=[]; self.trusted=[]

    def _checkpoint(self): return self.adapter.snapshot(),tuple(self.trusted),tuple(self.completed),len(self.ledger.rows)

    def _rollback(self,checkpoint):
        wire,trusted,completed,nrows=checkpoint
        self.adapter=CSEMAppWorldAdapter.restore(wire,self.owner,self.adapter.config,self.adapter.count_tokens,trusted)
        self.trusted=list(trusted); self.completed=list(completed); self.ledger.rows=self.ledger.rows[:nrows]

    def run_task(self,task_id,instruction,history=None,charge=None):
        """Run a complete mock path. Any parse/meter failure restores pre-task state."""
        require(type(task_id) is str and bool(task_id) and type(instruction) is str and bool(instruction),"Invalid task")
        checkpoint=self._checkpoint()
        try:
            formation={"added":0,"unknown":0}
            if history is not None:
                formation=self.adapter.update(history); self.trusted.append(history)
                self.ledger.record(Usage("formation",task_id,self.config.method,storage_bytes=len(self.adapter.snapshot().encode())))
                self.ledger.record(Usage("update",task_id,self.config.method,storage_bytes=len(self.adapter.snapshot().encode())))
                self.ledger.record(Usage("storage",task_id,self.config.method,storage_bytes=len(self.adapter.snapshot().encode())))
            context,audit=self.adapter.retrieve_audited(instruction)
            self.ledger.record(Usage("retrieval",task_id,self.config.method,input_tokens=len(instruction)))
            self.ledger.record(Usage("adaptation",task_id,self.config.method))
            self.ledger.record(Usage("injection",task_id,self.config.method,input_tokens=len(context)))
            episode=self.agent(instruction,context)
            required={"termination","output","memory_seen","input_tokens","output_tokens","api_calls","usd","latency_seconds"}
            require(type(episode) is dict and set(episode)==required,"Incomplete generator metering")
            usd=float(episode["usd"] if charge is None else charge)
            self.ledger.record(Usage("generator",task_id,self.config.method,
                input_tokens=episode["input_tokens"],output_tokens=episode["output_tokens"],
                api_calls=episode["api_calls"],usd=usd,latency_seconds=float(episode["latency_seconds"])))
            result={"task_id":task_id,"method":self.config.method,"formation":formation,"memory_audit":audit,
                    "episode":episode,"snapshot_hash":self.adapter.snapshot_hash()}
            # Isolation boundary: the evaluator receives a detached copy. Its result
            # is reporting-only and is never supplied to adapter.update().
            if self.evaluator is not None:
                score=self.evaluator(json.loads(canonical(episode)))
                result["official_evaluation_report_only"]=score
                self.ledger.record(Usage("official_evaluation",task_id,self.config.method))
            self.completed.append({"task_id":task_id,"result_hash":digest(result)})
            result["cost_rows"]=self.ledger.summary()
            return result
        except Exception:
            self._rollback(checkpoint)
            raise

    def snapshot(self):
        return canonical({"run_id":self.run_id,"owner":self.owner,"method":self.config.method,
            "memory":json.loads(self.adapter.snapshot()),"completed":self.completed,"usage":self.ledger.summary()})

