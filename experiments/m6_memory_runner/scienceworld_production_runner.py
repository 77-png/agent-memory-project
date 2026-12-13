"""Minimal ScienceWorld Production control plane with injected dependencies.

Memory semantics remain dependency-injected; this module does not duplicate
CSEM.  It owns the shared lifecycle, action safety, budget, rollback and result
shape used by all three methods.
"""
from experiments.m6_memory_runner.m10_e_logging import measure
from copy import deepcopy
import os
import hashlib
import json
import re
from .scienceworld_deepseek import (
    CONTEXT_TOKENS, ScienceWorldProviderResponseFailure, ScienceWorldProviderUsageFailure,
    conservative_input_token_bound, render_prompt,
)

from csem.schema import SchemaError, require
from .alfworld_production_runner import HardBudget, ProviderUsage, RunnerLimits

from baselines.trajectory_memory import METHOD as TRAJECTORY_MEMORY, TrajectoryMemory

from .reasoningbank_glue import RB_METHOD, EmbodiedReasoningBank

METHODS=("No Memory","Basic Strategy Memory","CSEM Full")
DISALLOWED_META_ACTIONS=frozenset(("reset task", "restart task", "quit", "exit"))

def sanitized_exception_message(error):
    message=" ".join(str(error).split())
    secret=os.environ.get("DEEPSEEK_API_KEY")
    if secret:
        message=message.replace(secret,"[REDACTED]")
    message=re.sub(r"(?i)\bBearer\s+\S+","Bearer [REDACTED]",message)
    message=re.sub(r"(?i)(api[_ -]?key|authorization)(\s*[:=]\s*)[^\s,;]+",
                   r"\1\2[REDACTED]",message)
    return message[:500]

def actor_actions(actions):
    """Remove episode-control commands equally for every research method."""
    return tuple(action for action in actions if action.strip().lower() not in DISALLOWED_META_ACTIONS)

class ScienceWorldProductionRunner:
    _extended_update = False
    _defer_update_until_close = False
    _freeze_memory = False

    def _step_memory(self, task, actions, context, row):
        return context

    def _update_memory(self, task, envelope, row):
        formed = measure("formation", self.memory.update, task, envelope)
        updated = dict(row["memory"])
        for key in ("formation", "storage_added"):
            updated[key] += formed.get(key, 0)
        self._journal({"event":"memory_update","task_id":task["task_id"],"seed":0,
            "method":self.method,"memory":updated,"formation_result":dict(formed)})
        row["memory"] = updated

    def __init__(self, *, method, adapter_factory, provider, memory, budget, max_steps=64,
                 count_tokens=None,model_id="deepseek-flash",max_output_tokens=512,
                 context_tokens=CONTEXT_TOKENS,journal=None):
        require(method in (*METHODS, TRAJECTORY_MEMORY, RB_METHOD) and callable(adapter_factory),"Invalid ScienceWorld runner")
        require(callable(getattr(provider,"complete",None)),"Invalid injected provider")
        require(max_output_tokens==budget.limits.max_output_tokens,
                "ScienceWorld output limit and budget reservation mismatch")
        self.method,self.adapter_factory,self.provider,self.memory,self.budget=method,adapter_factory,provider,memory,budget
        if method == RB_METHOD:
            require(isinstance(memory, EmbodiedReasoningBank) and not memory.bank.entries,
                    "ReasoningBank requires an independent empty bank")
            budget.bind_shared_ledger(memory.ledger)
            self._defer_update_until_close = True
        if method == TRAJECTORY_MEMORY:
            require(isinstance(memory, TrajectoryMemory) and not memory.rows,
                    "Trajectory Memory requires an independent empty bank")
            self._defer_update_until_close = True
        self.max_steps=max_steps;self.results=[]
        self.count_tokens=count_tokens or (lambda text:len(text.encode("utf-8")))
        self.model_id=model_id;self.max_output_tokens=max_output_tokens;self.context_tokens=context_tokens
        require(journal is None or callable(journal),"Invalid ScienceWorld journal")
        self.journal=journal

    def _journal(self,event):
        if self.journal is not None:self.journal(event)

    @staticmethod
    def _apply_usage(row,usage,observation):
        actual=observation["actual_modeled_cost_usd"]
        row["actor_calls"]+=1;row["input_tokens"]+=usage.input_tokens
        row["output_tokens"]+=usage.output_tokens
        row["cached_input_tokens"]+=usage.cached_input_tokens
        row["reasoning_tokens"]+=usage.reasoning_tokens
        row["provider_latency_seconds"]+=usage.latency_seconds
        row["known_api_cost_usd"]+=actual
        if row["api_cost_usd"] is not None:
            row["api_cost_usd"]+=actual

    def _account_usage(self,reservation,usage,row,before_event,memory_before,response_id=None):
        observation=self.budget.describe_usage(reservation,usage)
        observation["provider_response_id"]=response_id
        self._apply_usage(row,usage,observation)
        try:
            self.budget.persist_usage_observation(observation)
        except Exception as exc:
            message=sanitized_exception_message(exc)
            row["failure_reason"]="provider_usage_persistence_failure"
            row["failure_class"]="system_integrity_failure"
            row["termination_reason"]="provider_usage_persistence_failure"
            row["halt_experiment"]=True
            row["usage_persistence_error"]=message
            self._journal({**before_event,"event":"provider_usage_persistence_failed",
                "provider_response_id":response_id,"usage":observation,
                "sanitized_exception_message":message,"memory":dict(row["memory"])})
            raise RuntimeError("Provider usage could not be durably recorded") from exc
        try:
            settled=self.budget.settle(reservation,usage)
        except Exception as exc:
            message=sanitized_exception_message(exc)
            budget_overrun=(isinstance(exc,SchemaError)
                and str(exc)=="Provider usage exceeded pre-request reservation")
            row["failure_reason"]=("provider_usage_exceeded_reservation" if budget_overrun
                                   else "provider_usage_settlement_failure")
            row["failure_class"]="system_integrity_failure"
            row["termination_reason"]="provider_usage_settlement_failure"
            row["halt_experiment"]=True
            row["usage_settlement_status"]="rejected"
            row["usage_settlement_error"]=message
            outcome={"event":"usage_settlement_failed","task_id":row["task_id"],
                "method":self.method,"request_id":reservation["request_id"],
                "provider_response_id":response_id,"usage":observation,
                "settlement_status":"rejected","failure_reason":row["failure_reason"],
                "error_type":type(exc).__name__,"sanitized_exception_message":message,
                "memory":dict(row["memory"])}
            self._journal({**before_event,**outcome})
            self.budget.persist_usage_settlement_failure(observation,
                error_type=type(exc).__name__,error_message=message)
            raise RuntimeError(message or row["failure_reason"]) from exc
        try:
            self.budget.persist_usage_settlement_success(observation)
        except Exception as exc:
            message=sanitized_exception_message(exc)
            row["failure_reason"]="provider_usage_settlement_audit_failure"
            row["failure_class"]="system_integrity_failure"
            row["termination_reason"]="provider_usage_settlement_audit_failure"
            row["halt_experiment"]=True
            row["usage_settlement_status"]="settled_audit_incomplete"
            row["usage_settlement_error"]=message
            self._journal({**before_event,"event":"usage_settlement_audit_failed",
                "provider_response_id":response_id,"usage":observation,
                "settlement_status":"settled_audit_incomplete",
                "sanitized_exception_message":message,"memory":dict(row["memory"])})
            raise RuntimeError("Provider usage settlement outcome could not be durably recorded") from exc
        row["usage_settlement_status"]="settled"
        return settled

    def run_task(self, task):
        if self.method == RB_METHOD and self.memory.halted:
            raise RuntimeError("ReasoningBank stream stopped after unknown usage")
        before=deepcopy(self.memory.snapshot()); adapter=self.adapter_factory(); handle=None
        pending_update = None
        task_failure_journaled=False
        row={"method":self.method,"task_id":task["task_id"],"status":"failed","actor_calls":0,
             "submitted_actions":0,"invalid_actions":0,"native_moves":None,
             "world_steps":0,"official_success":None,"native_score":None,"world_close":False,
             "input_tokens":0,"output_tokens":0,"cached_input_tokens":0,"reasoning_tokens":0,
             "provider_latency_seconds":0.0,"known_api_cost_usd":0.0,"api_cost_usd":0.0,
             "api_cost_accounting":"provider_usage_at_manifest_peak_rates",
             "usage_settlement_status":"no_provider_usage",
             "halt_experiment":False,"usage_uncertain":False,
             "memory":{"formation":0,"storage_added":0,"retrieval":0,"compatible":0,
                       "conflict":0,"unknown":0,"injection":0,"injection_tokens":0}}
        try:
            handle=adapter.open_task(task["task_id"],0,self.method.replace(" ","_")+":"+task["task_id"])
            observation=adapter.reset(handle)
            expected_goal_hash=task.get('public_goal_sha256')
            if expected_goal_hash is not None and hashlib.sha256(handle.state['goal'].encode('utf8')).hexdigest()!=expected_goal_hash:
                row['halt_experiment']=True
                raise SchemaError('Native public goal hash mismatch')
            initial_actions=actor_actions(adapter.admissible_actions(handle))
            self._journal({'event':'native_initial_state','task_id':task['task_id'],'method':self.method,
                'requested_protocol_seed':0,'native_seed_applied':getattr(handle.owner,'native_seed_applied',None),
                'observation':observation,'observation_sha256':hashlib.sha256(observation.encode('utf8')).hexdigest(),
                'admissible_actions':list(initial_actions),
                'admissible_actions_sha256':hashlib.sha256(json.dumps(list(initial_actions),ensure_ascii=False,separators=(',',':')).encode('utf8')).hexdigest(),
                'world_state_equality_claimed':False})
            runtime_task={**task,"public_goal":handle.state["goal"],
                          "task_name":task.get("task_name",task["task_id"].rsplit(":",1)[0])}
            context,audit=measure("retrieval", self.memory.retrieve, runtime_task)
            row["memory"].update(audit)
            self._journal({"event":"memory_retrieval","task_id":task["task_id"],
                "seed":0,"method":self.method,"memory":dict(audit)})
            for step_index in range(1,self.max_steps+1):
                actions=actor_actions(adapter.admissible_actions(handle))
                require(bool(actions), "No safe ScienceWorld actions")
                context = self._step_memory(runtime_task, actions, context, row)
                prompt,action_map=render_prompt(runtime_task["public_goal"],observation,context,actions)
                estimated_input_tokens=self.count_tokens(prompt)
                require(type(estimated_input_tokens) is int and estimated_input_tokens>=0,
                        "Invalid ScienceWorld token estimate")
                input_tokens=max(estimated_input_tokens,conservative_input_token_bound(prompt))
                require(input_tokens+self.max_output_tokens<=self.context_tokens,"ScienceWorld context limit exceeded")
                reservation=self.budget.reserve(task["task_id"],self.method,input_tokens)
                before_event={"event":"request_reserved","task_id":task["task_id"],"seed":0,
                    "method":self.method,"step_index":step_index,"observation_before":observation,
                    "admissible_actions_before":list(actions),"request_id":reservation["request_id"],
                    "estimated_input_tokens":estimated_input_tokens,
                    "input_tokens_reserved":input_tokens,
                    "output_tokens_reserved":reservation["reserved_output_tokens"],
                    "reserved_usd":reservation["reserved_usd"]}
                self._journal(before_event)
                try:
                    response=measure("actor_turn", self.provider.complete, task=task,observation=observation,actions=actions,memory=context,
                        prompt=prompt,action_map=action_map,model=self.model_id,max_output_tokens=self.max_output_tokens)
                except ScienceWorldProviderResponseFailure as exc:
                    settled=self._account_usage(reservation,exc.usage,row,before_event,before,
                                                exc.provider_response_id)
                    row["failure_reason"]=exc.reason;row["termination_reason"]="provider_output_failure"
                    row["failure_class"]=exc.failure_class
                    row["failed_response"]={**exc.response_diagnostics,
                        "request_id":reservation["request_id"],
                        "provider_response_id":exc.provider_response_id,
                        "native_action_submitted":False}
                    self._journal({**before_event,"event":"step_failed","failure_reason":exc.reason,
                        "response_diagnostics":row["failed_response"],
                        "provider_response_id":exc.provider_response_id,"selected_action":None,
                        "native_executed_action":None,"native_action_valid":None,
                        "returned_observation":None,"native_score":None,"terminated":False,
                        "usage_status":"settled","usage":{"input_tokens":exc.usage.input_tokens,
                            "output_tokens":exc.usage.output_tokens,"cached_input_tokens":exc.usage.cached_input_tokens,
                            "reasoning_tokens":exc.usage.reasoning_tokens,"latency_seconds":exc.usage.latency_seconds},
                        "settled_cost_usd":settled["actual_usd"],"memory":dict(row["memory"])})
                    self.memory.restore(before);break
                except BaseException as exc:
                    row["failure_reason"]="provider_transport_or_usage_unknown"
                    row["termination_reason"]="provider_failure_unknown_usage"
                    row["failure_class"]="system_integrity_failure"
                    row["usage_uncertain"]=True;row["api_cost_usd"]=None
                    row["usage_settlement_status"]="unknown";row["halt_experiment"]=True
                    if isinstance(exc,ScienceWorldProviderUsageFailure):
                        row["failed_response"]={**exc.response_diagnostics,
                            "request_id":reservation["request_id"],
                            "provider_response_id":exc.provider_response_id,
                            "native_action_submitted":False}
                    self._journal({**before_event,"event":"step_failed","failure_reason":row["failure_reason"],
                        "error_type":type(exc).__name__,"selected_action":None,
                        "response_diagnostics":row.get("failed_response"),
                        "native_action_submitted":False,
                        "sanitized_exception_message":sanitized_exception_message(exc),
                        "native_executed_action":None,"native_action_valid":None,
                        "returned_observation":None,"native_score":None,"terminated":False,
                        "usage_status":"unknown","usage":None,"settled_cost_usd":None,
                        "memory":dict(row["memory"])})
                    self.memory.restore(before)
                    if isinstance(exc,(KeyboardInterrupt,SystemExit)):raise
                    break
                usage=response.get("usage") if isinstance(response,dict) else None
                if usage is None:
                    row["failure_reason"]="missing_provider_usage"
                    row["termination_reason"]="provider_failure_unknown_usage"
                    row["failure_class"]="system_integrity_failure"
                    row["usage_uncertain"]=True;row["api_cost_usd"]=None
                    row["usage_settlement_status"]="unknown";row["halt_experiment"]=True
                    self._journal({**before_event,"event":"step_failed","failure_reason":row["failure_reason"],
                        "selected_action":None,"native_executed_action":None,"native_action_valid":None,
                        "sanitized_exception_message":"Provider usage missing",
                        "returned_observation":None,"native_score":None,"terminated":False,
                        "usage_status":"unknown","usage":None,"settled_cost_usd":None,
                        "memory":dict(row["memory"])})
                    self.memory.restore(before);break
                settled=self._account_usage(reservation,usage,row,before_event,before,
                                            response.get("provider_response_id"))
                action=response["action"]
                if action not in actions:
                    row["invalid_actions"]+=1;row["failure_reason"]="invalid_action"
                    row["invalid_action_stage"]="provider_action_mapping"
                    row["termination_reason"]="provider_action_failure"
                    self._journal({**before_event,"event":"step_failed",
                        "failure_reason":row["failure_reason"],"provider_response_id":response.get("provider_response_id"),
                        "response_diagnostics":response.get("response_diagnostics"),
                        "native_action_submitted":False,
                        "selected_action":action,"native_executed_action":None,"native_action_valid":None,
                        "returned_observation":None,"native_score":None,"terminated":False,
                        "usage_status":"settled","usage":{"input_tokens":usage.input_tokens,
                            "output_tokens":usage.output_tokens,"cached_input_tokens":usage.cached_input_tokens,
                            "reasoning_tokens":usage.reasoning_tokens,"latency_seconds":usage.latency_seconds},
                        "settled_cost_usd":settled["actual_usd"],"memory":dict(row["memory"])})
                    self.memory.restore(before);break
                self._journal({**before_event,"event":"native_action_dispatch",
                    "provider_response_id":response.get("provider_response_id"),
                    "response_diagnostics":response.get("response_diagnostics"),"selected_action":action})
                step=measure("environment_step", adapter.step, handle, action);row["submitted_actions"]+=1;row["world_steps"]+=1;observation=step.observation
                self._journal({**before_event,"event":"step_executed",
                    "provider_response_id":response.get("provider_response_id"),"selected_action":action,
                    "response_diagnostics":response.get("response_diagnostics"),"native_action_submitted":True,
                    "native_executed_action":action,"native_action_valid":step.valid,
                    "returned_observation":step.observation,"native_score":step.score,
                    "native_reward":step.reward,"terminated":step.done,"usage_status":"settled",
                    "usage":{"input_tokens":usage.input_tokens,"output_tokens":usage.output_tokens,
                        "cached_input_tokens":usage.cached_input_tokens,"reasoning_tokens":usage.reasoning_tokens,
                        "latency_seconds":usage.latency_seconds},"settled_cost_usd":settled["actual_usd"],
                    "memory":dict(row["memory"])})
                if step.valid is False:
                    row["invalid_actions"]+=1;row["failure_reason"]="invalid_action"
                    row["invalid_action_stage"]="native_step_validation"
                    row["termination_reason"]="native_invalid_action"
                    self.memory.restore(before);break
                if step.done:
                    evaluation=adapter.task_success(task["task_id"],handle.run_id)
                    row["official_success"]=evaluation.success;row["native_score"]=step.score
                    row["status"]="completed"
                    row["termination_reason"]="native_success" if evaluation.success else "native_terminal_failure"
                    break
            if row["status"] != "completed" and "failure_reason" not in row:
                row["failure_reason"]="step_limit";row["termination_reason"]="runner_step_limit"
            eligible = row["status"] == "completed" or (
                self._extended_update and row["termination_reason"] == "runner_step_limit"
                and row["world_steps"] == self.max_steps)
            if eligible and not self._freeze_memory:
                envelope=adapter.to_episode_envelope(handle)
                if self._defer_update_until_close:
                    pending_update = (runtime_task, envelope)
                else:
                    self._update_memory(runtime_task, envelope, row)
            else:
                self.memory.restore(before)
        except BaseException as exc:
            self.memory.restore(before);row["failure_reason"]=row.get("failure_reason") or type(exc).__name__
            row["termination_reason"]=row.get("termination_reason") or "execution_exception"
            try:
                self._journal({"event":"task_failed","task_id":task["task_id"],"seed":0,
                "method":self.method,"error_type":type(exc).__name__,"failure_reason":row["failure_reason"],
                "failure_class":row.get("failure_class"),
                "sanitized_exception_message":sanitized_exception_message(exc),
                "usage_uncertain":row["usage_uncertain"],"api_cost_usd":row["api_cost_usd"],
                "memory_rolled_back":self.memory.snapshot()==before})
                task_failure_journaled=True
            except BaseException:row["halt_experiment"] = True
            if isinstance(exc,(KeyboardInterrupt,SystemExit)):raise
        finally:
            if row["status"]!="completed" and not task_failure_journaled and pending_update is None:
                try:self._journal({"event":"task_failed","task_id":task["task_id"],"seed":0,
                    "method":self.method,"error_type":row.get("failure_class","task_failure"),
                    "failure_reason":row.get("failure_reason"),
                    "failure_class":row.get("failure_class"),
                    "usage_uncertain":row["usage_uncertain"],"api_cost_usd":row["api_cost_usd"],
                    "memory_rolled_back":self.memory.snapshot()==before})
                except BaseException:row["halt_experiment"] = True
            if handle is not None:
                row["native_moves"]=getattr(handle,"state",{}).get("native_moves")
                close_error=None
                try: adapter.close(handle);row["world_close"]=handle.closed
                except BaseException as exc:
                    row["world_close"]=False;close_error=type(exc).__name__
                    row["close_failure_reason"]=close_error
                    if row["status"]=="completed":
                        row["status"]="failed";row["failure_reason"]="world_close_failed"
                        row["termination_reason"]="world_close_failed"
                try:self._journal({"event":"world_close","task_id":task["task_id"],"seed":0,
                    "method":self.method,"close_attempted":True,"close_succeeded":row["world_close"],
                    "close_error_type":close_error})
                except BaseException:
                    row["halt_experiment"] = True
            if pending_update is not None:
                if row["world_close"] and not row["halt_experiment"] and not row["usage_uncertain"]:
                    try:
                        self._update_memory(*pending_update, row)
                    except BaseException as exc:
                        self.memory.restore(before)
                        row.update(status="failed", failure_reason="memory_update_failed",
                                   termination_reason="memory_update_failed", halt_experiment=True)
                        if not isinstance(exc, Exception):
                            raise
                else:
                    self.memory.restore(before)
            if self.method == RB_METHOD:
                row["memory_provider_events"] = self.memory.usage()
                if self.memory.unknown_usage():
                    row["usage_uncertain"] = row["halt_experiment"] = True
                    row["api_cost_usd"] = None
                    row["usage_settlement_status"] = "unknown_memory_usage"
            if row["usage_uncertain"] and self.budget.shared_ledger is not None:
                self.budget.shared_ledger.usage_unknown = True
            row["snapshot"]=self.memory.snapshot();self.results.append(row)
        return row

