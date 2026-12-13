"""Fail-closed ALFWorld Production Agent runner with injected dependencies.

Importing this module performs no I/O, provider initialization, or ALFWorld
import.  Native World and provider factories are bound only after the plan and
task-access policy have passed validation.
"""
from __future__ import annotations
from experiments.m6_memory_runner.m10_e_logging import measure, measure_retrieval

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from time import perf_counter
import uuid

from csem.alfworld_benchmark import ALFWorldBenchmarkAdapter
from csem.alfworld_memory import make_alfworld_placement_memory
from csem.alfworld_state_memory import StateToolEvidence, make_alfworld_state_memory, public_protocol_text
from csem.appworld_adapter import RuntimeConfig
from csem.benchmark import EvaluationRecord
from csem.common_result import CommonTaskResult
from csem.evidence import ActorView, Source
from csem.schema import canonical, digest, require


HELD_OUT_MANIFEST_SHA256 = "e163029268dc01cd19c6d54711327b52490a2f2109f979e8dacc2c03cdd8767d"
METHODS = ("No Memory", "CSEM Full")
from baselines.trajectory_memory import METHOD as TRAJECTORY_MEMORY, TrajectoryMemory

from .reasoningbank_glue import RB_METHOD, EmbodiedReasoningBank

SUPPORTED_METHODS = METHODS + ("CSEM without Compatibility Gate", TRAJECTORY_MEMORY, RB_METHOD)
STATE_FAMILIES = frozenset(("pick_clean_then_place_in_recep",
                            "pick_cool_then_place_in_recep",
                            "pick_heat_then_place_in_recep"))
PLACEMENT_FAMILIES = frozenset(("pick_and_place_simple", "pick_two_obj_and_place"))
PROMPT_TEMPLATE = """You are a frozen-weight ReAct agent acting in ALFWorld.
Task:
{task}

Current observation:
{observation}

Recent public trajectory:
{history}

Current public protocol documentation:
{public_protocol}

Retrieved long-term memory (may be empty; never copy historical entities):
{memory}

Available actions:
{actions}

Choose exactly one action from Available actions. Respond exactly as:
Thought: <brief reasoning>
Action: <exact available action>
"""


class InvalidProviderAction(Exception):
    """Paid response parsed successfully but names no admissible ALFWorld action."""
    def __init__(self, *, raw_content, parsed_action, available_actions, usage):
        super().__init__("Provider action is not admissible")
        self.raw_content = raw_content
        self.parsed_action = parsed_action
        self.available_actions = tuple(available_actions)
        self.usage = usage


class ProviderResponseFailure(Exception):
    """A returned Provider response failed output or integrity validation."""
    def __init__(self, reason, *, failure_class, usage=None):
        super().__init__(reason)
        self.reason = reason
        self.failure_class = failure_class
        self.usage = usage


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_sha256():
    import hashlib
    return hashlib.sha256(PROMPT_TEMPLATE.encode()).hexdigest()


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    split: str
    task_family: str
    category: str
    gamefile_sha256: str
    trajectory_sha256: str
    initial_state_sha256: str
    seed: int

    def __post_init__(self):
        require(self.split in {"train", "valid_train"}, "Production development smoke cannot use held-out split")
        require(self.task_family in STATE_FAMILIES | PLACEMENT_FAMILIES, "Unsupported ALFWorld task family")
        require(self.category in {"alf_placement", "alf_state_transform"}, "Invalid task category")
        require(type(self.seed) is int and type(self.task_id) is str and bool(self.task_id), "Invalid task identity")
        for value in (self.gamefile_sha256, self.trajectory_sha256, self.initial_state_sha256):
            require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "Invalid task file hash")


@dataclass(frozen=True)
class RunnerLimits:
    max_steps: int
    max_output_tokens: int
    calls_per_task: int
    calls_per_method: int
    calls_experiment: int
    usd_per_task: float
    usd_per_method: float
    usd_experiment: float
    input_usd_per_million: float
    cached_input_usd_per_million: float
    output_usd_per_million: float

    def __post_init__(self):
        require(all(type(value) is int and value > 0 for value in
                    (self.max_steps, self.max_output_tokens, self.calls_per_task,
                     self.calls_per_method, self.calls_experiment)), "Invalid call limits")
        require(self.calls_per_task >= self.max_steps, "Task call cap below step cap")
        require(all(type(value) is float and value >= 0 for value in
                    (self.usd_per_task, self.usd_per_method, self.usd_experiment,
                     self.input_usd_per_million, self.cached_input_usd_per_million,
                     self.output_usd_per_million)), "Invalid price/cost limits")


@dataclass(frozen=True)
class ProviderUsage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    reasoning_tokens: int
    latency_seconds: float

    def __post_init__(self):
        require(all(type(value) is int and value >= 0 for value in
                    (self.input_tokens, self.output_tokens, self.cached_input_tokens,
                     self.reasoning_tokens)), "Invalid provider usage")
        require(self.cached_input_tokens <= self.input_tokens
                and self.reasoning_tokens <= self.output_tokens,
                "Inconsistent provider usage")
        require(type(self.latency_seconds) is float and self.latency_seconds >= 0,
                "Invalid provider latency")


@dataclass(frozen=True)
class ActorResponse:
    thought: str
    action: str
    usage: ProviderUsage

    def __post_init__(self):
        require(type(self.thought) is str and type(self.action) is str and bool(self.action),
                "Invalid Actor response")


class HardBudget:
    """Sequential request reservation; no request can be sent before reserve()."""
    def __init__(self, limits):
        require(isinstance(limits, RunnerLimits), "Invalid budget limits")
        self.limits = limits
        self.rows = []
        self.rejections = []
        self.settlement_sink = None
        self.usage_observation_sink = None
        self._settled_requests = set()
        self.shared_ledger = None

    def bind_shared_ledger(self, ledger):
        require(ledger is not None and (self.shared_ledger is ledger or
                (self.shared_ledger is None and not self.rows)), "Shared budget binding drift")
        self.shared_ledger = ledger

    def _actual_cost(self, row):
        return row["actual_usd"]

    def reserve(self, task_id, method, input_tokens):
        require(type(input_tokens) is int and input_tokens >= 0, "Invalid request token estimate")
        maximum = (input_tokens * self.limits.input_usd_per_million
                   + self.limits.max_output_tokens * self.limits.output_usd_per_million) / 1_000_000
        task_rows = [row for row in self.rows if row["task_id"] == task_id and row["method"] == method]
        method_rows = [row for row in self.rows if row["method"] == method]
        checks = {
            "task_calls": len(task_rows) + 1 <= self.limits.calls_per_task,
            "method_calls": len(method_rows) + 1 <= self.limits.calls_per_method,
            "experiment_calls": len(self.rows) + 1 <= self.limits.calls_experiment,
            "task_usd": sum(self._actual_cost(row) for row in task_rows) + maximum <= self.limits.usd_per_task + 1e-12,
            "method_usd": sum(self._actual_cost(row) for row in method_rows) + maximum <= self.limits.usd_per_method + 1e-12,
            "experiment_usd": sum(self._actual_cost(row) for row in self.rows) + maximum <= self.limits.usd_experiment + 1e-12,
        }
        if not all(checks.values()):
            self.rejections.append({"task_id": task_id, "method": method,
                                    "input_tokens": input_tokens, "reserved_usd": maximum,
                                    "checks": checks, "provider_called": False})
            raise RuntimeError("Actor request rejected by hard budget")
        if self.shared_ledger is not None:
            self.shared_ledger.reserve(task_id, method, float(maximum))
        return {"request_id": uuid.uuid4().hex, "task_id": task_id,
                "method": method, "input_tokens": input_tokens,
                "reserved_input_tokens": input_tokens,
                "reserved_output_tokens": self.limits.max_output_tokens,
                "reserved_usd": float(maximum), "checks": checks}

    def _usage_cost(self, usage):
        require(isinstance(usage, ProviderUsage), "Missing provider usage")
        return ((usage.input_tokens - usage.cached_input_tokens) * self.limits.input_usd_per_million
                + usage.cached_input_tokens * self.limits.cached_input_usd_per_million
                + usage.output_tokens * self.limits.output_usd_per_million) / 1_000_000

    def describe_usage(self, reservation, usage):
        require(isinstance(reservation, dict), "Invalid Provider reservation")
        request_id = reservation.get("request_id")
        require(type(request_id) is str and bool(request_id), "Invalid Provider request ID")
        actual = self._usage_cost(usage)
        return {**reservation, **asdict(usage),
                "actual_input_tokens": usage.input_tokens,
                "actual_output_tokens": usage.output_tokens,
                "actual_cached_input_tokens": usage.cached_input_tokens,
                "actual_reasoning_tokens": usage.reasoning_tokens,
                "actual_modeled_cost_usd": float(actual),
                "reservation_discrepancy_usd": float(actual - reservation["reserved_usd"]),
                "settlement_status": "reported_pending_settlement",
                "usage_uncertain": False}

    def persist_usage_observation(self, observation):
        require(isinstance(observation, dict)
                and observation.get("settlement_status") == "reported_pending_settlement",
                "Invalid Provider usage observation")
        if self.usage_observation_sink is not None:
            self.usage_observation_sink({"event": "provider_usage_reported", **observation})

    def persist_usage_settlement_failure(self, observation, *, error_type, error_message):
        require(isinstance(observation, dict), "Invalid Provider usage observation")
        if self.usage_observation_sink is not None:
            self.usage_observation_sink({**observation, "event": "usage_settlement_failed",
                "settlement_status": "rejected", "settlement_error_type": error_type,
                "sanitized_exception_message": error_message})

    def persist_usage_settlement_success(self, observation):
        require(isinstance(observation, dict), "Invalid Provider usage observation")
        if self.usage_observation_sink is not None:
            self.usage_observation_sink({**observation, "event": "usage_settlement_succeeded",
                "settlement_status": "settled"})

    def settle(self, reservation, usage):
        require(isinstance(usage, ProviderUsage), "Missing provider usage")
        request_id = reservation.get("request_id")
        require(type(request_id) is str and request_id not in self._settled_requests,
                "Provider usage already settled for request")
        actual = self._usage_cost(usage)
        require(actual <= reservation["reserved_usd"] + 1e-12,
                "Provider usage exceeded pre-request reservation")
        row = {**reservation, **asdict(usage), "actual_usd": float(actual),
               "actual_modeled_cost_usd": float(actual),
               "reservation_discrepancy_usd": float(actual - reservation["reserved_usd"]),
               "role": "actor", "status": "settled"}
        if self.settlement_sink is not None:
            self.settlement_sink(row)
        if self.shared_ledger is not None:
            self.shared_ledger.record_actor(row)
        self.rows.append(row)
        self._settled_requests.add(request_id)
        return row

    def is_settled(self, reservation):
        return reservation.get("request_id") in self._settled_requests


class TaskAccessPolicy:
    """Validate development tasks against the immutable exposure ledger."""
    def __init__(self, held_out_manifest_path, exposure_ledger_path):
        require(sha256_file(held_out_manifest_path) == HELD_OUT_MANIFEST_SHA256,
                "Held-out Manifest hash mismatch")
        held_out = json.loads(Path(held_out_manifest_path).read_text(encoding="utf-8"))
        require(held_out.get("status") == "FROZEN_NOT_AUTHORIZED"
                and held_out.get("real_execution_authorized") is False,
                "Held-out Manifest authorization drift")
        self.held_out_ids = frozenset(held_out["task_order"])
        self.ledger_sha256 = sha256_file(exposure_ledger_path)
        ledger = json.loads(Path(exposure_ledger_path).read_text(encoding="utf-8"))
        require(isinstance(ledger, list) and len(ledger) == 4027,
                "Exposure Ledger inventory mismatch")
        self.ledger = {row["canonical_id"]: row for row in ledger}
        require(len(self.ledger) == len(ledger), "Duplicate Exposure Ledger identity")

    def validate(self, task):
        require(isinstance(task, TaskSpec), "Invalid task specification")
        require(task.task_id not in self.held_out_ids, "Held-out task access denied")
        source = self.ledger.get(task.task_id)
        require(source is not None, "Task absent from Exposure Ledger")
        require(source["classification"] in {"development_exposed", "historically_exposed"},
                "Task is not approved for development smoke")
        require(source["split"] == task.split and source["task_family"] == task.task_family,
                "Task metadata drift")
        require(all(source[key] == getattr(task, key) for key in
                    ("gamefile_sha256", "trajectory_sha256", "initial_state_sha256")),
                "Task file hash drift")
        return source


class ActorWorldSession:
    """Keep actor affordances separate from sealed evaluator state."""
    def __init__(self, native, session_id=None):
        self.native = native
        self.session_id = session_id or "alf-session-" + uuid.uuid4().hex
        self.actor_actions = ()
        self._sealed = None
        self.closed = False
        self.lifecycle = [{"event": "created", "session_id": self.session_id}]

    def _separate(self, result):
        require(isinstance(result, tuple) and len(result) in (2, 4, 5), "Invalid native World result")
        if len(result) == 2:
            observation, info = result
            rest = None
        else:
            observation, info = result[0], result[-1]
            rest = result
        require(isinstance(info, dict), "World info missing")
        actions = info.get("admissible_commands")
        require(isinstance(actions, (list, tuple)) and all(type(x) is str for x in actions),
                "Admissible action interface missing")
        self.actor_actions = tuple(actions)
        self._sealed = {"won": info.get("won"), "score": info.get("score"),
                        "max_score": info.get("max_score")}
        return observation, rest

    def reset(self):
        self.lifecycle.append({"event": "reset_attempted", "session_id": self.session_id})
        observation, _ = self._separate(self.native.reset())
        self.lifecycle.append({"event": "reset_succeeded", "session_id": self.session_id})
        return observation

    def step(self, action):
        self.lifecycle.append({"event": "step_attempted", "session_id": self.session_id,
                               "step": 1 + sum(x["event"] == "step_succeeded" for x in self.lifecycle)})
        observation, result = self._separate(self.native.step(action))
        self.lifecycle.append({"event": "step_succeeded", "session_id": self.session_id,
                               "terminated": bool(result[2])})
        if len(result) == 4:
            return observation, result[1], result[2], {}
        return observation, result[1], result[2], result[3], {}

    def sealed_evaluation(self):
        require(self._sealed is not None, "No sealed evaluator state")
        require(type(self._sealed.get("won")) is bool, "Official won state unavailable")
        return dict(self._sealed)

    def close(self):
        self.lifecycle.append({"event": "close_attempted", "session_id": self.session_id})
        try:
            value = self.native.close()
            self.closed = True
            self.lifecycle.append({"event": "close_succeeded", "session_id": self.session_id})
            return value
        except BaseException as error:
            self.lifecycle.append({"event": "close_failed", "session_id": self.session_id,
                                   "error_type": type(error).__name__, "error": str(error)})
            raise


class ALFWorldEvaluationBinding:
    def __init__(self, *, simulated=False):
        self.simulated = simulated
        self.audit = []

    def evaluate_after_update(self, session, *, task_id, update_committed, envelope_hash):
        require(update_committed is True, "Evaluation attempted before Memory update")
        sealed = session.sealed_evaluation()
        record = EvaluationRecord(bool(sealed["won"]), None, None, None,
                                  {"score": sealed.get("score"), "max_score": sealed.get("max_score")},
                                  sealed)
        self.audit.append({"task_id": task_id, "phase": "after_memory_update",
                           "episode_envelope_sha256": envelope_hash,
                           "simulated": self.simulated, "success": record.success})
        return record


class InterruptedTask(KeyboardInterrupt):
    """Carry the durable task result to the controller, then stop the run."""
    def __init__(self, result, original):
        super().__init__(str(original) or "KeyboardInterrupt")
        self.result = result
        self.original = original


def _goal(observation):
    match = re.search(r"Your task is to:\s*([^\r\n]+)", observation, re.IGNORECASE)
    require(match is not None, "Public ALFWorld goal missing")
    return match.group(1).strip()


def _operation_from_family(family):
    return ("clean" if family.startswith("pick_clean") else
            "cool" if family.startswith("pick_cool") else
            "heat" if family.startswith("pick_heat") else None)


class MemoryPartition:
    def __init__(self, owner, method, category, count_tokens, memory_tokens, reasoningbank_factory=None):
        self.owner, self.method, self.category = owner, method, category
        self.trusted = []
        if method == RB_METHOD:
            self.adapter = reasoningbank_factory(owner)
            require(isinstance(self.adapter, EmbodiedReasoningBank) and not self.adapter.bank.entries,
                    "ReasoningBank requires an independent empty bank")
            return
        if method == TRAJECTORY_MEMORY:
            self.adapter = TrajectoryMemory(owner, count_tokens, memory_tokens)
            return
        config = RuntimeConfig(method, memory_context_tokens=memory_tokens)
        self.adapter = (make_alfworld_placement_memory(owner, config, count_tokens)
                        if category == "alf_placement"
                        else make_alfworld_state_memory(owner, config, count_tokens))
        self.trusted = []

    def checkpoint(self):
        return self.adapter.snapshot(), tuple(self.trusted)

    def rollback(self, checkpoint):
        wire, trusted = checkpoint
        if self.method in (TRAJECTORY_MEMORY, RB_METHOD):
            self.adapter.restore(wire)
            return
        self.adapter = type(self.adapter).restore(
            wire, self.owner, self.adapter.config, self.adapter.count_tokens, trusted,
            self.adapter.parser_binding, self.adapter.form_strategies, self.adapter.adapt_strategy)
        self.trusted = list(trusted)


class ALFWorldProductionRunner:
    def __init__(self, *, method, seed, world_factory, provider, evaluator_binding,
                 task_policy, budget, count_tokens, model_id, max_steps=20,
                 max_output_tokens=512, memory_tokens=4000, reasoningbank_factory=None):
        require(method in SUPPORTED_METHODS and type(seed) is int and callable(world_factory), "Invalid runner")
        require(callable(getattr(provider, "complete", None)) and callable(count_tokens), "Invalid dependencies")
        require(isinstance(evaluator_binding, ALFWorldEvaluationBinding)
                and isinstance(task_policy, TaskAccessPolicy) and isinstance(budget, HardBudget),
                "Invalid runner bindings")
        require(max_steps == budget.limits.max_steps
                and max_output_tokens == budget.limits.max_output_tokens, "Runner/budget drift")
        self.method, self.seed, self.world_factory = method, seed, world_factory
        self.provider, self.evaluator_binding, self.task_policy = provider, evaluator_binding, task_policy
        self.budget, self.count_tokens, self.model_id = budget, count_tokens, model_id
        self.max_steps, self.max_output_tokens = max_steps, max_output_tokens
        self.owner = f"alfworld:{method}:seed-{seed}"
        self.partitions = {category: MemoryPartition(self.owner + ":" + category, method, category,
                                                     count_tokens, memory_tokens, reasoningbank_factory)
                           for category in ("alf_placement", "alf_state_transform")}
        if method == RB_METHOD:
            for partition in self.partitions.values():
                budget.bind_shared_ledger(partition.adapter.ledger)
        self.results = []

    def _prompt(self, goal, observation, history, actions, memory, public_protocol):
        return PROMPT_TEMPLATE.format(task=goal, observation=observation,
            history="\n".join(history[-6:]) or "(empty)", public_protocol=public_protocol or "(none)",
            memory=memory or "(empty)", actions="\n".join("- " + item for item in actions))

    def run_task(self, task):
        self.task_policy.validate(task)
        require(task.seed == self.seed, "Task seed drift")
        partition = self.partitions[task.category]
        if self.method == RB_METHOD and any(p.adapter.halted for p in self.partitions.values()):
            raise RuntimeError("ReasoningBank stream stopped after unknown usage")
        checkpoint = partition.checkpoint()
        before_hash = partition.adapter.snapshot_hash()
        handle = None
        session = None
        start = perf_counter()
        usage_start = len(self.budget.rows)
        result = None
        failure = None
        active_reservation = None
        uncertain_cost = False
        interruption = None
        cleanup_failure = None
        rollback_attempted = False
        rollback_failure = None
        invalid_actions = 0
        invalid_action_diagnostic = None

        def rollback_once():
            nonlocal rollback_attempted, rollback_failure
            if rollback_attempted:
                return
            rollback_attempted = True
            try:
                partition.rollback(checkpoint)
            except Exception as error:
                rollback_failure = {"error_type": type(error).__name__, "error": str(error)}
        try:
            session = self.world_factory(task)
            adapter = ALFWorldBenchmarkAdapter(lambda *_: session,
                lambda *_: (_ for _ in ()).throw(AssertionError("Use isolated evaluator binding")),
                seed=self.seed)
            handle = adapter.open_task(task.task_id, task.seed, f"dry-{self.method}-{len(self.results)}")
            observation = adapter.reset(handle)
            goal = _goal(observation)
            operation = _operation_from_family(task.task_family)
            public_protocol = public_protocol_text(operation + "ing_appliance") if operation else ""
            evidence = None
            if operation:
                source = Source("current_public_tool_protocol", task.task_id, "public_documentation",
                                public_protocol, 0)
                evidence = StateToolEvidence(ActorView((source,), frozenset((source.id,))), source.id)
            if self.method == RB_METHOD:
                partition.adapter.begin_task(task.task_id)
            memory_context, memory_audit = measure_retrieval(partition.adapter.retrieve_audited,
                goal, adaptation_context=evidence)
            history = []
            failure_reason = None
            for _step in range(1, self.max_steps + 1):
                actions = tuple(handle.native.actor_actions)
                require(actions, "No Actor-visible admissible actions")
                prompt = self._prompt(goal, observation, history, actions, memory_context, public_protocol)
                input_tokens = self.count_tokens(prompt)
                reservation = self.budget.reserve(task.task_id, self.method, input_tokens)
                active_reservation = reservation
                try:
                    request = dict(
                        prompt=prompt, model=self.model_id, temperature=0,
                        max_output_tokens=self.max_output_tokens, task_id=task.task_id,
                        method=self.method, available_actions=actions)
                    if getattr(self.provider, "supports_usage_callback", False):
                        request["usage_callback"] = (
                            lambda usage, reservation=reservation:
                            self.budget.settle(reservation, usage))
                    response = measure("actor_turn", self.provider.complete, **request)
                except ProviderResponseFailure as error:
                    if error.usage is not None and not self.budget.is_settled(reservation):
                        self.budget.settle(reservation, error.usage)
                    uncertain_cost = error.usage is None and not self.budget.is_settled(reservation)
                    failure = {"reason": error.reason, "class": error.failure_class}
                    break
                except InvalidProviderAction as error:
                    if not self.budget.is_settled(reservation):
                        self.budget.settle(reservation, error.usage)
                    invalid_actions += 1
                    failure = {"reason": "provider_action_not_admissible",
                               "class": "model_output_failure"}
                    invalid_action_diagnostic = {
                        "step": _step, "raw_content": error.raw_content,
                        "parsed_action": error.parsed_action,
                        "available_actions": list(error.available_actions)}
                    break
                except Exception as error:
                    uncertain_cost = not self.budget.is_settled(reservation)
                    failure = {"reason": "provider_call_failure:" + type(error).__name__,
                               "class": "system_integrity_failure"}
                    break
                require(isinstance(response, ActorResponse), "Provider response contract mismatch")
                if not self.budget.is_settled(reservation):
                    self.budget.settle(reservation, response.usage)
                active_reservation = None
                if response.action not in actions:
                    invalid_actions += 1
                    raise RuntimeError("Actor returned action outside available actions")
                step_result = measure("environment_step", adapter.step, handle, response.action)
                history.append(f"Thought: {response.thought}\nAction: {response.action}\nObservation: {step_result.observation}")
                observation = step_result.observation
                if step_result.terminated:
                    break
            if failure is None:
                envelope = adapter.to_episode_envelope(handle, goal)
                bridged = envelope.to_bridged()
                formation = measure("formation", partition.adapter.update, envelope if self.method in (TRAJECTORY_MEMORY, RB_METHOD) else bridged)
                if self.method not in ("No Memory", TRAJECTORY_MEMORY, RB_METHOD):
                    partition.trusted.append(bridged)
                evaluation = self.evaluator_binding.evaluate_after_update(
                    handle.native, task_id=task.task_id, update_committed=True,
                    envelope_hash=envelope.digest())
                snapshot = partition.adapter.snapshot()
                task_usage = self.budget.rows[usage_start:]
                statuses = [item["status"] for item in memory_audit.get("decisions", ())]
                network_provider = getattr(self.provider, "network", True) is not False
                modeled_cost = sum(row["actual_usd"] for row in task_usage)
                provider_latency = (sum(row["latency_seconds"] for row in task_usage)
                                    if network_provider else None)
                role_accounting = {
                    "actor": {"operations": len(task_usage), "provider_requests": len(task_usage),
                              "input_tokens": sum(row["input_tokens"] for row in task_usage),
                              "output_tokens": sum(row["output_tokens"] for row in task_usage),
                              "cached_input_tokens": sum(row["cached_input_tokens"] for row in task_usage),
                              "reasoning_tokens": sum(row["reasoning_tokens"] for row in task_usage),
                              "modeled_usd": modeled_cost},
                    "retrieval": {"operations": 1, "provider_requests": 0, "api_cost_usd": 0.0},
                    "adaptation": {"operations": len(memory_audit.get("decisions", ())),
                                   "provider_requests": 0, "api_cost_usd": 0.0},
                    "formation": {"operations": 1, "formed_units": formation["added"],
                                  "provider_requests": 0, "api_cost_usd": 0.0},
                    "update": {"operations": 1, "provider_requests": 0, "api_cost_usd": 0.0},
                    "judge": {"operations": 0, "provider_requests": 0, "api_cost_usd": 0.0},
                }
                if self.method == TRAJECTORY_MEMORY:
                    role_accounting["embedding"] = {
                        "model": memory_audit["embedding_model"],
                        "operations": memory_audit["embedding_operations"] + formation["embedding_operations"],
                        "seconds": memory_audit["embedding_seconds"] + formation.get("embedding_seconds", 0),
                        "provider_requests": 0, "api_cost_usd": 0.0,
                    }
                    role_accounting["retrieval"]["search_seconds"] = memory_audit["search_seconds"]
                result = CommonTaskResult(
                    "csem-common-task-result-v1", "alfworld", "alfworld-0.4.2/cache-2.1.1",
                    task.task_id, self.method, task.seed, "completed",
                    evaluation.success if not self.evaluator_binding.simulated else None,
                    (float(evaluation.report["score"])
                     if not self.evaluator_binding.simulated and evaluation.report.get("score") is not None else None),
                    len(envelope.actions), sum(row["input_tokens"] for row in task_usage),
                    sum(row["output_tokens"] for row in task_usage),
                    sum(row["cached_input_tokens"] for row in task_usage),
                    sum(row["reasoning_tokens"] for row in task_usage),
                    modeled_cost if network_provider else 0.0,
                    provider_latency, perf_counter() - start,
                    {"formation_added": formation["added"],
                     "formation_formed": formation.get("formed", 0),
                     "formation_unknown": formation.get("unknown", 0),
                     "formation_findings": formation.get("findings", []),
                     "grounded_fact_count": formation.get("grounded_fact_count", 0),
                     "formation_candidate_ids": formation.get("candidate_ids", []),
                     "formation_stored_ids": formation.get("stored_ids", []),
                     "retrieval_count": memory_audit.get("retrieved_entries", len(memory_audit.get("decisions", ()))),
                     "injection_count": memory_audit["accepted"],
                     "injection_tokens": memory_audit["context_tokens"],
                     "snapshot_before_sha256": before_hash,
                     "snapshot_after_sha256": partition.adapter.snapshot_hash(),
                     "snapshot_after_bytes": len(snapshot.encode())},
                    {"compatible": statuses.count("Compatible"),
                     "conflict": statuses.count("Conflict"), "unknown": statuses.count("Unknown"),
                     "decisions": memory_audit.get("decisions", ()),
                     "injected_ids": ([item["entry_id"] for item in memory_audit["selected"]] if self.method == RB_METHOD
                                      else [item["id"] for item in json.loads(memory_context)] if memory_context else [])},
                    None,
                    {"task_spec": asdict(task), "episode_envelope_sha256": envelope.digest(),
                     "prompt_sha256": prompt_sha256(), "model_id": self.model_id,
                     "evaluation_phase": "after_memory_update", "invalid_actions": invalid_actions,
                     "evaluation_simulated": self.evaluator_binding.simulated,
                     "provider_network": network_provider,
                     "invalid_action_diagnostic": invalid_action_diagnostic,
                     "modeled_budget_cost_usd": modeled_cost,
                     "role_accounting": role_accounting,
                     **({"memory_provider_events": partition.adapter.usage()} if self.method == RB_METHOD else {}),
                     "actor_visible_source_policy": "goal-observation-actions-admissible-interface",
                     "held_out_manifest_sha256": HELD_OUT_MANIFEST_SHA256},
                    (("official_success", "official_score", "provider_latency_seconds")
                     if self.evaluator_binding.simulated or not network_provider else ()),
                )
        except KeyboardInterrupt as error:
            interruption = error
            rollback_once()
            uncertain_cost = (active_reservation is not None
                              and not self.budget.is_settled(active_reservation))
            failure = {"reason": "keyboard_interrupt", "class": "interrupted"}
        except Exception as error:
            rollback_once()
            uncertain_cost = (uncertain_cost or
                              (active_reservation is not None
                               and not self.budget.is_settled(active_reservation)))
            failure = {"reason": "system_integrity_failure:" + type(error).__name__,
                       "class": "system_integrity_failure"}
        finally:
            close_target = handle if handle is not None else session
            if close_target is not None and not close_target.closed:
                try:
                    if handle is not None:
                        adapter.close(handle)
                    else:
                        session.close()
                except BaseException as error:
                    rollback_once()
                    cleanup_failure = {"error_type": type(error).__name__, "error": str(error)}
                    if interruption is None:
                        if isinstance(error, KeyboardInterrupt):
                            interruption = error
                            failure = {"reason": "keyboard_interrupt_during_world_close",
                                       "class": "interrupted"}
                        elif isinstance(error, Exception):
                            failure = {"reason": "world_close_failure:" + type(error).__name__,
                                       "class": "system_integrity_failure"}
                        else:
                            raise
                    result = None
        if failure is not None:
            rollback_once()
            if self.method == RB_METHOD:
                uncertain_cost |= partition.adapter.unknown_usage()
            task_usage = self.budget.rows[usage_start:]
            if uncertain_cost and self.budget.shared_ledger is not None:
                self.budget.shared_ledger.usage_unknown = True
            network_provider = getattr(self.provider, "network", True) is not False
            lifecycle = session.lifecycle if session is not None else []
            known_cost = sum(row["actual_usd"] for row in task_usage)
            usage_totals = {
                "input_tokens": sum(row["input_tokens"] for row in task_usage),
                "output_tokens": sum(row["output_tokens"] for row in task_usage),
                "cached_input_tokens": sum(row["cached_input_tokens"] for row in task_usage),
                "reasoning_tokens": sum(row["reasoning_tokens"] for row in task_usage),
            }
            unavailable = ("input_tokens", "output_tokens", "cached_input_tokens",
                           "reasoning_tokens", "api_cost_usd") if uncertain_cost else ()
            result = CommonTaskResult(
                "csem-common-task-result-v1", "alfworld", "alfworld-0.4.2/cache-2.1.1",
                task.task_id, self.method, task.seed, "failed", None, None, None,
                None if uncertain_cost else usage_totals["input_tokens"],
                None if uncertain_cost else usage_totals["output_tokens"],
                None if uncertain_cost else usage_totals["cached_input_tokens"],
                None if uncertain_cost else usage_totals["reasoning_tokens"],
                None if uncertain_cost else (known_cost if network_provider else 0.0),
                (sum(row["latency_seconds"] for row in task_usage)
                 if network_provider and not uncertain_cost else None),
                perf_counter() - start,
                 {"snapshot_before_sha256": before_hash,
                 "snapshot_after_sha256": partition.adapter.snapshot_hash(),
                  "memory_rollback_attempted": rollback_attempted,
                  "memory_rollback_verified": (rollback_failure is None
                                               and partition.adapter.snapshot_hash() == before_hash),
                  "memory_rollback_failure": rollback_failure,
                 "actor_usage_rows": len(task_usage)},
                {"compatible": 0, "conflict": 0, "unknown": 0, "decisions": []},
                failure["reason"],
                {"task_spec": asdict(task), "failure_class": failure["class"],
                 "cost_state_may_be_incomplete": uncertain_cost,
                 **({"memory_provider_events": partition.adapter.usage()} if self.method == RB_METHOD else {}),
                 "provider_network": network_provider,
                 "invalid_actions": invalid_actions,
                 "invalid_action_diagnostic": invalid_action_diagnostic,
                 "memory_rollback_attempted": rollback_attempted,
                 "memory_rollback_verified": (rollback_failure is None
                                              and partition.adapter.snapshot_hash() == before_hash),
                 "memory_rollback_failure": rollback_failure,
                 "world_close_succeeded": bool(session and session.closed),
                 "world_lifecycle": lifecycle,
                  "interrupted": interruption is not None,
                  "cleanup_failure": cleanup_failure,
                 "settled_usage": task_usage,
                 "held_out_manifest_sha256": HELD_OUT_MANIFEST_SHA256},
                tuple(unavailable),
            )
        # Unknown Provider usage is returned for durable controller persistence,
        # but is not admitted into the runner's completed-result sequence.
        if not uncertain_cost:
            self.results.append(result)
        if interruption is not None:
            raise InterruptedTask(result, interruption) from interruption
        return result


def validate_plan_before_provider(plan, policy):
    require(plan.get("schema_version") == "alfworld-production-smoke-plan-v1"
            and plan.get("status") in {"DESIGN_ONLY_NOT_AUTHORIZED", "READY_TO_REQUEST_AUTHORIZATION"}
            and plan.get("real_execution_authorized") is False
            and plan.get("authorization_id") is None, "Plan is not non-authorized")
    require(tuple(plan.get("methods", ())) == METHODS and plan.get("automatic_retries") is False,
            "Method/retry contract drift")
    require(plan.get("prompt_sha256") == prompt_sha256(), "Prompt hash mismatch")
    require(plan.get("held_out_manifest_sha256") == HELD_OUT_MANIFEST_SHA256,
            "Plan held-out binding mismatch")
    require(plan.get("exposure_ledger_sha256") == policy.ledger_sha256,
            "Plan Exposure Ledger binding mismatch")
    source_hashes = plan.get("source_hashes")
    require(isinstance(source_hashes, dict) and bool(source_hashes), "Plan source hashes missing")
    for relative, expected in source_hashes.items():
        target = REPOSITORY_ROOT / relative
        require(target.is_file() and sha256_file(target) == expected,
                "Plan source hash mismatch: " + relative)
    tasks = tuple(TaskSpec(**item) for item in plan.get("tasks", ()))
    require(len(tasks) >= 4 and len({item.task_id for item in tasks}) == len(tasks), "Invalid task matrix")
    for task in tasks:
        policy.validate(task)
    RunnerLimits(**plan["limits"])
    return tasks


def build_runners_after_validation(plan, policy, *, world_factory, provider_factory,
                                   evaluator_factory, count_tokens):
    tasks = validate_plan_before_provider(plan, policy)
    # Provider construction is deliberately after every deterministic check.
    provider = provider_factory()
    limits = RunnerLimits(**plan["limits"])
    shared_budget = HardBudget(limits)
    runners = {method: ALFWorldProductionRunner(method=method, seed=plan["seed"],
        world_factory=world_factory, provider=provider, evaluator_binding=evaluator_factory(),
        task_policy=policy, budget=shared_budget, count_tokens=count_tokens,
        model_id=plan["model_id"], max_steps=limits.max_steps,
        max_output_tokens=limits.max_output_tokens,
        memory_tokens=plan["memory_injection_tokens"]) for method in METHODS}
    return tasks, runners, shared_budget

