"""Offline-contract AppWorld memory adapter; no environment or model imports.

Its public methods mirror the v11.1 memory hook closely enough for fake-runner
tests.  A future WSL M6 package can wrap it without modifying frozen v11.1.
"""
from dataclasses import asdict, dataclass
from time import perf_counter
import json

from .evidence import ActorView, Source
from .schema import canonical, digest, require
from .basic_strategy import BasicStrategyStore, form_basic_strategy
from .strategy import StrategyRecord, abstract_strategies, adapt_strategy, verify_strategy
from .task_contract import parse_public


METHODS = ("No Memory", "Basic Strategy Memory", "CSEM Full",
           "CSEM without Evidence Validation", "CSEM without Compatibility Gate")


@dataclass(frozen=True)
class RuntimeConfig:
    method: str
    memory_context_tokens: int = 4000
    storage_budget_bytes: int = 262144
    memory_call_limit: int = 4
    memory_usd_limit: float = .015

    def __post_init__(self):
        require(self.method in METHODS and type(self.memory_context_tokens) is int and self.memory_context_tokens > 0,
                "Invalid runtime method/budget")
        require(type(self.storage_budget_bytes) is int and self.storage_budget_bytes >= 4096,
                "Invalid storage budget")
        require(type(self.memory_call_limit) is int and self.memory_call_limit > 0
                and type(self.memory_usd_limit) is float and self.memory_usd_limit > 0, "Invalid memory phase cap")


class RoleMeter:
    ROLES = {"formation", "retrieval", "adaptation", "update", "injection", "storage", "mock_model"}

    def __init__(self, call_limit, usd_limit):
        self.call_limit, self.usd_limit, self.rows = call_limit, usd_limit, []

    def record(self, role, *, latency_seconds, input_tokens=0, output_tokens=0, cached_tokens=0,
               api_calls=0, usd=0.0, storage_bytes=0):
        require(role in self.ROLES and all(type(x) is int and x >= 0 for x in
                (input_tokens, output_tokens, cached_tokens, api_calls, storage_bytes)), "Invalid meter row")
        require(type(latency_seconds) is float and latency_seconds >= 0 and type(usd) is float and usd >= 0,
                "Invalid meter value")
        require(sum(r["api_calls"] for r in self.rows) + api_calls <= self.call_limit, "Memory call cap exceeded")
        require(sum(r["usd"] for r in self.rows) + usd <= self.usd_limit + 1e-12, "Memory USD cap exceeded")
        self.rows.append(dict(role=role, latency_seconds=latency_seconds, input_tokens=input_tokens,
            output_tokens=output_tokens, cached_tokens=cached_tokens, api_calls=api_calls, usd=usd,
            storage_bytes=storage_bytes))

    def summary(self):
        result = {r: dict(input_tokens=0, output_tokens=0, cached_tokens=0, api_calls=0,
                          usd=0.0, latency_seconds=0.0, storage_bytes=0) for r in sorted(self.ROLES)}
        for row in self.rows:
            for key in result[row["role"]]: result[row["role"]][key] += row[key]
        return result


class CSEMAppWorldAdapter:
    def __init__(self, owner, config, count_tokens, parser_binding=None, formation_binding=None,
                 adaptation_binding=None):
        require(type(owner) is str and bool(owner) and isinstance(config, RuntimeConfig) and callable(count_tokens),
                "Invalid adapter construction")
        require(parser_binding is None or callable(getattr(parser_binding, "parse_public", None)),
                "Invalid parser binding")
        require(formation_binding is None or callable(formation_binding), "Invalid formation binding")
        require(adaptation_binding is None or callable(adaptation_binding), "Invalid adaptation binding")
        self.owner, self.config, self.count_tokens = owner, config, count_tokens
        self.parser_binding = parser_binding
        self.parse_public = parse_public if parser_binding is None else parser_binding.parse_public
        self.form_strategies = abstract_strategies if formation_binding is None else formation_binding
        self.adapt_strategy = adapt_strategy if adaptation_binding is None else adaptation_binding
        self._strategies, self._facts, self._source_tasks = (), {}, ()
        self._basic = BasicStrategyStore(owner)
        self.meter = RoleMeter(config.memory_call_limit, config.memory_usd_limit)

    def _snapshot_data(self):
        return dict(owner=self.owner, method=self.config.method, source_task_ids=list(self._source_tasks),
                    strategies=[asdict(x) for x in self._strategies],
                    facts={key:[asdict(x) for x in value] for key,value in self._facts.items()},
                    basic_strategies=[asdict(x) for x in self._basic.records])

    def snapshot(self):
        wire = canonical(self._snapshot_data())
        require(len(wire.encode()) <= self.config.storage_budget_bytes, "Adapter storage cap exceeded")
        return wire

    def snapshot_hash(self): return digest(json.loads(self.snapshot()))

    def update(self, trajectory):
        """Formation/update happens before any official score is supplied."""
        start = perf_counter()
        if self.config.method == "No Memory":
            self.meter.record("update", latency_seconds=float(perf_counter()-start)); return {"added":0,"unknown":0}
        if self.config.method == "Basic Strategy Memory":
            old_basic,old_tasks=self._basic.snapshot(),self._source_tasks
            try:
                additions = self._basic.add(form_basic_strategy(trajectory))
                task_id = trajectory.view.get(trajectory.task_source_id).task_id
                if task_id not in self._source_tasks: self._source_tasks += (task_id,)
                storage = len(self.snapshot().encode())
            except Exception:
                self._basic=BasicStrategyStore.restore(old_basic,self.owner); self._source_tasks=old_tasks; raise
            self.meter.record("formation", latency_seconds=float(perf_counter()-start), storage_bytes=storage)
            self.meter.record("update", latency_seconds=0.0, storage_bytes=storage)
            self.meter.record("storage", latency_seconds=0.0, storage_bytes=storage)
            return {"added": additions, "unknown": 0, "formed": additions}
        records, facts, findings = self.form_strategies(trajectory, self.parse_public)
        prior = {(x.rule, canonical(x.applicability), x.text) for x in self._strategies}
        additions_list=[]; seen=set(prior)
        for record in records:
            key=(record.rule,canonical(record.applicability),record.text)
            if key not in seen: additions_list.append(record); seen.add(key)
        additions=tuple(additions_list)
        old = (self._strategies, dict(self._facts), self._source_tasks)
        self._strategies += additions
        self._facts.update({x.source_record_hash:facts for x in additions})
        task_id = trajectory.view.get(trajectory.task_source_id).task_id
        if task_id not in self._source_tasks: self._source_tasks += (task_id,)
        try: storage = len(self.snapshot().encode())
        except Exception:
            self._strategies, self._facts, self._source_tasks = old; raise
        elapsed = float(perf_counter()-start)
        self.meter.record("formation", latency_seconds=elapsed, storage_bytes=storage)
        self.meter.record("update", latency_seconds=0.0, storage_bytes=storage)
        self.meter.record("storage", latency_seconds=0.0, storage_bytes=storage)
        return {"added":len(additions), "unknown":len(findings), "formed":len(records),
                "findings": list(findings), "grounded_fact_count": len(facts),
                "candidate_ids": [record.id for record in records],
                "stored_ids": [record.id for record in additions]}

    def retrieve_audited(self, instruction, clip=None, adaptation_context=None):
        """v11-like hook. clip is accepted but never used to split a unit."""
        require(type(instruction) is str and bool(instruction), "Invalid current instruction")
        before = self.snapshot_hash(); start = perf_counter()
        current = Source("current_task", "current", "public_task", instruction)
        view = ActorView((current,), frozenset({current.id}))
        evidence = self.config.method != "CSEM without Evidence Validation"
        gate = self.config.method != "CSEM without Compatibility Gate"
        decisions = [self.adapt_strategy(x, view, current.id, evidence_validation=evidence,
                                    compatibility_gate=gate, parser=self.parse_public,
                                    adaptation_context=adaptation_context) for x in self._strategies]
        if self.config.method == "Basic Strategy Memory":
            selected = self._basic.retrieve(instruction)
            items = []
            for strategy in selected:
                item = dict(id=strategy.id, strategy=strategy.text, apps=list(strategy.apps))
                if self.count_tokens(canonical(items + [item])) <= self.config.memory_context_tokens:
                    items.append(item)
            context = canonical(items) if items else ""
            self.meter.record("retrieval", latency_seconds=float(perf_counter()-start))
            self.meter.record("adaptation", latency_seconds=0.0)
            self.meter.record("injection", latency_seconds=0.0,
                              input_tokens=self.count_tokens(context) if context else 0)
            require(self.snapshot_hash() == before, "Frozen retrieval mutated snapshot")
            return context, dict(method=self.config.method, accepted=len(items), rejected=[], decisions=[],
                context_tokens=self.count_tokens(context) if context else 0, snapshot_hash=before,
                continue_base_agent=True, role_metrics=self.meter.summary())
        self.meter.record("retrieval", latency_seconds=float(perf_counter()-start))
        self.meter.record("adaptation", latency_seconds=0.0)
        items, rejected = [], []
        for strategy, decision in zip(self._strategies, decisions):
            if not decision.accepted:
                rejected.append(asdict(decision)); continue
            item = dict(id=strategy.id, strategy=decision.rendered_text,
                        applicability=strategy.applicability, limitations=list(strategy.limitations))
            candidate = canonical(items + [item])
            if self.count_tokens(candidate) <= self.config.memory_context_tokens: items.append(item)
            else: rejected.append(dict(strategy_id=strategy.id, status="Unknown", accepted=False,
                                       reasons=["complete_unit_over_token_budget"], rendered_text="", binding_audit=decision.binding_audit))
        context = canonical(items) if items else ""
        self.meter.record("injection", latency_seconds=0.0,
                          input_tokens=self.count_tokens(context) if context else 0)
        require(self.snapshot_hash() == before, "Frozen retrieval mutated snapshot")
        audit = dict(method=self.config.method, accepted=len(items), rejected=rejected,
                     decisions=[asdict(x) for x in decisions], context_tokens=self.count_tokens(context) if context else 0,
                     snapshot_hash=before, continue_base_agent=True, role_metrics=self.meter.summary())
        return context, audit

    @classmethod
    def restore(cls, wire, owner, config, count_tokens, trusted_trajectories=(), parser_binding=None,
                formation_binding=None, adaptation_binding=None):
        data = json.loads(wire)
        require(type(data) is dict and data.get("owner") == owner and data.get("method") == config.method,
                "Foreign adapter snapshot")
        adapter = cls(owner, config, count_tokens, parser_binding, formation_binding, adaptation_binding)
        expected_records, expected_facts, expected_tasks = [], {}, []
        for trajectory in trusted_trajectories:
            records, facts, _ = adapter.form_strategies(trajectory, adapter.parse_public)
            for record in records:
                key=(record.rule,canonical(record.applicability),record.text)
                if key not in {(x.rule,canonical(x.applicability),x.text) for x in expected_records}:
                    expected_records.append(record); expected_facts[record.source_record_hash]=facts
            task_id=trajectory.view.get(trajectory.task_source_id).task_id
            if task_id not in expected_tasks: expected_tasks.append(task_id)
        expected = dict(owner=owner, method=config.method, source_task_ids=expected_tasks,
            strategies=[asdict(x) for x in expected_records],
            facts={key:[asdict(x) for x in value] for key,value in expected_facts.items()}, basic_strategies=[])
        if config.method in {"No Memory","Basic Strategy Memory"}:
            stored_tasks=[] if config.method=="No Memory" else expected_tasks
            basics=[]
            if config.method=="Basic Strategy Memory":
                store=BasicStrategyStore(owner)
                for trajectory in trusted_trajectories: store.add(form_basic_strategy(trajectory))
                basics=[asdict(x) for x in store.records]
            expected = dict(owner=owner, method=config.method, source_task_ids=stored_tasks,
                            strategies=[], facts={}, basic_strategies=basics)
            expected_tasks=stored_tasks; expected_records=[]; expected_facts={}
        require(canonical(data) == canonical(expected), "Snapshot does not match trusted trajectory replay")
        adapter._source_tasks=tuple(expected_tasks); adapter._strategies=tuple(expected_records); adapter._facts=expected_facts
        if config.method=="Basic Strategy Memory":
            adapter._basic=BasicStrategyStore.restore(canonical({"owner":owner,"records":expected["basic_strategies"]}),owner)
        require(adapter.snapshot_hash() == digest(data), "Snapshot mismatch")
        return adapter
