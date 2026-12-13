"""Non-invasive M6 hook for the independent ReasoningBank baseline.

This module never imports AppWorld or a provider.  It consumes the same trusted
actor-view envelope as CSEM and deliberately has no official-evaluation input.
"""
from baselines.reasoningbank.adapter import ReasoningBankAdapter
from baselines.reasoningbank.providers import InvalidMemoryModelOutput
from csem.trajectory import bridge_learning_view


def actor_visible_records(trajectory):
    records=[]
    for source in trajectory.view.sources:
        records.append({"source_id":source.id, "source_type":source.kind,
                        "historical_step":source.step, "text":source.content,
                        "source_sha256":source.digest()})
    records.extend({"source_type":"public_action_summary", **x} for x in trajectory.actions)
    return tuple(records)


from .m10_e_logging import measure_retrieval


class ReasoningBankProductionHook:
    def __init__(self, adapter: ReasoningBankAdapter):
        if not isinstance(adapter, ReasoningBankAdapter): raise TypeError("Invalid ReasoningBank adapter")
        self.adapter=adapter
        self._trusted=[]

    def retrieve_audited(self, instruction, clip=None):
        return measure_retrieval(self.adapter.retrieve_audited, instruction, clip)

    def update_actor_view(self, envelope, namespace, task_id):
        trajectory=bridge_learning_view(envelope, namespace)
        result=self.adapter.update(task_id, trajectory.view.sources[0].content,
                                   actor_visible_records(trajectory))
        self._trusted.append(trajectory)
        return result,trajectory


RB_METHOD = "ReasoningBank-Adapted"


class EmbodiedReasoningBank:
    """Binds fresh metered clients per task while retaining one isolated bank."""

    def __init__(self, owner, bind_clients, count_tokens, config):
        from baselines.reasoningbank.store import AppendOnlyBank

        self.bank = AppendOnlyBank(owner)
        self.owner = owner
        self.bind_clients = bind_clients
        self.count_tokens = count_tokens
        self.config = config
        self.meter = None
        self.adapter = None
        self.halted = False

    def begin_task(self, task_id):
        if self.halted:
            raise RuntimeError("ReasoningBank stopped after unknown usage")
        judge, extractor, embedder, self.meter = self.bind_clients(task_id)
        self.adapter = ReasoningBankAdapter(
            self.owner, judge, extractor, embedder, self.count_tokens, self.config, self.bank)

    def usage(self):
        return self.meter.summary() if self.meter is not None else []

    def unknown_usage(self):
        # A response with settled usage can still have invalid content.
        return any(event["status"] == "provider_failure" and event["role"] in ("Judge", "Extractor")
                   for event in self.usage())

    def retrieve_audited(self, query, **kwargs):
        context, audit = self.adapter.retrieve_audited(query)
        tokens = self.count_tokens(context) if context else 0
        if tokens > self.config.memory_tokens:
            context, tokens = "", 0
        selected = audit["selected"] if context else []
        return context, dict(audit, selected=selected, injected_items=len(selected), tokens=tokens,
                             accepted=len(selected), context_tokens=tokens,
                             retrieval=audit["retrieved_entries"], injection=len(selected),
                             injection_tokens=tokens)

    def retrieve(self, task):
        self.begin_task(task["task_id"])
        return self.retrieve_audited(task["public_goal"])

    def update(self, task_or_episode, episode=None):
        envelope = episode if episode is not None else task_or_episode
        try:
            result = self.adapter.update(envelope.task_id, envelope.instruction,
                                         actor_visible_records(envelope.to_bridged()))
        except InvalidMemoryModelOutput:
            result = dict(stored=False, status="invalid_model_output",
                          invalid_output_role=self.usage()[-1]["role"])
        added = int(result["stored"])
        return dict(result, added=added, formation=added, storage_added=added,
                    stored_ids=[result["entry_id"]] if added else [],
                    memory_provider_events=self.usage())

    def snapshot(self):
        return self.bank.snapshot()

    def snapshot_hash(self):
        from csem.schema import digest

        return digest(self.snapshot())

    def restore(self, wire):
        from baselines.reasoningbank.store import AppendOnlyBank

        self.halted |= self.unknown_usage()
        if self.halted:
            self.ledger.usage_unknown = True
        self.bank = AppendOnlyBank.restore(wire, self.owner)
        if self.adapter is not None:
            self.adapter.bank = self.bank


def bind_embodied_reasoningbank_factory(manifest, *, chat_transport, count_messages,
                                       count_text, ledger, local_embedding_backend):
    """Bind the existing production clients without remote embedding fallback."""
    from baselines.reasoningbank.adapter import RBConfig
    from baselines.reasoningbank.providers import MemoryProviderMeter, bind_production_clients

    rb = manifest["reasoningbank"]
    if rb["embedding_provider"] != "Local Transformers" or not callable(local_embedding_backend):
        raise ValueError("A pinned local BGE-M3 backend must be bound")
    config = RBConfig(
        memory_tokens=manifest["memory_injection_tokens"],
        storage_bytes=rb["storage_budget_bytes"],
        embedding_model=rb["embedding_model"],
        judge_model=rb["judge_model"], extractor_model=rb["extractor_model"],
    )

    def bind(task_id):
        meter = MemoryProviderMeter(
            ledger, task_id, RB_METHOD, call_limit=4,
            memory_usd_limit=float(manifest["memory_usd"]),
        )
        clients = bind_production_clients(
            manifest=manifest, chat_transport=chat_transport, count_messages=count_messages,
            count_text=count_text, meter=meter, local_embedding_backend=local_embedding_backend,
        )
        return (*clients, meter)

    def make(owner):
        memory = EmbodiedReasoningBank(owner, bind, count_text, config)
        memory.ledger = ledger
        return memory

    return make
