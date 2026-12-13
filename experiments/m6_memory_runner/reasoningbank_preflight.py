"""Zero-network six-method Production dependency preflight."""
import json
import hashlib

from baselines.reasoningbank.adapter import RBConfig, ReasoningBankAdapter
from baselines.reasoningbank.local_embedding import (LocalBGEConfig, ProductionLocalBGEEmbedder,
    TransformersBGEBackend,audit_local_bge_runtime)
from baselines.reasoningbank.providers import (GeminiDeveloperAPITransport, MemoryProviderMeter,
    ProductionGeminiEmbedder, bind_chat_clients)
from csem.schema import canonical
from .metering import BudgetLedger
from .production_glue import mock_v11_lifecycle
from .production_preflight import METHODS, SCORE_SENTINEL, _episode, _learn, run_preflight
from .reasoningbank_glue import ReasoningBankProductionHook
from .runtime_config import ALL_METHODS, validate_all_runtime_configs
from .token_counting import bind_token_counters
from .world_preflight import preflight_world_initialization


RB_METHOD="ReasoningBank-Adapted"


def _bge_loaded_world_probe(embedding, world_runner):
    """Exercise Worlds after Transformers load and always release the probe model."""
    try:
        first=embedding(["public query before AppWorld initialization"])
        worlds=world_runner()
        second=embedding(["public document after consecutive AppWorld initialization"])
        vectors=first["vectors"]+second["vectors"]
        if not (embedding.calls==2 and all(len(vector)==1024 for vector in vectors)):
            raise AssertionError("BGE/World ordering probe violated frozen vector contract")
        return worlds,{"embedding_calls":embedding.calls,"dimensions":1024,
                       "same_instance_across_worlds":True,"released":True}
    finally:
        embedding.close()


class InjectedChatTransport:
    def __init__(self):self.calls=[]
    def __call__(self,**kwargs):
        self.calls.append({k:v for k,v in kwargs.items() if k!="messages"})
        system=kwargs["messages"][0]["content"]
        if "Return exactly one JSON object" in system:
            content='{"status":"success","rationale":"Visible public tool observations support completion."}'
        else:
            content='[{"title":"Verify the target set","description":"Use when a task selects a filtered collection.","content":"Enumerate the visible collection, apply every public filter, then perform the requested action."}]'
        return {"choices":[{"message":{"content":content}}],
                "usage":{"prompt_tokens":120,"completion_tokens":40}}


class InjectedLocalBGEBackend:
    def __init__(self):self.calls=[]
    def __call__(self,texts):
        self.calls.append(tuple(texts))
        # Fixed 1024-d vectors exercise the production contract without model/network I/O.
        values=[[float((sum(map(ord,text))+i)%251+1) for i in range(1024)] for text in texts]
        return {"vectors":values,"input_tokens":max(1,len(texts[0].split())),
                "peak_device_memory_bytes":64*1024*1024}


# Historical Gemini tests/config remain reproducible; the new preflight does not use it.
class InjectedEmbeddingTransport:
    def __init__(self):self.calls=[]
    def __call__(self,**kwargs):
        self.calls.append({k:v for k,v in kwargs.items() if k!="text"})
        raw=hashlib.sha256(kwargs["text"].lower().encode()).digest()
        values=[float(raw[i%len(raw)]+1) for i in range(kwargs["output_dimensionality"])]
        return {"values":values,"input_tokens":max(1,len(kwargs["text"].split()))}


def _make_adapter(owner,task_id,bank,ledger,counters,chat,embedding,manifest):
    meter=MemoryProviderMeter(ledger,task_id,RB_METHOD,manifest["memory_operation_max_calls"])
    judge,extractor=bind_chat_clients(model=manifest["model_id"],transport=chat,
        count_messages=counters.count_messages,meter=meter,max_output_tokens=manifest["model_max_output_tokens"],
        input_usd_per_million=manifest["input_usd_per_million"],
        output_usd_per_million=manifest["output_usd_per_million"])
    if manifest["reasoningbank"]["embedding_provider"] in {"Local FlagEmbedding","Local Transformers"}:
        embedder=ProductionLocalBGEEmbedder(embedding,meter,counters.count_text,LocalBGEConfig())
    else:
        embedder=ProductionGeminiEmbedder(embedding,meter,counters.count_text,dimensions=3072,
            input_usd_per_million=manifest["reasoningbank"]["embedding_input_usd_per_million"])
    adapter=ReasoningBankAdapter(owner,judge,extractor,embedder,counters.count_text,
        RBConfig(memory_tokens=manifest["memory_injection_tokens"],storage_bytes=262144,
                 embedding_model=manifest["reasoningbank"]["embedding_model"]),bank)
    return adapter,meter


def run_reasoningbank_preflight(manifest,bundle,appworld_root):
    if type(manifest.get("real_execution_authorized")) is not bool: raise ValueError("Manifest authorization state missing")
    if tuple(manifest["methods"])!=ALL_METHODS: raise ValueError("Six-method matrix is not frozen")
    configs=validate_all_runtime_configs(manifest,appworld_root)
    is_local=manifest["reasoningbank"]["embedding_provider"] in {"Local FlagEmbedding","Local Transformers"}
    dependency=(audit_local_bge_runtime(manifest["reasoningbank"]["embedding_snapshot_path"])
                if is_local else {"ready":True,"checks":{"historical_gemini_config":True},"network_calls":0})
    real_local=bool(is_local and manifest["reasoningbank"].get("preflight_real_local_embedding"))
    if real_local:
        ordering_backend=TransformersBGEBackend(manifest["reasoningbank"]["embedding_snapshot_path"])
        worlds,ordering_probe=_bge_loaded_world_probe(ordering_backend,
            lambda:preflight_world_initialization(manifest,bundle,appworld_root))
    else:
        worlds=preflight_world_initialization(manifest,bundle,appworld_root)
        ordering_probe={"embedding_calls":0,"dimensions":None,
                        "same_instance_across_worlds":False,"released":True}
    counters=bind_token_counters(bundle.tokenizer_factory(manifest["model_id"]))
    five=run_preflight(appworld_root,methods=METHODS,count_tokens=counters.count_text,
                       python_executable=manifest["python_executable"])
    shared=BudgetLedger(manifest["per_task_usd"],manifest["per_method_usd"],
                        manifest["experiment_total_usd"])
    chat=InjectedChatTransport()
    embedding=(TransformersBGEBackend(manifest["reasoningbank"]["embedding_snapshot_path"])
               if real_local else InjectedLocalBGEBackend() if is_local else InjectedEmbeddingTransport())
    owner="preflight:reasoningbank"
    bank=None;rows=[];hooks=[]
    for position,(task_id,instruction) in enumerate(zip(manifest["task_ids"],manifest["pilot_public_instructions"]),1):
        adapter,meter=_make_adapter(owner,task_id,bank,shared,counters,chat,embedding,manifest)
        hook=ReasoningBankProductionHook(adapter);before=adapter.snapshot()
        context,audit=hook.retrieve_audited(instruction)
        ep,envelope=_episode(task_id,instruction)
        formed,_=hook.update_actor_view(envelope,owner+":"+task_id,task_id)
        after=adapter.snapshot();bank=adapter.bank;hooks.append(hook)
        rows.append({"position":position,"task_id":task_id,"empty_before":position==1 and not context,
          "retrieved_entries":audit["retrieved_entries"],"injected_items":audit["injected_items"],
          "formed":formed["stored"],"snapshot_changed":before!=after,"snapshot_bytes":len(after.encode()),
          "operations":meter.summary(),"operation_count":len(meter.events),
          "memory_tokens":audit["tokens"],"under_memory_budget":audit["tokens"]<=manifest["memory_injection_tokens"]})
    # T2 must retrieve T1 and then append T2, all with exactly four Provider operations.
    if not (rows[0]["operation_count"]==4 and rows[1]["operation_count"]==4 and rows[1]["injected_items"]>0):
        raise AssertionError("ReasoningBank T1->T2 lifecycle incomplete")
    # Failure after Judge must leave the bank unchanged; paid/attempted operations remain audited.
    before=bank.snapshot();bad_chat=InjectedChatTransport()
    def malformed(**kwargs):
        response=bad_chat(**kwargs)
        if kwargs["temperature"]==1.0:response["choices"][0]["message"]["content"]="not-json"
        return response
    adapter,meter=_make_adapter(owner,"rollback",bank,shared,counters,malformed,embedding,manifest)
    rollback=False
    try:
        ep,envelope=_episode("rollback","public rollback fixture")
        ReasoningBankProductionHook(adapter).update_actor_view(envelope,owner+":rollback","rollback")
    except ValueError:rollback=adapter.bank.snapshot()==before
    # Cap probe: a fifth operation is rejected before transport.
    tiny=BudgetLedger(.03,.10,.36);cap_meter=MemoryProviderMeter(tiny,"cap",RB_METHOD,4)
    cap_rejected=False
    for _ in range(4):
        cap_meter.events.append(type(meter.events[0])("Embedding","cap",RB_METHOD,"mock","mock",1,0,0.0,0.0,0.001,"success"))
    try:cap_meter.begin("Embedding","mock","mock",0.0)
    except RuntimeError:cap_rejected=True
    snapshots=[json.dumps(x,sort_keys=True) for x in [row for row in five["methods"]]]+[bank.snapshot()]
    local_rows=[x for x in shared.rows if x.role=="embedding"]
    local_accounting=(bool(local_rows) and all(x.api_calls==0 and x.usd==0.0 and x.provider=="Local Transformers"
                                               for x in local_rows)) if is_local else True
    missing_auth=True
    if not is_local:
        try:GeminiDeveloperAPITransport(api_key="");missing_auth=False
        except RuntimeError:pass
    embedding_call_count=embedding.calls if type(embedding.calls) is int else len(embedding.calls)
    if real_local:embedding.close()
    return {"status":"READY_TO_REQUEST_AUTHORIZATION" if all((rollback,cap_rejected,local_accounting,dependency["ready"],missing_auth)) else "NOT_READY",
      "paid_calls":0,"network_calls":0,"agent_runs":0,"official_evaluations":0,
      "runtime_configs_validated":len(configs),"world_preflight":worlds,"five_method_preflight":five,
      "reasoningbank_tasks":rows,"chat_calls":len(chat.calls),"embedding_calls":embedding_call_count,
      "real_local_embedding_preflight":real_local,
      "bge_loaded_before_world_probe":ordering_probe,
      "roles":sorted({x.role for x in shared.rows}),"total_mock_usd":sum(x.usd for x in shared.rows),
      "provider_latency_positive":all(x.latency_seconds>0 for x in shared.rows if x.api_calls),
      "rollback_safe":rollback,"local_embedding_api_cost_zero":local_accounting,
      "local_embedding_storage_bytes":sum(x.storage_bytes for x in local_rows),
      "local_embedding_runtime":dependency,
      "missing_gemini_auth_fails_closed":missing_auth,
      "fifth_memory_operation_rejected":cap_rejected,"snapshots_isolated":len(snapshots)==len(set(snapshots)),
      "official_score_absent":SCORE_SENTINEL not in canonical(json.loads(bank.snapshot()))}
