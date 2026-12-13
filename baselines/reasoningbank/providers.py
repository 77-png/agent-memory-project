"""Fail-closed production clients with injected transports and unified metering.

Importing this module performs no credential lookup and no network access.
"""
from dataclasses import asdict, dataclass
import math
import os
import time
import json
from urllib.request import Request, urlopen

from .prompts import (FAILURE_EXTRACT_SYSTEM, JUDGE_SYSTEM, SUCCESS_EXTRACT_SYSTEM,
                      parse_json_array, parse_json_object, trajectory_user_message)
from .schema import MemoryItem, ProxyJudgment


@dataclass(frozen=True)
class ProviderEvent:
    role: str
    task_id: str
    method: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    actual_usd: float
    reserved_usd: float
    latency_seconds: float
    status: str
    error_type: str | None = None
    api_calls: int = 1
    storage_bytes: int = 0
    compute_device: str | None = None
    peak_device_memory_bytes: int | None = None

    def __post_init__(self):
        if self.role not in {"Judge","Extractor","Embedding"} or self.status not in {
                "success","provider_failure","budget_rejected","contract_failure"}:
            raise ValueError("Invalid Provider event role/status")
        if any(type(x) is not int or x < 0 for x in (self.input_tokens,self.output_tokens)):
            raise ValueError("Invalid Provider token usage")
        if type(self.api_calls) is not int or self.api_calls not in {0,1} or type(self.storage_bytes) is not int or self.storage_bytes < 0:
            raise ValueError("Invalid Provider call/storage usage")
        if self.peak_device_memory_bytes is not None and (type(self.peak_device_memory_bytes) is not int or self.peak_device_memory_bytes < 0):
            raise ValueError("Invalid Provider compute usage")
        if any(type(x) is not float or x < 0 or not math.isfinite(x) for x in
               (self.actual_usd,self.reserved_usd,self.latency_seconds)):
            raise ValueError("Invalid Provider cost/latency")


class MemoryProviderMeter:
    """Per-task operation cap plus shared hierarchical dollar ledger."""
    def __init__(self, shared_ledger, task_id, method, call_limit=4, memory_usd_limit=.01,clock=None):
        if type(call_limit) is not int or call_limit <= 0: raise ValueError("Invalid memory call limit")
        if type(memory_usd_limit) is not float or memory_usd_limit<=0: raise ValueError("Invalid memory USD limit")
        self.shared_ledger,self.task_id,self.method,self.call_limit=shared_ledger,task_id,method,call_limit
        self.memory_usd_limit=memory_usd_limit
        self.clock=clock or time.perf_counter
        self.events=[]

    def begin(self, role, provider, model, reserved_usd):
        if len(self.events) >= self.call_limit:
            event=ProviderEvent(role,self.task_id,self.method,provider,model,0,0,0.0,float(reserved_usd),0.0,
                                "budget_rejected","MemoryOperationLimit")
            self.events.append(event)
            raise RuntimeError("ReasoningBank memory operation cap exceeded")
        if sum(x.actual_usd for x in self.events)+reserved_usd>self.memory_usd_limit+1e-12:
            self.events.append(ProviderEvent(role,self.task_id,self.method,provider,model,0,0,0.0,
                               float(reserved_usd),0.0,"budget_rejected","MemoryUSDBudget"))
            raise RuntimeError("ReasoningBank memory USD reservation exceeded")
        try:self.shared_ledger.reserve(self.task_id,self.method,float(reserved_usd))
        except Exception as exc:
            self.events.append(ProviderEvent(role,self.task_id,self.method,provider,model,0,0,0.0,
                               float(reserved_usd),0.0,"budget_rejected",type(exc).__name__))
            raise

    def finish(self, event):
        if not isinstance(event,ProviderEvent): raise TypeError("Invalid Provider event")
        if event.status=="success":
            # Imported lazily so the baseline package remains reusable.
            from m6_memory_runner.metering import Usage
            role={"Judge":"judge","Extractor":"extractor","Embedding":"embedding"}[event.role]
            self.shared_ledger.record(Usage(role,self.task_id,self.method,input_tokens=event.input_tokens,
                output_tokens=event.output_tokens,api_calls=event.api_calls,usd=event.actual_usd,
                latency_seconds=event.latency_seconds,provider=event.provider,model=event.model,
                reserved_usd=event.reserved_usd,status=event.status,storage_bytes=event.storage_bytes))
        self.events.append(event)

    def summary(self): return [asdict(x) for x in self.events]


class InvalidMemoryModelOutput(ValueError):
    pass


def _response_content(response):
    try:return response["choices"][0]["message"]["content"]
    except (KeyError,IndexError,TypeError) as exc: raise InvalidMemoryModelOutput("Chat response content missing") from exc


def _chat_usage(response):
    usage=response.get("usage") if type(response) is dict else None
    if type(usage) is not dict: raise ValueError("Chat Provider usage missing")
    p,o=usage.get("prompt_tokens"),usage.get("completion_tokens")
    if type(p) is not int or p<0 or type(o) is not int or o<0: raise ValueError("Invalid chat usage")
    return p,o


class _ChatOperation:
    provider="DeepSeek Official API"
    def __init__(self, role, model, temperature, max_output_tokens, transport, count_messages, meter,
                 input_usd_per_million, output_usd_per_million):
        if role not in {"Judge","Extractor"} or not callable(transport) or not callable(count_messages):
            raise ValueError("Invalid chat operation binding")
        self.role,self.model,self.temperature=role,model,temperature
        self.max_output_tokens,self.transport,self.count_messages=max_output_tokens,transport,count_messages
        self.meter=meter;self.input_rate=input_usd_per_million;self.output_rate=output_usd_per_million

    def call(self,messages):
        estimated=self.count_messages(messages)
        if type(estimated) is not int or estimated<0: raise ValueError("Invalid chat token estimate")
        reserved=float((estimated*self.input_rate+self.max_output_tokens*self.output_rate)/1e6)
        self.meter.begin(self.role,self.provider,self.model,reserved);started=self.meter.clock()
        try:
            response=self.transport(model=self.model,messages=messages,temperature=self.temperature,
                                    max_tokens=self.max_output_tokens)
            elapsed=float(self.meter.clock()-started);p,o=_chat_usage(response)
            actual=float((p*self.input_rate+o*self.output_rate)/1e6)
            event=ProviderEvent(self.role,self.meter.task_id,self.meter.method,self.provider,self.model,p,o,
                                actual,reserved,elapsed,"success")
            self.meter.finish(event)
        except Exception as exc:
            self.meter.events.append(ProviderEvent(self.role,self.meter.task_id,self.meter.method,self.provider,
                self.model,0,0,0.0,reserved,float(self.meter.clock()-started),"provider_failure",type(exc).__name__))
            raise
        return _response_content(response)


class ProductionJudge:
    def __init__(self,operation):
        if not isinstance(operation,_ChatOperation) or operation.role!="Judge": raise TypeError("Invalid Judge operation")
        self.operation=operation
    def judge(self,public_query,actor_visible_trajectory):
        text=self.operation.call([{"role":"system","content":JUDGE_SYSTEM},
            {"role":"user","content":trajectory_user_message(public_query,actor_visible_trajectory)}])
        try:
            value = parse_json_object(text)
            if set(value) != {"status", "rationale"}:
                raise ValueError("Invalid Judge output fields")
            return ProxyJudgment.from_dict(value)
        except (ValueError, TypeError) as exc:
            raise InvalidMemoryModelOutput("Invalid Judge output") from exc


class ProductionExtractor:
    def __init__(self,operation):
        if not isinstance(operation,_ChatOperation) or operation.role!="Extractor": raise TypeError("Invalid Extractor operation")
        self.operation=operation
    def extract(self,public_query,actor_visible_trajectory,judgment):
        system=SUCCESS_EXTRACT_SYSTEM if judgment.status=="success" else FAILURE_EXTRACT_SYSTEM
        text=self.operation.call([{"role":"system","content":system},
            {"role":"user","content":trajectory_user_message(public_query,actor_visible_trajectory,judgment)}])
        try:
            values = parse_json_array(text)
            if not 1 <= len(values) <= 3:
                raise ValueError("Extractor must return 1-3 items")
            return tuple(MemoryItem.from_dict(x) for x in values)
        except (ValueError, TypeError) as exc:
            raise InvalidMemoryModelOutput("Invalid Extractor output") from exc


class ProductionGeminiEmbedder:
    provider="Gemini Developer API"
    model_id="gemini-embedding-001"
    def __init__(self,transport,meter,estimate_tokens,dimensions=3072,input_usd_per_million=.15):
        if not callable(transport) or not callable(estimate_tokens) or dimensions!=3072:
            raise ValueError("Invalid Gemini embedding binding")
        self.transport,self.meter,self.estimate_tokens=transport,meter,estimate_tokens
        self.dimensions,self.input_rate=dimensions,input_usd_per_million
    def embed(self,text,task_type):
        if task_type not in {"RETRIEVAL_DOCUMENT","RETRIEVAL_QUERY"}: raise ValueError("Invalid task type")
        estimated=max(self.estimate_tokens(text),len(text.encode("utf-8"))+8)
        if type(estimated) is not int or estimated<0 or estimated>2040:
            raise ValueError("Embedding input exceeds conservative gemini-embedding-001 limit")
        reserved=float(estimated*self.input_rate/1e6)
        self.meter.begin("Embedding",self.provider,self.model_id,reserved);started=self.meter.clock()
        try:
            result=self.transport(model=self.model_id,text=text,task_type=task_type,
                                  output_dimensionality=self.dimensions)
            if type(result) is not dict or set(result)!={"values","input_tokens"}:
                raise ValueError("Embedding response/usage missing")
            values=result["values"];tokens=result["input_tokens"]
            if type(values) not in (list,tuple) or len(values)!=self.dimensions or type(tokens) is not int or tokens<0:
                raise ValueError("Invalid embedding response")
            vector=tuple(float(x) for x in values);norm=math.sqrt(sum(x*x for x in vector))
            if not math.isfinite(norm) or norm==0: raise ValueError("Invalid embedding norm")
            vector=tuple(x/norm for x in vector);actual=float(tokens*self.input_rate/1e6)
            self.meter.finish(ProviderEvent("Embedding",self.meter.task_id,self.meter.method,self.provider,
                self.model_id,tokens,0,actual,reserved,float(self.meter.clock()-started),"success"))
            return vector
        except Exception as exc:
            self.meter.events.append(ProviderEvent("Embedding",self.meter.task_id,self.meter.method,self.provider,
                self.model_id,0,0,0.0,reserved,float(self.meter.clock()-started),"provider_failure",type(exc).__name__))
            raise


class GeminiDeveloperAPITransport:
    """Gemini Developer API v1beta REST transport; no SDK or silent fallback."""
    api_base="https://generativelanguage.googleapis.com/v1beta"
    def __init__(self,api_key=None,opener=None):
        key=os.environ.get("GEMINI_API_KEY") if api_key is None else api_key
        if not key: raise RuntimeError("GEMINI_API_KEY is required; no embedding fallback is permitted")
        self._key,self._opener=key,opener or urlopen
    def __call__(self,*,model,text,task_type,output_dimensionality):
        body=json.dumps({"content":{"parts":[{"text":text}]},"taskType":task_type,
                         "outputDimensionality":output_dimensionality}).encode()
        request=Request(f"{self.api_base}/models/{model}:embedContent",data=body,method="POST",
                        headers={"Content-Type":"application/json","x-goog-api-key":self._key})
        with self._opener(request,timeout=60) as raw:response=json.loads(raw.read())
        embedding=response.get("embedding") if type(response) is dict else None
        metadata=response.get("usageMetadata") if type(response) is dict else None
        tokens=next((metadata.get(k) for k in ("promptTokenCount","inputTokenCount","totalTokenCount")
                     if type(metadata) is dict and type(metadata.get(k)) is int),None)
        if type(embedding) is not dict or type(embedding.get("values")) is not list or type(tokens) is not int:
            raise ValueError("Gemini embedding values or authoritative usage metadata missing")
        return {"values":embedding["values"],"input_tokens":tokens}


# Compatibility name retained for the already-written offline preflight.
GoogleGenAIEmbeddingTransport=GeminiDeveloperAPITransport


def bind_chat_clients(*,model,transport,count_messages,meter,max_output_tokens=2048,
                      input_usd_per_million=.30,output_usd_per_million=1.20):
    judge=_ChatOperation("Judge",model,0.0,max_output_tokens,transport,count_messages,meter,
                         input_usd_per_million,output_usd_per_million)
    extractor=_ChatOperation("Extractor",model,1.0,max_output_tokens,transport,count_messages,meter,
                             input_usd_per_million,output_usd_per_million)
    return ProductionJudge(judge),ProductionExtractor(extractor)


def bind_production_clients(*,manifest,chat_transport,count_messages,count_text,meter,
                            embedding_transport=None, local_embedding_backend=None):
    """Bind a frozen embedding backend; no fallback between local and remote."""
    rb=manifest["reasoningbank"]
    if rb["judge_model"]!=manifest["model_id"] or rb["extractor_model"]!=manifest["model_id"]:
        raise ValueError("ReasoningBank Judge/Extractor must share the frozen Actor backbone")
    judge,extractor=bind_chat_clients(model=manifest["model_id"],transport=chat_transport,
        count_messages=count_messages,meter=meter,max_output_tokens=manifest["model_max_output_tokens"],
        input_usd_per_million=manifest["input_usd_per_million"],
        output_usd_per_million=manifest["output_usd_per_million"])
    if rb["embedding_provider"] in {"Local FlagEmbedding","Local Transformers"}:
        from .local_embedding import LocalBGEConfig, ProductionLocalBGEEmbedder
        if local_embedding_backend is None:
            from .local_embedding import TransformersBGEBackend
            local_embedding_backend=TransformersBGEBackend(rb["embedding_snapshot_path"],LocalBGEConfig())
        embedder=ProductionLocalBGEEmbedder(local_embedding_backend,meter,count_text,LocalBGEConfig())
    elif rb["embedding_provider"] == "Gemini Developer API":
        transport=embedding_transport or GeminiDeveloperAPITransport()
        embedder=ProductionGeminiEmbedder(transport,meter,count_text,
            dimensions=rb["embedding_dimensions"],
            input_usd_per_million=rb["embedding_input_usd_per_million"])
    else:
        raise ValueError("Unsupported frozen embedding provider")
    return judge,extractor,embedder
