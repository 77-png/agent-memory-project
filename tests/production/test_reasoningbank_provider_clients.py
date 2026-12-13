import json
from pathlib import Path

import pytest

from baselines.reasoningbank.providers import (GeminiDeveloperAPITransport, MemoryProviderMeter,
    ProductionGeminiEmbedder, bind_chat_clients)
from m6_memory_runner.metering import BudgetLedger
from m6_memory_runner.reasoningbank_preflight import InjectedChatTransport,InjectedEmbeddingTransport


def counter(messages): return sum(len(x["content"].split())+2 for x in messages)


def test_judge_extractor_embedding_roles_temperature_usage_cost_and_normalization(monkeypatch):
    ledger=BudgetLedger(.03,.10,.36);meter=MemoryProviderMeter(ledger,"t","ReasoningBank-Adapted",4)
    chat=InjectedChatTransport();embed=InjectedEmbeddingTransport()
    judge,extractor=bind_chat_clients(model="deepseek-flash",transport=chat,count_messages=counter,meter=meter)
    judgment=judge.judge("q",({"text":"visible"},));items=extractor.extract("q",({"text":"visible"},),judgment)
    vector=ProductionGeminiEmbedder(embed,meter,lambda text:3).embed("q","RETRIEVAL_DOCUMENT")
    assert judgment.status=="success" and len(items)==1 and len(vector)==3072
    assert abs(sum(x*x for x in vector)-1)<1e-9
    assert [x["temperature"] for x in chat.calls]==[0.0,1.0]
    assert {x.role for x in ledger.rows}=={"judge","extractor","embedding"}
    assert all(x.latency_seconds>0 and x.api_calls==1 and x.reserved_usd>=x.usd for x in ledger.rows)


def test_multiple_items_are_one_extractor_operation_and_fifth_call_fails_before_transport():
    ledger=BudgetLedger(.03,.10,.36);meter=MemoryProviderMeter(ledger,"t","ReasoningBank-Adapted",4)
    chat=InjectedChatTransport()
    original=chat.__call__
    def three(**kwargs):
        out=original(**kwargs)
        if kwargs["temperature"]==1.0:
            item={"title":"t","description":"d","content":"c"}
            out["choices"][0]["message"]["content"]=json.dumps([item,item,item])
        return out
    judge,extractor=bind_chat_clients(model="deepseek-flash",transport=three,count_messages=counter,meter=meter)
    j=judge.judge("q",({"text":"v"},));assert len(extractor.extract("q",({"text":"v"},),j))==3
    emb=ProductionGeminiEmbedder(InjectedEmbeddingTransport(),meter,lambda text:1)
    emb.embed("q","RETRIEVAL_QUERY");emb.embed("q","RETRIEVAL_DOCUMENT")
    with pytest.raises(RuntimeError):emb.embed("q","RETRIEVAL_QUERY")
    assert len(chat.calls)==2


def test_missing_gemini_credentials_fails_closed(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    with pytest.raises(RuntimeError):GeminiDeveloperAPITransport()


def test_gemini_rest_contract_without_network():
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return json.dumps({"embedding":{"values":[1.0]*3072},
                                          "usageMetadata":{"promptTokenCount":7}}).encode()
    captured={}
    def opener(request,timeout):
        captured.update(url=request.full_url,headers=dict(request.header_items()),body=json.loads(request.data),timeout=timeout)
        return Response()
    result=GeminiDeveloperAPITransport(api_key="fixture-not-a-real-key",opener=opener)(
        model="gemini-embedding-001",text="fixture",task_type="RETRIEVAL_QUERY",output_dimensionality=3072)
    assert result["input_tokens"]==7 and len(result["values"])==3072
    assert captured["url"].endswith("/v1beta/models/gemini-embedding-001:embedContent")
    assert captured["body"]["taskType"]=="RETRIEVAL_QUERY"
    assert "X-goog-api-key" in captured["headers"]
