import math
import pytest

from baselines.reasoningbank.local_embedding import (BGE_M3_REVISION, LocalBGEConfig,
    ProductionLocalBGEEmbedder, TransformersBGEBackend)
from baselines.reasoningbank.providers import MemoryProviderMeter
from m6_memory_runner.metering import BudgetLedger


class Backend:
    def __init__(self): self.calls=[]
    def __call__(self,texts):
        self.calls.append(tuple(texts))
        return {"vectors":[[1.0]*1024],"input_tokens":7,
                "peak_device_memory_bytes":123456}


def test_document_and_query_share_pinned_vector_contract_and_local_metering():
    ledger=BudgetLedger(.03,.10,.36)
    meter=MemoryProviderMeter(ledger,"t","ReasoningBank-Adapted",4)
    backend=Backend();embedder=ProductionLocalBGEEmbedder(backend,meter,lambda text:7)
    document=embedder.embed("same public text","RETRIEVAL_DOCUMENT")
    query=embedder.embed("same public text","RETRIEVAL_QUERY")
    assert document==query and len(document)==1024
    assert math.isclose(sum(x*x for x in document),1.0)
    assert embedder.model_id==f"BAAI/bge-m3@{BGE_M3_REVISION}"
    assert all(x.api_calls==0 and x.usd==0 for x in ledger.rows)
    assert [x.storage_bytes for x in ledger.rows]==[4096,0]
    assert all(x.provider=="Local Transformers" for x in ledger.rows)
    assert all(x.latency_seconds>0 for x in ledger.rows)
    assert meter.events[0].compute_device=="cuda:0"
    assert meter.events[0].peak_device_memory_bytes==123456


def test_local_embedding_rejects_invalid_types_dimensions_and_overlength():
    ledger=BudgetLedger(.03,.10,.36)
    meter=MemoryProviderMeter(ledger,"t","ReasoningBank-Adapted",4)
    embedder=ProductionLocalBGEEmbedder(Backend(),meter,lambda text:513)
    with pytest.raises(ValueError): embedder.embed("too long","RETRIEVAL_QUERY")
    with pytest.raises(TypeError): embedder.embed([],"RETRIEVAL_QUERY")
    bad=lambda texts:{"vectors":[[1.0]*3],"input_tokens":1,"peak_device_memory_bytes":0}
    with pytest.raises(ValueError): ProductionLocalBGEEmbedder(bad,meter,lambda text:1).embed("x","RETRIEVAL_DOCUMENT")


def test_real_backend_fails_closed_without_exact_snapshot(tmp_path):
    with pytest.raises(RuntimeError): TransformersBGEBackend(tmp_path/"missing",LocalBGEConfig())
    with pytest.raises(ValueError): LocalBGEConfig(dimensions=768)
