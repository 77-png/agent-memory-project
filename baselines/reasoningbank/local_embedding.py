"""Pinned, offline-only BGE-M3 dense embedding provider.

The real backend accepts only an already downloaded Hugging Face snapshot.  It
never resolves a model id over the network and exposes one identical encoding
path for documents and queries.
"""
from dataclasses import dataclass
import math
from pathlib import Path

from .providers import ProviderEvent


BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


@dataclass(frozen=True)
class LocalBGEConfig:
    model_id: str = "BAAI/bge-m3"
    revision: str = BGE_M3_REVISION
    dimensions: int = 1024
    max_length: int = 512
    batch_size: int = 1
    device: str = "cuda:0"
    precision: str = "float16"
    pooling: str = "cls"
    normalize_embeddings: bool = True
    dense_only: bool = True

    def __post_init__(self):
        if (self.model_id != "BAAI/bge-m3" or self.revision != BGE_M3_REVISION or
            self.dimensions != 1024 or self.max_length != 512 or self.batch_size != 1 or
            self.device != "cuda:0" or self.precision != "float16" or
            self.pooling != "cls" or self.normalize_embeddings is not True or
            self.dense_only is not True):
            raise ValueError("Local BGE-M3 inference configuration is not frozen")


class TransformersBGEBackend:
    """Minimal dense/CLS backend using only local Transformers assets."""
    def __init__(self, snapshot_path, config=LocalBGEConfig()):
        self.config = config
        path = Path(snapshot_path)
        if path.name != config.revision or not path.is_dir():
            raise RuntimeError("Pinned BGE-M3 snapshot is unavailable")
        required = ("config.json", "pytorch_model.bin", "tokenizer.json")
        if any(not (path / name).is_file() for name in required):
            raise RuntimeError("Pinned BGE-M3 snapshot is incomplete")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("PyTorch/Transformers dependencies are unavailable") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU fallback is forbidden")
        self._torch = torch
        self._device = torch.device(config.device)
        self._tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self._model = AutoModel.from_pretrained(str(path), local_files_only=True,
                                                torch_dtype=torch.float16)
        self._model.to(self._device).eval()
        self.calls=0

    def __call__(self, texts):
        if type(texts) is not list or not texts or not all(type(x) is str and x.strip() for x in texts):
            raise TypeError("BGE-M3 backend requires non-empty list[str]")
        self.calls+=1
        torch=self._torch
        encoded=self._tokenizer(texts,padding=True,truncation=True,
                                max_length=self.config.max_length,return_tensors="pt")
        token_count=int(encoded["attention_mask"].sum().item())
        encoded={k:v.to(self._device) for k,v in encoded.items()}
        torch.cuda.reset_peak_memory_stats(0)
        with torch.inference_mode():
            output=self._model(**encoded).last_hidden_state[:,0]
            output=torch.nn.functional.normalize(output.float(),p=2,dim=-1)
        torch.cuda.synchronize(0)
        peak=int(torch.cuda.max_memory_allocated(0))
        vectors=output.cpu().tolist()
        return {"vectors":vectors,"input_tokens":token_count,
                "peak_device_memory_bytes":peak}

    def close(self):
        torch=self._torch
        self._model.to("cpu")
        del self._model,self._tokenizer
        torch.cuda.empty_cache()


def audit_local_bge_runtime(snapshot_path, load_model=False):
    """Zero-network dependency/snapshot audit; optionally loads one pinned model."""
    path=Path(snapshot_path);checks={}
    checks["snapshot_revision_path"] = path.name == BGE_M3_REVISION and path.is_dir()
    checks["snapshot_files"] = checks["snapshot_revision_path"] and all(
        (path/name).is_file() for name in ("config.json","pytorch_model.bin","tokenizer.json"))
    try:
        import torch
        checks["torch_import"] = True
        checks["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        checks["torch_import"] = checks["cuda_available"] = False
    try:
        import transformers  # noqa: F401
        checks["transformers_import"] = True
    except ImportError:
        checks["transformers_import"] = False
    checks["model_load"] = False
    if load_model and all(checks.values()):
        backend=TransformersBGEBackend(path)
        checks["model_load"] = backend is not None
        backend.close()
        del backend
    elif not load_model:
        checks["model_load"] = None
    return {"ready":all(v is True for k,v in checks.items() if k!="model_load") and
                    (checks["model_load"] in (True,None)),"checks":checks,"network_calls":0}


class ProductionLocalBGEEmbedder:
    """Metered local vector provider compatible with ReasoningBankAdapter."""
    provider = "Local Transformers"

    def __init__(self, backend, meter, estimate_tokens, config=LocalBGEConfig()):
        if not callable(backend) or not callable(estimate_tokens):
            raise ValueError("Invalid local BGE-M3 binding")
        self.backend, self.meter, self.estimate_tokens, self.config = backend, meter, estimate_tokens, config
        self.model_id = f"{config.model_id}@{config.revision}"

    def embed(self, text, task_type):
        if type(text) is not str or not text.strip():
            raise TypeError("Embedding text must be non-empty str")
        if task_type not in {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"}:
            raise ValueError("Invalid task type")
        estimated = self.estimate_tokens(text)
        if type(estimated) is not int or estimated < 0:
            raise ValueError("Invalid local embedding token estimate")
        if estimated > self.config.max_length:
            raise ValueError("Local BGE-M3 input exceeds frozen token limit")
        self.meter.begin("Embedding", self.provider, self.model_id, 0.0)
        started = self.meter.clock()
        try:
            result = self.backend([text])
            if type(result) is not dict or set(result) != {"vectors", "input_tokens", "peak_device_memory_bytes"}:
                raise ValueError("Invalid local embedding backend response")
            vectors = result["vectors"]
            if type(vectors) not in (list, tuple) or len(vectors) != 1:
                raise ValueError("Local embedding batch contract violated")
            values = vectors[0]
            if not hasattr(values, "__len__") or len(values) != self.config.dimensions:
                raise ValueError("Local embedding dimension mismatch")
            vector = tuple(float(x) for x in values)
            norm = math.sqrt(sum(x*x for x in vector))
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("Invalid local embedding norm")
            vector = tuple(x/norm for x in vector)
            observed = result["input_tokens"]
            if observed is not None and (type(observed) is not int or observed < 0):
                raise ValueError("Invalid local embedding token usage")
            peak = result["peak_device_memory_bytes"]
            if peak is not None and (type(peak) is not int or peak < 0):
                raise ValueError("Invalid local embedding resource usage")
            self.meter.finish(ProviderEvent("Embedding", self.meter.task_id, self.meter.method,
                self.provider, self.model_id, observed if observed is not None else estimated, 0,
                0.0, 0.0, float(self.meter.clock()-started), "success", api_calls=0,
                storage_bytes=self.config.dimensions*4 if task_type=="RETRIEVAL_DOCUMENT" else 0,
                compute_device=self.config.device,
                peak_device_memory_bytes=peak))
            return vector
        except Exception as exc:
            self.meter.events.append(ProviderEvent("Embedding", self.meter.task_id, self.meter.method,
                self.provider, self.model_id, 0, 0, 0.0, 0.0,
                float(self.meter.clock()-started), "provider_failure", type(exc).__name__,
                api_calls=0, compute_device=self.config.device))
            raise
