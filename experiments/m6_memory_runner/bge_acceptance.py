"""Offline CUDA acceptance for the pinned local BGE-M3 backend."""
import argparse,gc,json,math,time

import psutil
import torch

from baselines.reasoningbank.local_embedding import LocalBGEConfig,TransformersBGEBackend


def cosine(a,b): return sum(x*y for x,y in zip(a,b))


def timed(backend,text):
    started=time.perf_counter();result=backend([text]);elapsed=time.perf_counter()-started
    vector=tuple(float(x) for x in result["vectors"][0])
    return result,vector,float(elapsed)


def run(snapshot):
    config=LocalBGEConfig();process=psutil.Process();rss0=process.memory_info().rss
    torch.cuda.empty_cache()
    started=time.perf_counter();first=TransformersBGEBackend(snapshot,config);load1=time.perf_counter()-started
    rss_loaded=process.memory_info().rss
    public="Follow every artist connected to at least one publicly visible liked song."
    r1,v1,cold=timed(first,public);r2,v2,hot=timed(first,public)
    documents=[public,"Unfollow artists outside the visible liked-song target set."]
    doc_vectors=[timed(first,x)[1] for x in documents]
    query=timed(first,"Find artists represented in my visible liked songs.")[1]
    scores=[cosine(query,x) for x in doc_vectors];top=max(range(len(scores)),key=scores.__getitem__)
    long_text="visible constraint "*900
    encoded=first._tokenizer(long_text,truncation=True,max_length=config.max_length)
    truncated_tokens=len(encoded["input_ids"])
    first.close();del first;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    after_release=int(torch.cuda.memory_allocated())
    started=time.perf_counter();second=TransformersBGEBackend(snapshot,config);load2=time.perf_counter()-started
    r3,v3,reload_encode=timed(second,public);second.close();del second;gc.collect();torch.cuda.empty_cache()
    max_delta=max(abs(a-b) for a,b in zip(v1,v2));reload_delta=max(abs(a-b) for a,b in zip(v1,v3))
    return {"config":config.__dict__,"torch":torch.__version__,"torch_cuda":torch.version.cuda,
      "device":torch.cuda.get_device_name(0),"dimension":len(v1),"finite":all(math.isfinite(x) for x in v1),
      "norm":math.sqrt(sum(x*x for x in v1)),"repeat_max_abs_delta":max_delta,
      "reload_max_abs_delta":reload_delta,"document_query_cosine_scores":scores,"top_k_index":top,
      "input_tokens":r1["input_tokens"],"truncated_long_input_tokens":truncated_tokens,
      "latency_seconds":{"first_load":load1,"cold_encode":cold,"hot_encode":hot,
                         "second_load":load2,"reload_encode":reload_encode},
      "memory_bytes":{"rss_before":rss0,"rss_loaded":rss_loaded,"rss_load_delta":rss_loaded-rss0,
                      "cuda_peak_encode":r1["peak_device_memory_bytes"],
                      "cuda_allocated_after_release":after_release},
      "checks":{"cuda":torch.cuda.is_available(),"dimension_1024":len(v1)==1024,
                "finite":all(math.isfinite(x) for x in v1),"unit_norm":abs(math.sqrt(sum(x*x for x in v1))-1)<1e-5,
                "repeat_stable":max_delta<1e-5,"reload_stable":reload_delta<1e-5,
                "cosine_top_k":top==0,"max_length_512":truncated_tokens==512,
                "released":after_release<=16*1024*1024}}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("snapshot");a=p.parse_args()
    print(json.dumps(run(a.snapshot),sort_keys=True))
