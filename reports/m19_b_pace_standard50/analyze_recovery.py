import csv, hashlib, itertools, json, math, random
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean,median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

O=Path(__file__).parent
A=Path("artifacts")
P=Path("reports/m16_a6_final_analysis")
OLD=A/"m16_a_unified_standard50_attempt_v1"
RUNS=dict(No_Memory=OLD/"no_memory",Basic_Strategy=OLD/"basic_strategy",
          Trajectory=OLD/"trajectory",ReasoningBank2048=A/"m16_a6_reasoningbank2048_standard50_attempt_v1",
          Original_CSEM=A/"m16_a5_original_csem_standard50_attempt_v1")
RUNS["PACE_Lite"]=A/"m19_b_pace_lite_standard50_recovery_attempt_v1"
def rd(p):return json.loads(p.read_bytes())
def rows(p,n):return [json.loads(l) for l in (p/(n+".jsonl")).read_text(encoding="utf8").splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(O/n).write_text(json.dumps(x,indent=2)+"\n",encoding="utf8")
def table(n,data):
    with (O/n).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

m=rd(P/"manifest.json")
assert all(sha(Path(k))==v for k,v in m["source_hashes"].items())
auth=Path(m["authorization_path"]);marker=Path(str(auth)+".consumed.json")
assert rd(marker)["state"]=="CONSUMED_FOR_SINGLE_ATTEMPT"
assert rd(marker)["manifest_sha256"]==rd(auth)["manifest_sha256"]==sha(P/"manifest.json")
tasks=rd(Path(m["parent_manifest"]))["tasks"]
ids=[t["task_id"] for t in tasks];assert len(set(ids))==50
prior=rd(P/"execution_analysis.json")
assert all(sha(Path(k))==v for k,v in prior["evidence"].items())
results={};aggregates=[]; resources=[];categories=[];curves=[];audit={}
for name,p in RUNS.items():
    r,w,u,t,a=[rows(p,n) for n in ("results","world_lifecycle","usage_settlement","telemetry","audit")]
    assert [x["task_id"] for x in r]==ids and [x["provenance"]["task_spec"] for x in r]==tasks
    assert [x["task_id"] for x in t if x.get("operation")=="task" and x["event"]=="operation_started"]==ids
    assert [x["task_id"] for x in t if x.get("operation")=="task" and x["event"]=="operation_settled"]==ids
    original_a=a
    if name=="PACE_Lite": a=a[:-1]
    assert len(w)==len({x[0]["session_id"] for x in w})==50 and a[-1]["event"]=="completed" and a[-1]["worlds"]==50
    assert all(sum(e["event"]=="close_succeeded" for e in x)==1 for x in w)
    req={x["request_id"]:x for x in u};assert len(req)==len(u) and all(x["status"]=="settled" and all(x["checks"].values()) for x in u)
    ledger=a[-1]["aggregate_ledger"]; actors=[x for x in ledger if x["role"]=="actor"]
    assert len(actors)==len(u)
    for e,x in zip(actors,u):
        assert e["usd"]==x["actual_usd"] and all(e[k]==x[k] for k in ("task_id","input_tokens","output_tokens","latency_seconds"))
    assert all(x["status"]=="success" for x in ledger)
    assert not any(x["provenance"].get("cost_state_may_be_incomplete") for x in r)
    b={x["category"]:(sha0:=hashlib.sha256(x["snapshot"].encode()).hexdigest(),len(x["snapshot"].encode())) for x in a if x["event"]=="initial_bank"}
    initial=sum(x[1] for x in b.values())
    assert len(b)==2
    changes=[x for x in t if x.get("operation")=="task_bank"]; assert len(changes)==50
    for x,c in zip(r,changes):
        k=c["partitions"][0];assert b[k]==(c["pre_sha256"],c["pre_bytes"]) and x["task_id"]==c["task_id"]
        b[k]=(c["post_sha256"],c["post_bytes"]);assert b[k][1]<=8388608
        if x["status"]!="completed": assert x["provenance"]["memory_rollback_verified"] and c["pre_sha256"]==c["post_sha256"]
    actual_memory=None; embedding_types={}
    if name=="ReasoningBank2048":
        assert all(not json.loads(e["snapshot"])["entries"] for e in a if e["event"]=="initial_bank")
        d=rows(p,"diagnostics"); ad=rows(p,"actor_diagnostics")
        sends={e["request_id"] for e in d if e["event"]=="memory_send"}
        resp={e["request_id"] for e in d if e["event"]=="memory_response"}
        meters={e["request_id"]:e["accounting"] for e in d if e["event"]=="memory_meter"}
        assert sends==resp==set(meters)
        def key(e):return (e["role"].lower(),e["task_id"],e["input_tokens"],e["output_tokens"],e["latency_seconds"],e.get("usd",e.get("actual_usd")))
        events=[e for x in r for e in x["provenance"]["memory_provider_events"]]
        assert Counter(map(key,events))==Counter(map(key,(e for e in ledger if e["role"]!="actor")))
        assert Counter(map(key,meters.values()))==Counter(map(key,(e for e in events if e["api_calls"])))
        actorresp=[e for e in ad if "raw_response" in e]
        assert set(req)=={e["settlement_request_id"] for e in actorresp} and len(actorresp)==len(req)
        assert all(e["settlement"]==req[e["settlement_request_id"]] for e in actorresp)
        transport=[e for e in d if e["event"]=="actor_transport"]
        assert len(transport)==len(actorresp)
        actual_memory=[e["task_id"] for e,x in zip(actorresp,transport) if x["memory"]!="(empty)"]
        embedding_types=Counter(e["task_type"] for e in d if e["event"]=="embedding")
        for task in ids:
            subset=[e for e in ledger if e["task_id"]==task]
            for subset_roles,cap in (({"actor"},.05),({"judge","extractor","embedding"},.02),(set(e["role"] for e in subset),.07)):
                past=0
                for e in subset:
                    if e["role"] in subset_roles:
                        assert past+e["reserved_usd"]<=cap+1e-10
                        past+=e["usd"]
                assert past<=cap+1e-10
        assert sum(e["usd"] for e in actors)<=2.5 and sum(e["usd"] for e in ledger if e["role"]!="actor")<=1
        assert sum(e["usd"] for e in ledger)<=3.5
        audit["rb_memory_request_ids"]=len(sends)
        audit["rb_peak_cuda_bytes"]=max(e["peak_device_memory_bytes"] or 0 for e in events)
        audit["rb_valid_extractor_responses"]=sum(e["event"]=="strict_json_schema" and e["request_id"] in {k for k,v in meters.items() if v["role"]=="Extractor"} and e["stage"]=="valid" for e in d)
    if name=="PACE_Lite":
        manifest=O/"recovery_manifest.json"
        authorization=Path(rd(manifest)["authorization_path"])
        marker_lite=rd(Path(str(authorization)+".consumed.json"))
        assert marker_lite["manifest_sha256"]==rd(authorization)["manifest_sha256"]==sha(manifest)
        assert a[0]["identity"]==rd(authorization)
        assert all(not rd0["rows"] for rd0 in (json.loads(v["snapshot"]) for v in a if v["event"]=="initial_bank"))
        assert original_a[-1]==dict(event="m19_arm_completed",attempts=50,arm="PACE-Lite")
        sent=rows(p,"sent"); raw=[v for v in rows(p,"actor_diagnostics") if "raw_response" in v]
        assert len(sent)==len(raw)==len(u) and all(0<=v["memory_tokens"]<=4000 for v in sent)
        assert [v["settlement_request_id"] for v in raw]==[v["request_id"] for v in u]
        assert all(v["settlement"]==q for v,q in zip(raw,u))
        actual_memory=[q["task_id"] for v,q in zip(sent,u) if v["memory_tokens"] and v["memory"]!="(empty)"]
        routing=rows(p,"routing")
        triggers=Counter(v["trigger"] for v in routing if v["event"]=="retrieval")
        save("lite_activation.json",dict(triggers=triggers,failures=Counter(x["failure_reason"] for x in r),
             transported_tasks=len(set(actual_memory)), transported_requests=len(actual_memory),
             max_memory_tokens=max(v["memory_tokens"] for v in sent),
             successes_with_memory=sum(x["official_success"] is True and x["task_id"] in actual_memory for x in r)))
    for role in ("actor","judge","extractor","embedding"):
        es=[e for e in ledger if e["role"]==role]
        resources.append(dict(method=name,role=role,operations=len(es),api_calls=sum(e["api_calls"] for e in es),
            input_tokens=sum(e["input_tokens"] for e in es),output_tokens=sum(e["output_tokens"] for e in es),
            latency_s=sum(e["latency_seconds"] for e in es),usd=sum(e["usd"] for e in es)))
    results[name]=r; wins=[x["official_success"] is True for x in r]; c=Counter(x["official_success"] for x in r)
    curve=[mean(wins[:i]) for i in range(1,51)]
    curves.extend(dict(method=name,position=i,task_id=task,cumulative_observed=curve[i-1],trailing10=mean(wins[max(0,i-10):i])) for i,task in enumerate(ids,1))
    for field in ("category","task_family"):
        for k in sorted({x[field] for x in tasks}):
            subset=[x["official_success"] for x,t0 in zip(r,tasks) if t0[field]==k]; cc=Counter(subset)
            categories.append(dict(method=name,group=k,n=len(subset),true=cc[True],false=cc[False],null=cc[None],observed=cc[True]/len(subset)))
    mem=[x["memory_operations"] for x in r]; usd=sum(x["usd"] for x in ledger)
    roles=[x["provenance"].get("role_accounting",{}) for x in r]
    length=[x["position"] for x in a if x["event"]=="actor_length_termination"]
    assert len(length)==sum(x["failure_reason"]=="actor_output_length" for x in r)
    aggregates.append(dict(method=name,n=50,true=c[True],false=c[False],null=c[None],observed=c[True]/50,coverage=(50-c[None])/50,
        aulc=mean(curve),actor_calls=len(u),world_steps=sum(e["event"]=="step_succeeded" for l in w for e in l),
        actor_input=sum(e["input_tokens"] for e in u),actor_output=sum(e["output_tokens"] for e in u),
        usd=usd,usd_per_observed_success=usd/c[True],wall_total_s=sum(x["wall_seconds"] for x in r),wall_median_s=median(x["wall_seconds"] for x in r),
        final_bank_bytes=sum(x[1] for x in b.values()),bank_growth_bytes=sum(x[1] for x in b.values())-initial,
        **{k:sum(x.get(k,0) or 0 for x in mem) for k in ("formation_formed","formation_added","retrieval_count","injection_count","injection_tokens")},
        packed_tasks=sum((x.get("injection_count") or 0)>0 for x in mem),
        transport_memory_requests=len(actual_memory) if actual_memory is not None else (0 if name=="No_Memory" else None),
        transport_memory_tasks=len(set(actual_memory)) if actual_memory is not None else (0 if name=="No_Memory" else None),
        length_continuations=len(length),budget_rejections=sum(e["event"]=="actor_reservation_rejection" for e in a),
        capacity_rejections=sum(e["event"]=="bank_capacity_rejection" for e in a),
        local_hash_embeddings=sum(x.get("embedding",{}).get("operations",0) for x in roles),
        local_hash_embedding_seconds=sum(x.get("embedding",{}).get("seconds",0) for x in roles)))
    audit[name]=dict(worlds_closed=50,settlements=len(u),unknown_fee_flags=0,bank=b,length_positions=length,
        embedding_types=embedding_types,files={x.as_posix():sha(x) for x in p.glob("*.jsonl")})

pairs=[]; detail=[]
for a,b in itertools.combinations(RUNS,2):
    xx=[(x["official_success"],y["official_success"]) for x,y in zip(results[a],results[b])]
    for i,(x,y) in enumerate(xx,1):
        detail.append(dict(a=a,b=b,position=i,task_id=ids[i-1],a_official=json.dumps(x),b_official=json.dumps(y),delta=int(x is True)-int(y is True)))
    for scope,z in (("all",xx),("both_official",[(x,y) for x,y in xx if None not in (x,y)])):
        diff=[int(x is True)-int(y is True) for x,y in z]; n=len(diff)
        plus,minus=diff.count(1),diff.count(-1); d=plus+minus
        rng=random.Random(1607); sims=sorted(mean(rng.choices(diff,k=n)) for _ in range(20000))
        pairs.append(dict(a=a,b=b,scope=scope,n=n,both=sum(x is True and y is True for x,y in z),a_only=plus,b_only=minus,
            neither=sum(x is not True and y is not True for x,y in z),delta=mean(diff),ci_low=sims[499],ci_high=sims[19499],
            mcnemar=min(1,2*sum(math.comb(d,i) for i in range(min(plus,minus)+1))/2**d)))
for scope in ("all","both_official"):
    last=0; group=sorted((x for x in pairs if x["scope"]==scope),key=lambda x:x["mcnemar"])
    for i,x in enumerate(group):
        last=max(last,min(1,x["mcnemar"]*(len(group)-i)));x["holm_p"]=last
for n,x in (("summary",aggregates),("task_groups",categories),("resources",resources),("learning_curve",curves),("paired_summary",pairs),("paired_tasks",detail)):
    table(n+".csv",x)
save("integrity_audit.json",dict(manifest_sha256=sha(P/"manifest.json"),auth=rd(marker),runs=audit))
def tex(s):return s.replace("_",r"\_")
lines=[r"\begin{tabular}{lrrrrrr}",r"\toprule",r"Method & True & False & Null & Success & Coverage & USD \\",r"\midrule"]
for x in aggregates:lines.append(f'{tex(x["method"].replace("_"," "))} & {x["true"]} & {x["false"]} & {x["null"]} & {100*x["observed"]:.0f}\\% & {100*x["coverage"]:.0f}\\% & {x["usd"]:.3f} '+r"\\")
(O/"table.tex").write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}"])+"\n")
fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
labels=["No Memory","Basic Strategy","Trajectory","ReasoningBank2048","Original CSEM","PACE-Lite"]
for label,name in zip(labels,RUNS):
    axes[0].plot(range(1,51),[x["cumulative_observed"]*100 for x in curves if x["method"]==name],label=label)
axes[0].set(xlabel="Task position",ylabel="Cumulative observed success (%)",ylim=(0,102))
axes[0].legend(fontsize=8)
for label,x in zip(labels,aggregates):
    axes[1].scatter(x["usd"],100*x["observed"],s=48,label=label)
axes[1].set(xlabel="Local ledger cost (USD)",ylabel="Observed success (%)",ylim=(0,100))
axes[1].legend(fontsize=8)
for ax in axes:ax.grid(alpha=.2)
for ext in ("png","pdf"):fig.savefig(O/("performance."+ext),dpi=240)
