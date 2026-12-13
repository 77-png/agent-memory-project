"""Read-only evidence importer. Run from any directory with Python and Matplotlib."""
from pathlib import Path
import csv,hashlib,json,sqlite3
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parents[1]; R=P.parents[2]
inputs=set()
def bind(p):
    p=R/p; inputs.add(p); return p
def csvread(p):
    with bind(p).open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def jl(p):return [json.loads(x) for x in bind(p).read_text(encoding="utf8").splitlines()]
def js(p):return json.loads(bind(p).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvout(p,rows):
    with (P/p).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def tex(s):
    return str(s).replace("_",r"\_").replace("%",r"\%").replace("&",r"\&")
def tbl(file,headers,rows):
    lines=[r"\begin{tabular}{"+'l'*(min(2,len(headers)))+'r'*max(0,len(headers)-2)+"}",r"\toprule",
           " & ".join(map(tex,headers))+r" \\",r"\midrule"]
    lines+=[" & ".join(map(tex,row))+r" \\" for row in rows]
    (P/"tables"/(file+".tex")).write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}",""]),encoding="utf8")

METHODS=["No Memory","Basic Strategy","Trajectory","ReasoningBank","Original CSEM","PACE Static","PACE Lite"]
colors=dict(zip(METHODS,["#637083","#ad761f","#168368","#7959a8","#2167a3","#ad4858","#d07242"]))
aliases={"Basic Strategy Memory":"Basic Strategy","Trajectory Memory":"Trajectory",
         "ReasoningBank2048":"ReasoningBank","ReasoningBank-Adapted":"ReasoningBank","CSEM Full":"Original CSEM"}
def label(x):
    x=x.replace("_"," ");return aliases.get(x,x)

def webshop():
    folder=Path("reports/m25_n_webshop_final")
    freeze=js(folder/"freeze.json")
    for name,meta in freeze["source_files"].items():
        source=R/name
        assert source.stat().st_size==meta["bytes"] and sha(source)==meta["sha256"], name
    final=csvread(folder/"final_summary.csv")
    paired=csvread(folder/"paired_results.csv")
    assert len(final)==5 and len(paired)==250
    ids=None
    results=[]
    for x in final:
        arm=[r for r in paired if r["method"]==x["method"]]
        order=[r["task"] for r in arm]
        assert len(arm)==len(set(order))==50 and (ids is None or order==ids)
        ids=order
        assert all(r["world_closed"]==r["checkpoint_verified"]=="True" for r in arm)
        assert sum(int(r["exact_success"]) for r in arm)==int(x["exact"])
        assert sum(not r["reward"] for r in arm)==int(x["null"])
        results.append(dict(benchmark="WebShop-Synthetic",method=label(x["method"]),attempts=50,
            official_true=int(x["exact"]),official_false=int(x["zero"])+int(x["partial"]),official_null=int(x["null"]),
            success=float(x["exact_success_rate"]),coverage=float(x["official_coverage"]),
            remote_tokens=int(x["remote_tokens"]),local_usd=float(x["cost_usd"]),aulc=float(x["aulc"]),
            partial=int(x["partial"]),zero=int(x["zero"]),mean_reward=float(x["mean_reward"]),mean_scored_reward=float(x["mean_scored_reward"]),
            reward_per_usd=float(x["reward_per_usd"]),source=(folder/"final_summary.csv").as_posix()))
    assert sum(x["remote_tokens"] for x in results)==5033884
    assert round(sum(x["local_usd"] for x in results),9)==1.549695
    csvout("tables/webshop_paired.csv",csvread(folder/"paired_statistics.csv"))
    csvout("tables/webshop_tasks.csv",paired)
    ev=js(folder/"memory_evidence.json")["csem"]
    adapter="csem/appworld_adapter.py"
    # The bound update defines additions solely as unseen (rule, applicability, text).
    formal_manifest=js(Path("reports/m25_b_webshop/formal50.json"))
    assert sha(bind(Path(adapter)))==formal_manifest["bindings"][adapter]
    assert sum(t["formation"]["formed"]-t["formation"]["added"] for t in ev["tasks"])==14
    assert (ev["stored_additions"],ev["injected_actor_responses"],ev["actor_response_count"])==(1,780,804)
    return results,"The separately launched five-arm run completed 250 audited attempts."

formal=csvread(Path("reports/m23_final_consolidation/formal_scale.csv"))
for x in formal:
    x["method"]=label(x["method"])
    for key in ("attempts","official_true","official_false","official_null","remote_tokens"):x[key]=int(x[key])
    for key in ("success","coverage","local_usd","aulc"):x[key]=float(x[key])
    assert x["attempts"]==sum(x[k] for k in ("official_true","official_false","official_null"))
assert sum(x["attempts"] for x in formal)==750
web,status=webshop(); formal+=web
for x in formal:
    x["success_per_usd"]=x["official_true"]/x["local_usd"]
    x["success_per_million_tokens"]=x["official_true"]*1e6/x["remote_tokens"]
    x["usd_per_success"]=x["local_usd"]/x["official_true"] if x["official_true"] else None
n=sum(x["attempts"] for x in formal)
assert n==1000 and sum(x["remote_tokens"] for x in formal)==80044520
assert round(sum(x["local_usd"] for x in formal),9)==13.435291836
bind(Path("reports/m25_n_webshop_final/research_scale.csv"))
(P/"tables/scope.tex").write_text(f"\\newcommand{{\\FormalN}}{{{n}}}\n\\newcommand{{\\WebStatus}}{{{tex(status)}}}\n"+r"\newcommand{\WebAbstract}{"+("The audited WebShop-Synthetic streams contribute 250 attempts." if web else "WebShop-Synthetic is excluded pending a valid complete run.")+"}\n")
csvout("tables/formal_results.csv",formal)
tbl("main",["Benchmark","Method","Success","Scored non-success","Unscored","Rate","Coverage","AULC"],
    [[x["benchmark"],x["method"],*[x[f"official_{v}"] for v in ("true","false","null")],f'{x["success"]:.0%}',f'{x["coverage"]:.0%}',f'{x["aulc"]:.3f}'] for x in formal])
tbl("efficiency",["Benchmark","Method","M tokens","USD","Succ./USD","Succ./M tok.","USD/succ."],
    [[x["benchmark"],x["method"],f'{x["remote_tokens"]/1e6:.3f}',f'{x["local_usd"]:.3f}',f'{x["success_per_usd"]:.1f}',f'{x["success_per_million_tokens"]:.1f}',f'{x["usd_per_success"]:.4f}' if x["usd_per_success"] is not None else "--"] for x in formal])
if web:
    tbl("webshop",["Method","Exact","Partial","Zero","Null","Mean obs.","Mean scored","Reward/USD"],[[x["method"],x["official_true"],x["partial"],x["zero"],x["official_null"],f'{x["mean_reward"]:.3f}',f'{x["mean_scored_reward"]:.3f}',f'{x["reward_per_usd"]:.2f}' if x["reward_per_usd"] is not None else "--"] for x in web])
else:
    (P/"tables/webshop.tex").write_text("")
alf=csvread(Path("reports/m19_b_final/summary.csv"))
pairs=csvread(Path("reports/m19_b_final/paired_summary.csv"))
csvout("tables/alfworld_paired.csv",pairs)
csvout("tables/appworld_paired.csv",csvread(Path("reports/m20_appworld_final/paired.csv")))
csvout("tables/scienceworld_paired.csv",csvread(Path("reports/scienceworld_formal50_v2_analysis/paired_observed.csv")))
transfer=csvread(Path("reports/m21_results/summary.csv"))
gate=csvread(Path("artifacts/m7_gate_ablation_v4_analysis_20261129/gate_statistics.csv"))
low=[]
for i in range(1,5):
    rr=jl(Path(f"artifacts/m20_alfworld_low_budget_attempt_v1/{i}/results.jsonl"))
    assert len(rr)==8
    prefix=Path(f"artifacts/m20_alfworld_low_budget_attempt_v1/{i}")
    ledger=jl(prefix/"audit.jsonl")[-1]["aggregate_ledger"]
    sent=jl(prefix/"sent.jsonl")
    actor=sum(x["input_tokens"]+x["output_tokens"] for x in ledger if x["role"]=="actor")
    remote=sum(x["input_tokens"]+x["output_tokens"] for x in ledger if x["api_calls"])
    assert len(sent)==sum(x["role"]=="actor" for x in ledger)
    low.append(dict(actor_tokens=actor,remote_tokens=remote,memory_requests=sum(bool(x["memory"]) and x["memory"]!="(empty)" for x in sent),method="PACE Lite" if i==4 else label(rr[0]["method"]),success=sum(x["official_success"] is True for x in rr),null=sum(x["official_success"] is None for x in rr),tokens=sum((x.get("input_tokens") or 0)+(x.get("output_tokens") or 0) for x in rr)))
csvout("tables/low_budget.csv",low)
tbl("ablation",["Study","Arm","Successes","Evidence"],
    [["Gate","Full","15/30",gate[0]["Explicit conflict bypasses"]+" bypasses"],["Gate","Without gate","18/30",gate[1]["Explicit conflict bypasses"]+" bypasses"]]+

    [["PACE",label(x["method"]),x["true"]+"/50",x["transport_memory_requests"]+" memory sends"] for x in alf if x["method"].startswith("PACE")])
tbl("low_budget",["Method","Successes","Actor tokens","Remote tokens","Memory sends"],
    [[x["method"],f'{x["success"]}/8',f'{x["actor_tokens"]:,}',f'{x["remote_tokens"]:,}',x["memory_requests"]] for x in low])
tbl("activation",["Benchmark","CSEM formed","Stored","Packed tasks","Verified transport"],
    [["ALFWorld",31,6,23,"--"],["AppWorld","--","--","--","No verified sends"],
     ["ScienceWorld",0,0,0,"No recorded injection"],["WebShop-Synthetic",15,1,48,"780/804 requests"]])
tbl("memory",["ALFWorld arm","Formed*","Inserted","Retrieved*","Packed*","Sent requests"],
    [[label(x["method"]),("--" if x["method"]=="ReasoningBank2048" else x["formation_formed"]),x["formation_added"],("--" if x["method"].startswith("PACE") else x["retrieval_count"]),("--" if x["method"].startswith("PACE") else x["injection_count"]),x["transport_memory_requests"] or "--"] for x in alf])
sw=csvread(Path("reports/scienceworld_formal50_v2_analysis/mechanism_and_repetition.csv"))
cnt=Counter((x["method"],x["termination"]) for x in sw)
tbl("failure",["ScienceWorld arm","Termination","Count"],[[label(a),b,c] for (a,b),c in sorted(cnt.items())])
csvout("tables/failure_counts.csv",[dict(method=label(a),termination=b,count=c) for (a,b),c in sorted(cnt.items())])
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
def finish(fig,num):
    fig.savefig(P/"figures"/f"figure{num}.pdf",bbox_inches="tight");plt.close(fig)
ben=list(dict.fromkeys(x["benchmark"] for x in formal))
def panels(num,field,label0,scale=1):
    fig,axs=plt.subplots(2,2,figsize=(8.6,5.5),layout="constrained"); axs=axs.flat
    for ax,b in zip(axs,ben):
        d={x["method"]:x for x in formal if x["benchmark"]==b}; names=[k for k in METHODS if k in d]
        ax.barh(names[::-1],[float(d[k][field])*scale for k in names[::-1]],color=[colors[k] for k in names[::-1]])
        ax.set(title=b,xlabel=label0,xlim=(0,75 if field=="success" else max(1,1.16*max(float(d[k][field])*scale for k in names))));ax.grid(axis="x",alpha=.2)
        if not any(d[k]["success"] for k in names):ax.text(.47,.55,"All methods: 0 successes",transform=ax.transAxes,ha="center")
    finish(fig,num)
panels(3,"success","Observed success (%)",100)
panels(5,"success_per_usd","Observed successes / USD")
fig,grid=plt.subplots(2,2,figsize=(8.6,5.5),layout="constrained"); axs=grid.flat
handles={}
for ax,b in zip(axs,ben):
    d=[x for x in formal if x["benchmark"]==b]
    front=sorted([x for x in d if not any(y["local_usd"]<=x["local_usd"] and y["success"]>=x["success"] and (y["local_usd"]<x["local_usd"] or y["success"]>x["success"]) for y in d)],key=lambda x:x["local_usd"])
    ax.plot([x["local_usd"] for x in front],[x["success"]*100 for x in front],color=".65",ls="--",drawstyle="steps-post")
    for x in d:handles[x["method"]]=ax.scatter(x["local_usd"],x["success"]*100,color=colors[x["method"]],label=x["method"])
    ax.set(title=b,xlabel="Local modeled cost (USD)",ylabel="Observed success (%)",ylim=(0,75 if any(x["success"] for x in d) else 5))
    if not any(x["success"] for x in d):ax.text(.5,.55,"All methods: 0 successes",transform=ax.transAxes,ha="center")
fig.legend(handles=[handles[k] for k in METHODS],labels=METHODS,ncol=4,loc="outside lower center",fontsize=8)
finish(fig,4)
fig,ax=plt.subplots(figsize=(7.5,2.5),layout="constrained")
ax.barh([x["method"] for x in low],[x["success"] for x in low],color=[colors[x["method"]] for x in low])
ax.set(xlabel="Observed successes / 8",title="ALFWorld exposed development study: 256-token memory slot",xlim=(0,8))
finish(fig,6)
fig,ax=plt.subplots(figsize=(7,3.2),layout="constrained")
curve=csvread(Path("reports/m19_b_final/learning_curve.csv"))
for m in METHODS:
    d=[x for x in curve if label(x["method"])==m]
    if d:ax.plot([int(x["position"]) for x in d],[100*float(x["cumulative_observed"]) for x in d],label=m,color=colors[m])
ax.set(xlabel="Task position",ylabel="Cumulative observed success (%)",title="ALFWorld Standard50");ax.legend(ncol=2,fontsize=7)
finish(fig,7)
fig,ax=plt.subplots(figsize=(7,3),layout="constrained")
for i,x in enumerate(transfer):
    ax.barh(i-.18,int(x["target_compatible"]),.33,color="#2167a3",label="Compatible" if i==0 else None)
    ax.barh(i+.18,int(x["target_conflict"]),.33,color="#ad4858",label="Conflicting" if i==0 else None)
ax.set(yticks=range(len(transfer)),yticklabels=[label(x["method"]) for x in transfer],xlabel="Target episodes (out of four)",xlim=(0,4));ax.legend()
finish(fig,8)
fig,axs=plt.subplots(1,3,figsize=(8,2.8),layout="constrained")
d=[x for x in alf if x["method"].startswith("PACE")]
for ax,key,title in zip(axs,["true","transport_memory_requests","usd"],["Successes / 50","Memory-bearing sends","Local cost (USD)"]):
    ax.bar([label(x["method"]).replace("PACE ","") for x in d],[float(x[key]) for x in d],color=[colors[label(x["method"])] for x in d]);ax.set_title(title)
finish(fig,9)
for p in ("deliverables/m13/thesis.tex","reports/m21_results/pair_evidence.json","reports/m23_final_consolidation/evidence_index.csv","reports/m25_a_efficiency/efficiency.csv","reports/m25_b_webshop/synthetic_scope.md","reports/m19_b_final/integrity_audit.json","reports/m20_appworld_final/freeze.json","reports/m11_final_freeze/source_bindings.csv"):
    bind(Path(p))
csvout("evidence_index.csv",[dict(path=p.relative_to(R).as_posix(),sha256=sha(p)) for p in sorted(inputs) if p.exists()])
print(n,status)
def diagram(num,labels,edges):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig,ax=plt.subplots(figsize=(9,3.0),layout="constrained")
    ax.set(xlim=(-.48,3.48),ylim=(-.6,2.62));ax.axis("off")
    for (x,y),text in labels:
        ax.add_patch(FancyBboxPatch((x-.37,y-.27),.74,.54,boxstyle="round,pad=.02",facecolor="#e9f1fa",edgecolor="#466480"))
        ax.text(x,y,text,ha="center",va="center",fontsize=9)
    for a,b in edges:
        x,y=labels[a][0];u,v=labels[b][0]
        dx=u-x;dy=v-y
        fx=.40 if abs(dx)>abs(dy) else 0
        fy=.31 if abs(dy)>=abs(dx) else 0
        ox=fx*(1 if dx>0 else -1);oy=fy*(1 if dy>0 else -1)
        ax.add_patch(FancyArrowPatch((x+ox,y+oy),(u-ox,v-oy),arrowstyle="-|>",mutation_scale=11,color="#466480"))
    if num==1:
        ax.plot([3,3,-.44,-.44],[-.29,-.45,-.45,2],color="#466480",lw=1,ls="--")
        ax.add_patch(FancyArrowPatch((-.44,2),(-.38,2),arrowstyle="-|>",mutation_scale=11,color="#466480"))
    else:
        ax.plot([-.38,-.44,-.44],[0,0,2],color="#466480",lw=1,ls="--")
        ax.add_patch(FancyArrowPatch((-.44,2),(-.38,2),arrowstyle="-|>",mutation_scale=11,color="#466480"))
    finish(fig,num)
fig,ax=plt.subplots(figsize=(9,3.5),layout="constrained")
ax.set(xlim=(-.5,4.5),ylim=(-.45,3.48));ax.axis("off")
nodes=[(0,3,"Historical public\ntrajectory"),(1,3,"Extract public\nevidence"),(2,3,"Verify source\nsupport"),
 (3,3,"Structured\nexperience unit"),(4,3,"Memory Bank"),(0,2,"Current public\nTask Contract"),
 (1.35,2,"Check target\ncompatibility"),(2.66,2,"Retrieve\ncandidates"),
 (0,1,"Conflict\nReject"),(1.35,1,"Unknown\nWithhold"),(2.66,1,"Compatible\nEligible if supported"),
 (4,1,"Adapt current\nroles"),(4,0,"Pack whole unit\nif budget fits"),(2.66,0,"Actor execution\nand feedback")]
for x,y,l in nodes:
    ax.text(x,y,l,ha="center",va="center",fontsize=9,bbox=dict(boxstyle="round,pad=.45",fc="#e9f1fa",ec="#466480"))
for a,b in ((0,1),(1,2),(2,3),(3,4),(4,7),(5,6),(7,6),(6,8),(6,9),(6,10),(10,11),(11,12),(12,13)):
    ax.annotate("",xy=nodes[b][:2],xytext=nodes[a][:2],arrowprops=dict(arrowstyle="->",color="#466480",shrinkA=22,shrinkB=26))
ax.plot([2.66,2.66,-.45,-.45],[-.25,-.35,-.35,3],ls="--",lw=1,color="#466480")
ax.annotate("",xy=(-.35,3),xytext=(-.45,3),arrowprops=dict(arrowstyle="->",color="#466480"))
finish(fig,1)
diagram(2,[((0,2),"Public progress"),((1,2),"Detect progress\nor anomaly"),((2,2),"Dynamic retrieval\n(Lite)"),((3,2),"Strategy / segment /\nfull trajectory"),
 ((3,1),"Scope-specific\nverification"),((2,1),"Pack a\ncomplete unit"),((1,1),"Withdraw stale\nmemory"),((0,1),"Actor request"),((0,0),"Actor / World\nfeedback")],
 [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8)])
ratio=[]
for b in ben:
    d={x["method"]:x for x in formal if x["benchmark"]==b}
    if d["Original CSEM"]["official_true"]==0:
        continue
    for baseline in ("Trajectory","ReasoningBank"):
        ratio.append(dict(benchmark=b,baseline=baseline,csem_per_usd=d["Original CSEM"]["success_per_usd"],
            baseline_per_usd=d[baseline]["success_per_usd"],
            ratio=d["Original CSEM"]["success_per_usd"]/d[baseline]["success_per_usd"]))
csvout("tables/csem_efficiency_ratios.csv",ratio)
fig,ax=plt.subplots(figsize=(7.8,3.1),layout="constrained")
for i,b in enumerate(("Trajectory","ReasoningBank")):
    items=[x for x in ratio if x["baseline"]==b]
    bars=ax.bar([j+(i-.5)*.32 for j in range(len(items))],[x["ratio"] for x in items],width=.3,label=b,color=colors[b])
    ax.bar_label(bars,labels=[f"{x['ratio']:.2f}x" for x in items],padding=3)
ax.axhline(1,color=".4",ls="--",lw=1)
ax.set(xticks=range(3),xticklabels=[x["benchmark"] for x in items],ylabel="CSEM / baseline successes per USD",ylim=(0,12))
ax.legend();finish(fig,10)

m8=csvread(Path("artifacts/m8_alfworld_independent50_analysis/m8_alfworld_independent50_main_results.csv"))
m9=csvread(Path("reports/m9_independent50_analysis/final/summary.csv"))
assert len(m8)==3 and all(int(x["tasks"])==50 for x in m8)
assert len(m9)==5 and all(sum(int(x[k]) for k in ("true","false","null"))==50 for x in m9)
hist=[["M8 Independent50",label(x["group"]),x["success"]+"/50",x["official_evaluation_missing"],f'{float(x["cost_usd"]):.3f}'] for x in m8]
hist += [["M9 Independent50",label(x["method"]),x["true"]+"/50",x["null"],f'{float(x["cost"]):.3f}'] for x in m9]
hist += [["Current Standard50",x["method"],str(x["official_true"])+"/50",str(x["official_null"]),f'{x["local_usd"]:.3f}'] for x in formal if x["benchmark"]=="ALFWorld"]
tbl("historical",["Stream","Method","Observed","Unscored","USD"],hist)
for q in ("configs/scienceworld_formal50_pre_authorization_v2.json","artifacts/m8_appworld_formal50_v2/manifest.json","reports/m15_d/manifest.json","reports/m17_d_pace_final_acceptance/runner.py","reports/m19_b_pace_standard50/recovery.py","csem/alfworld_state_memory.py"):
    bind(Path(q))
csvout("evidence_index.csv",[dict(path=q.relative_to(R).as_posix(),sha256=sha(q)) for q in sorted(inputs) if q.exists()])

wr=csvread(Path("reports/m25_n_webshop_final/paired_results.csv"))
fig,axs=plt.subplots(1,2,figsize=(8.4,3.2),layout="constrained")
for x in web:
    k=x["method"]
    arm=[r for r in wr if label(r["method"])==k]
    ordered=sorted(arm,key=lambda r:int(r["task_index"]))
    v=[int(r["exact_success"]) for r in ordered]
    axs[1].plot(range(1,51),[100*sum(v[:i])/i for i in range(1,51)],label=k,color=colors[k])
    axs[0].barh(k,x["mean_reward"],color=colors[k])
axs[0].set(xlabel="Mean observed reward (all 50 attempts)",xlim=(0,.55))
axs[1].set(xlabel="Fixed task position",ylabel="Cumulative exact success (%)",ylim=(0,60))
axs[1].legend(fontsize=7)
finish(fig,11)
