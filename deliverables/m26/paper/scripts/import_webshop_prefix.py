"""Verify and import the archived WebShop common-prefix comparison."""
import csv,hashlib,json,shutil
from decimal import Decimal as D
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parents[1]
R=P.parents[2]
S=R/"reports/m25_b_webshop/m25_m_matched_prefix"
def read(n):
    with (S/n).open(newline="",encoding="utf8") as f:return list(csv.DictReader(f))
rows=read("paired_results.csv"); summary=read("matched_summary.csv"); costs=read("execution_costs.csv")
assert len(rows)==75 and len(summary)==5
orders={}
for item in summary:
    arm=item["arm"]; a=[r for r in rows if r["arm"]==arm]
    assert [int(r["task_order"]) for r in a]==list(range(1,16))
    orders[arm]=tuple(r["goal_index"] for r in a)
    assert sum(int(r["exact_success"]) for r in a)==int(item["exact_success"])
    assert sum(bool(r["reward"]) for r in a)==int(item["assessed"])
    assert sum(D(r["cost_usd"]) for r in a)==D(item["cost_usd"])
    assert sum(D(r["reward"]) for r in a if r["reward"])==D(item["reward_sum"])
    ledger=[x for x in costs if x["arm"]==arm and x["scope"]=="matched_prefix"]
    assert len(ledger)==1 and D(ledger[0]["cost_usd"])==D(item["cost_usd"])
assert len(set(orders.values()))==1 and len(set(next(iter(orders.values()))))==15
snap=json.loads((S/"historical_snapshot.json").read_bytes())
assert snap["completed"]==89 and snap["scheduled"]==250
evidence=json.loads((S/"csem_evidence.json").read_bytes())
selected=[x for x in evidence["tasks"] if x["matched_prefix"]]
assert len(selected)==15 and sum(x["injected_actor_responses"] for x in selected)==196
assert sum(x["injected_actor_responses"]>0 for x in selected)==13
assert sum(z.get("status",z.get("decision"))=="Compatible" for x in selected for z in x["decisions"])==13
names={"Basic Strategy Memory":"Basic Strategy","Trajectory Memory":"Trajectory","ReasoningBank-Adapted":"ReasoningBank","CSEM Full":"Original CSEM"}
lines=[r"\begin{tabular}{lrrrrrr}",r"\toprule",r"Method & Exact & Scored & Mean reward & USD & Reward/USD & Success/USD \\",r"\midrule"]
for x in summary:
    line=[names.get(x["arm"],x["arm"]),x["exact_success"]+"/15",x["assessed"]+"/15",
          f'{D(x["mean_scored_reward"]):.3f}',f'{D(x["cost_usd"]):.5f}',
          f'{D(x["reward_per_usd"]):.1f}',f'{D(x["success_per_usd"]):.1f}']
    lines.append(" & ".join(line)+r" \\")
(P/"tables/webshop_prefix.tex").write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}",""]),encoding="utf8")
files=("paired_results.csv","matched_summary.csv","execution_costs.csv","csem_evidence.json","historical_snapshot.json","cost_effectiveness.png","pareto.png","learning_curve.png")
for f in files:
    if f.endswith(".png"):
        shutil.copyfile(S/f,P/"figures"/("webshop_prefix_"+f))
    elif f.endswith(".csv"):
        shutil.copyfile(S/f,P/"tables"/("webshop_prefix_"+f))
idx=P/"evidence_index.csv"
with idx.open(newline="",encoding="utf8") as f: old=list(csv.DictReader(f))
prefix=S.relative_to(R).as_posix()+"/"
old=[x for x in old if not x["path"].startswith(prefix)]
old += [dict(path=prefix+f,sha256=hashlib.sha256((S/f).read_bytes()).hexdigest()) for f in files]
with idx.open("w",newline="",encoding="utf8") as f:
    w=csv.DictWriter(f,["path","sha256"]);w.writeheader();w.writerows(old)
