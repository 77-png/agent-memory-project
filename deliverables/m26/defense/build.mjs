import fs from "node:fs/promises";
import { Presentation, PresentationFile } from "@oai/artifact-tool";
const out="deliverables/m26/defense";
const pre="reports/m25_b_webshop/m25_m_matched_prefix";
const csv=async path=>{const [h,...r]=(await fs.readFile(path,"utf8")).trim().split(/\r?\n/).map(x=>x.split(","));return r.map(x=>Object.fromEntries(h.map((k,i)=>[k,x[i]])));};
const formal=await csv("deliverables/m26/paper/tables/formal_results.csv");
const web=await csv("reports/m25_n_webshop_final/final_summary.csv");
const ratios=await csv("deliverables/m26/paper/tables/csem_efficiency_ratios.csv");
const pr=Presentation.create({slideSize:{width:1280,height:720}});
const bg="#F6F8FA",ink="#163044",muted="#486274",accent="#24688E",teal="#087C70",line="#D1DFE8";
const notes=[];
function shape(s,x,y,w,h,fill="none",geometry="rect"){
 return s.shapes.add({geometry,position:{left:x,top:y,width:w,height:h},fill,line:{fill:"none",width:0}});
}
function t(s,x,y,w,h,txt,size=24,color=ink,bold=false){
 const o=shape(s,x,y,w,h,"none","textbox");o.text=txt;
 o.text.style={fontFamily:"Calibri",fontSize:size,color,bold,verticalAlignment:"middle",insets:{left:0,right:0,top:0,bottom:0}};return o;
}
function slide(title,kicker,seconds,note,source){
 const s=pr.slides.add();s.background.fill=bg;
 shape(s,54,59,7,74,accent);
 t(s,76,48,1135,29,kicker,20,accent,true);
 t(s,76,82,1145,78,title,45,ink,true);
 shape(s,76,662,1128,2,line);
 t(s,77,671,1060,25,source,17,muted);
 t(s,1144,670,65,28,String(notes.length+1).padStart(2,"0"),18,muted);
 s.speakerNotes.text=seconds+" seconds\n\n"+note+"\n\nSource: "+source;
 notes.push([title,seconds,note,source]); return s;
}
function rows(s,arr,x=78,y=192,w=1120,step=112){
 for(const [i,[head,body]] of arr.entries()){
  shape(s,x,y+i*step,5,81,i===0?teal:line);
  t(s,x+22,y+i*step,w-25,37,head,29,ink,true);
  t(s,x+22,y+37+i*step,w-30,51,body,24,muted);
 }
}
function flow(s,items,y=257){
 let x=82; for(let i=0;i<items.length;i++){
  shape(s,x,y,237,112,i===items.length-1?"#CCE9E5":"#E1ECF4");
  t(s,x+15,y+8,207,94,items[i],29,ink,true);
  if(i<items.length-1)t(s,x+246,y+28,35,56,"→",32,accent,true);
  x+=285;
 }
}
function grid(s,headers,data,widths,y=181,step=54){
 const x0=77,total=widths.reduce((a,b)=>a+b,0);
 shape(s,x0,y,total,step,accent);
 let x=x0;headers.forEach((v,i)=>{t(s,x+12,y+3,widths[i]-22,step-6,v,22,"#FFFFFF",true);x+=widths[i];});
 data.forEach((row,j)=>{const yy=y+(j+1)*step;shape(s,x0,yy,total,step,j%2?"#ECF2F6":"#FFFFFF");
  let xx=x0;row.forEach((v,i)=>{t(s,xx+12,yy+3,widths[i]-22,step-6,v,23,i===0?ink:muted,i===0);xx+=widths[i];});});
}
const dataSource="Frozen formal streams · M23 consolidation";
let s=slide("Cost-Efficient and Constraint-Aware\nExperience Memory for LLM Agents","HKUST · MSBD6910 Independent Project",30,
"Good afternoon. I am Jingqi Xu, supervised by Professor Kai Chen. This project asks when an interactive language agent should reuse experience. The main finding is that evidence-based constraints make memory admission more auditable and can reduce resource costs. Measured performance varies by environment, and we can distinguish several cases where lower cost, greater memory exposure, and better task outcomes do not move together.","Jingqi Xu · MSc in Big Data Technology · Supervisor: Prof. Kai Chen");
t(s,78,280,1100,110,"When does past experience help\nan agent act under new constraints?",44,accent,true);
t(s,78,500,1100,65,"Jingqi Xu  /  MSc in Big Data Technology",26,ink);
s=slide("Relevant experience can still be incompatible","Research question",35,
"Consider an earlier agent that took a mug, heated it, and placed it in a cabinet. A later task might ask for a cooled plate on a counter. Text similarity can rank these examples highly, while the operation, tool, or destination is wrong. A long historical trajectory can also consume tokens repeatedly across many requests. I ask three questions: how much does memory cost, can we verify compatibility before it is sent, and how do these trade-offs change across domains and actor capabilities? I track the distinction between a record being formed, reaching the prompt, and being used.","M26 paper · Introduction and research questions");
rows(s,[["Cost","Repeated memory in Actor prompts adds billed tokens."],["Compatibility","A similar task can require a different state, tool or action order."],["Generalization","A successful memory interface still depends on Actor competence and evaluation coverage."]]);
s=slide("Original CSEM verifies before packing","Method · Constraint-aware Structured Experience Memory",50,
"Original CSEM begins with the public interaction record. It stores a reusable instruction alongside its source witnesses, lineage and applicability conditions. A household transformation rule, for example, needs grounded pickup, matching transformation and placement evidence in the right order. The target is parsed separately into a partial public contract. A verified candidate can be rebound to current entities and packed whole. A contradicted condition yields Conflict, and missing evidence yields Unknown. Neither licenses injection in the full operating policy. Formation and evaluation are separate. Testing the gate this way tells us whether the actual sent advice obeys constraints, even before we consider task success.","M26 paper · Methodology; M11-A freeze");
flow(s,["Public episode","Grounded unit","Contract gate","Whole-unit context"]);
t(s,85,445,1100,80,"Compatible → eligible     Conflict → block     Unknown → withhold",29,accent,true);
s=slide("PACE can reconsider memory as the task progresses","Method · Progress-Aware Contract-grounded Experience Memory",45,
"PACE extends the ALFWorld binding by checking strategies, local segments, and whole trajectories at different scopes. For example, a previous open action may be useful when the current receptacle is observably closed, even if the earlier full demonstration used the wrong operation. Static retrieves at task start. Lite also re-queries after a new verified progress, affordance, or anomaly signature. Both share the verifier and withdraw stale selections before sending. The comparison measures this additional re-querying intervention within the same validated representation family. It does not compare PACE against an actor with a different model or action interface.","M17-D acceptance · M19-B formal PACE ablation");
flow(s,["Task start","Verify scope","Pack and act","Public feedback"]);
t(s,82,455,1100,90,"Static: start only     Lite: re-query after new verified progress",29,teal,true);
s=slide("Four benchmarks, 1,000 formal attempts","Experimental design",35,
"Each formal arm uses fifty ordered tasks with its own initially empty bank. ALFWorld contributes seven streams, AppWorld five and ScienceWorld three and WebShop five. Within a benchmark the fixed task identity permits a paired comparison. Across benchmarks the actor and evaluator protocols differ, so I avoid pooling observed success. An official Null stays unavailable. The observed rate counts official successes over all attempts, while evaluation coverage reports how many outcomes were actually scored. USD is a local modeled ledger, including memory calls where present. The earlier interrupted WebShop run is archived separately. The complete evidence covers two hundred task slots, about eighty million remote tokens, and thirteen dollars and forty-four cents in modeled cost.","M23 formal scale and totals · M25-M WebShop audit");
grid(s,["Benchmark","Complete attempts","Interpretation"],[["ALFWorld","350","Seven Standard50 arms"],["AppWorld","250","Five historical matched arms"],["ScienceWorld","150","Three conductivity arms"],["WebShop-Synthetic","250","Five complete arms"]],[300,240,570]);
t(s,80,505,1090,77,"200 task slots | 80,044,520 remote tokens | USD 13.4353 modeled cost",26,accent,true);
s=slide("ALFWorld reveals a performance–cost trade-off","Formal comparison · 50 attempts per arm",50,
"ReasoningBank and Trajectory produced the largest observed success counts at thirty-three and thirty-two. Original CSEM reached twenty-five with a modeled bill of about twenty-two cents, compared with fifty-two cents for ReasoningBank and fifty-seven cents for Trajectory. Among the memory arms, Original had the highest successes per dollar, but No Memory was slightly ahead overall. Coverage ranged from sixty to seventy-eight percent. After the archived Holm correction, the all-attempt contrasts did not establish superiority. This is why the observed frontier is a practical description of alternatives rather than a universal ranking. Execution windows and some termination contracts also differ.","M19-B final ALFWorld · M25-A efficiency");
const alf=formal.filter(x=>x.benchmark==="ALFWorld");
grid(s,["Method","Observed","Coverage","Cost (USD)","Success/USD"],alf.map(x=>[x.method,x.official_true+"/50",(100*+x.coverage).toFixed(0)+"%","$"+(+x.local_usd).toFixed(3),(+x.success_per_usd).toFixed(1)]),[280,180,180,220,245],178,54);
s=slide("Activation limits claims across domains","Formal comparison · AppWorld and ScienceWorld",35,
"In AppWorld, Basic Strategy had twenty-one observed successes and Original had eighteen. Original was the lowest-cost arm but its historical run contains no verified CSEM memory injection. An observed cost advantage alone cannot identify a transfer benefit. In ScienceWorld, none of the three actors achieved a successful conductivity result and Original formed no memory. Cost per success is undefined there. This boundary is informative because an agent cannot benefit from prior procedures if it rarely produces the public evidence needed to build or use them.","M20 AppWorld final · ScienceWorld Formal50 v2");
rows(s,[["AppWorld","Original CSEM 18/50; Basic Strategy 21/50."],["Mechanism boundary","Original CSEM had the lowest AppWorld cost; no verified injection."],["ScienceWorld","All three arms 0/50; cost per success is undefined."]]);
s=slide("WebShop favors No Memory on success and cost","Formal comparison | 50 synthetic goals per arm",60,
"The independent complete run used 50 ordered synthetic goals per arm in a one-thousand-product catalogue. No Memory and Basic Strategy each solved eighteen. CSEM solved eleven, ReasoningBank ten and Trajectory five. No Memory alone is nondominated on exact success and modeled cost. Its observed reward exceeds CSEM by 0.191, with a Holm-adjusted p value of 0.0078. Their exact-success contrast is inconclusive. The earlier 89-result run remains supplementary. In the completed run, ReasoningBank safely rejects 24 capacity-limited writes and keeps the evaluated episode. External exposure is unverified, and coverage ranges from 18 to 50 percent.","M25-N final summary and paired statistics | WebShop-Synthetic (1K catalog)");
grid(s,["Method","Exact / 50","Coverage","Mean reward","Cost (USD)"],web.map(x=>[x.method.replace("CSEM Full","Original CSEM").replace(" Strategy Memory"," Strategy").replace("Trajectory Memory","Trajectory").replace("ReasoningBank-Adapted","ReasoningBank"),x.exact,(100*+x.official_coverage).toFixed(0)+"%",(+x.mean_reward).toFixed(3),"$"+(+x.cost_usd).toFixed(5)]),[278,177,188,218,242],182,52);
t(s,78,524,1108,46,"No Memory is the only observed success-cost Pareto optimum.",26,teal,true);
t(s,78,573,1110,54,"CSEM had 35 official Nulls; the mean-reward endpoint uses all attempts.",21,muted);
s=slide("CSEM uses modeled dollars more efficiently","Observed successes per USD | CSEM divided by each baseline",45,
"Across the three environments with observed successes, CSEM produces more successes per modeled dollar than both trajectory and adapted ReasoningBank. The WebShop ratio of ten and a half against Trajectory reflects a low baseline success count and high input cost. This comparison is conditional on the system configuration and pricing; it cannot isolate the causal contribution of memory. It does not say CSEM exceeds No Memory or Basic Strategy. ScienceWorld has no observed successes, so these relative ratios are undefined there.","M26-C ratios computed from M25-N formal scope and local ledgers");
const groups=["ALFWorld","AppWorld","WebShop-Synthetic"];
for(let j=0;j<3;j++){const y=206+j*122;t(s,80,y,235,84,groups[j].replace("-Synthetic",""),28,ink,true);
 for(let k=0;k<2;k++){const name=["Trajectory","ReasoningBank"][k];const v=+ratios.find(r=>r.benchmark===groups[j]&&r.baseline===name).ratio;
 shape(s,333,y+8+39*k,65*v,24,k?teal:accent);t(s,343+65*v,y+3+39*k,116,33,v.toFixed(2)+"x",24,ink,true);}}
shape(s,333,585,24,18,accent);t(s,370,570,240,46,"vs. Trajectory",23,muted);
shape(s,631,585,24,18,teal);t(s,668,570,310,46,"vs. ReasoningBank",23,muted);
s=slide("WebShop exposure was high with one strategy","Mechanism evidence | Actual transport",40,
"CSEM formed fifteen candidates but retained one unique procedural strategy. That strategy passed compatibility on forty-eight tasks. Matching context hashes document memory on seven hundred and eighty of eight hundred and four Actor requests. This is strong exposure evidence. A generic strategy might add little new information, and repeating it might add cost after its value has been exhausted. Those explanations require a matched-state test. PACE explored dynamic retrieval on ALFWorld, so its results do not establish a remedy for WebShop.","M25-N memory evidence | hashed Actor transport");
rows(s,[["15 formed | 1 stored","Fourteen candidates repeat the rule, applicability and text key."],["48 compatible tasks","780 of 804 Actor requests carried verified memory."],["Testable hypotheses","Low marginal information or unnecessary repetition."]]);
s=slide("The gate controls admission; Lite increases exposure","Mechanism evidence and ablations",35,
"Under the 256-token budget, actual nonempty sends were zero for Trajectory, 156 for adapted ReasoningBank, 102 for Original CSEM and 53 for PACE Lite. The gate ablation recorded twelve conflicting admissions in the gate-off arm and none under the full gate. The thirty-task paired success contrast was inconclusive. In the PACE formal ablation, Lite had one hundred and fifty memory-bearing requests versus forty for Static, with a lower cost. Lite solved twenty-five tasks and Static twenty-seven. In an exposed 256-token comparison Original solved six of eight while retaining memory activation, whereas complete trajectory units did not fit. These studies show concrete mechanisms and motivate tighter causal tests, rather than claiming that any single change explains the final performance.","M7 gate export · M19-B PACE · M20 low-token DEV32");
rows(s,[["Gate ablation","0 vs 12 recorded conflict admissions; task-success contrast inconclusive."],["PACE Lite vs Static","150 vs 40 memory-bearing requests; 25 vs 27 successes."],["256-token development","Original 6/8, 102 memory sends; Trajectory had zero memory sends."]]);
s=slide("Auditable memory is useful even when gains vary","Conclusion",20,
"To conclude, structured evidence and contract verification make cross-task reuse inspectable. Original CSEM offers higher successes per dollar than two memory baselines in three environments. Simpler controls can still be preferable. PACE changes when relevant memory is exposed but does not improve observed success here. The next scientific step is a controlled, independently audited comparison of memory exposure under a fixed actor. Thank you.","M26 paper · Discussion and conclusion");
rows(s,[["Evidence","Verify source, applicability and actual transport separately."],["Efficiency","A low-cost memory arm can be competitive; No Memory remains essential."],["Open question","Test whether verified exposure changes behavior under matched public states."]]);
const ppt=await PresentationFile.exportPptx(pr);await ppt.save(out+"/final_defense.pptx");
const preview=".tmp/m26_defense";
for(let i=0;i<pr.slides.items.length;i++){
 const blob=await pr.export({slide:pr.slides.items[i],format:"png",scale:.35});
 await fs.writeFile(preview+"/slide"+String(i+1).padStart(2,"0")+".png",new Uint8Array(await blob.arrayBuffer()));
}
await fs.writeFile(out+"/speaker_script.md","# Eight-minute English defense\n\n"+notes.map(([a,b,c,d],i)=>"## "+(i+1)+". "+a.replace("\n"," ")+" ("+b+" s)\n\n"+c+"\n\nSource: "+d).join("\n\n")+"\n");
console.log("Slides",notes.length,"seconds",notes.reduce((n,x)=>n+x[1],0));
