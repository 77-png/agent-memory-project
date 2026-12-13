# Eight-minute English defense

## 1. Cost-Efficient and Constraint-Aware Experience Memory for LLM Agents (30 s)

Good afternoon. I am Jingqi Xu, supervised by Professor Kai Chen. This project asks when an interactive language agent should reuse experience. The main finding is that evidence-based constraints make memory admission more auditable and can reduce resource costs. Measured performance varies by environment, and we can distinguish several cases where lower cost, greater memory exposure, and better task outcomes do not move together.

Source: Jingqi Xu · MSc in Big Data Technology · Supervisor: Prof. Kai Chen

## 2. Relevant experience can still be incompatible (35 s)

Consider an earlier agent that took a mug, heated it, and placed it in a cabinet. A later task might ask for a cooled plate on a counter. Text similarity can rank these examples highly, while the operation, tool, or destination is wrong. A long historical trajectory can also consume tokens repeatedly across many requests. I ask three questions: how much does memory cost, can we verify compatibility before it is sent, and how do these trade-offs change across domains and actor capabilities? I track the distinction between a record being formed, reaching the prompt, and being used.

Source: M26 paper · Introduction and research questions

## 3. Original CSEM verifies before packing (50 s)

Original CSEM begins with the public interaction record. It stores a reusable instruction alongside its source witnesses, lineage and applicability conditions. A household transformation rule, for example, needs grounded pickup, matching transformation and placement evidence in the right order. The target is parsed separately into a partial public contract. A verified candidate can be rebound to current entities and packed whole. A contradicted condition yields Conflict, and missing evidence yields Unknown. Neither licenses injection in the full operating policy. Formation and evaluation are separate. Testing the gate this way tells us whether the actual sent advice obeys constraints, even before we consider task success.

Source: M26 paper · Methodology; M11-A freeze

## 4. PACE can reconsider memory as the task progresses (45 s)

PACE extends the ALFWorld binding by checking strategies, local segments, and whole trajectories at different scopes. For example, a previous open action may be useful when the current receptacle is observably closed, even if the earlier full demonstration used the wrong operation. Static retrieves at task start. Lite also re-queries after a new verified progress, affordance, or anomaly signature. Both share the verifier and withdraw stale selections before sending. The comparison measures this additional re-querying intervention within the same validated representation family. It does not compare PACE against an actor with a different model or action interface.

Source: M17-D acceptance · M19-B formal PACE ablation

## 5. Four benchmarks, 1,000 formal attempts (35 s)

Each formal arm uses fifty ordered tasks with its own initially empty bank. ALFWorld contributes seven streams, AppWorld five and ScienceWorld three and WebShop five. Within a benchmark the fixed task identity permits a paired comparison. Across benchmarks the actor and evaluator protocols differ, so I avoid pooling observed success. An official Null stays unavailable. The observed rate counts official successes over all attempts, while evaluation coverage reports how many outcomes were actually scored. USD is a local modeled ledger, including memory calls where present. The earlier interrupted WebShop run is archived separately. The complete evidence covers two hundred task slots, about eighty million remote tokens, and thirteen dollars and forty-four cents in modeled cost.

Source: M23 formal scale and totals · M25-M WebShop audit

## 6. ALFWorld reveals a performance–cost trade-off (50 s)

ReasoningBank and Trajectory produced the largest observed success counts at thirty-three and thirty-two. Original CSEM reached twenty-five with a modeled bill of about twenty-two cents, compared with fifty-two cents for ReasoningBank and fifty-seven cents for Trajectory. Among the memory arms, Original had the highest successes per dollar, but No Memory was slightly ahead overall. Coverage ranged from sixty to seventy-eight percent. After the archived Holm correction, the all-attempt contrasts did not establish superiority. This is why the observed frontier is a practical description of alternatives rather than a universal ranking. Execution windows and some termination contracts also differ.

Source: M19-B final ALFWorld · M25-A efficiency

## 7. Activation limits claims across domains (35 s)

In AppWorld, Basic Strategy had twenty-one observed successes and Original had eighteen. Original was the lowest-cost arm but its historical run contains no verified CSEM memory injection. An observed cost advantage alone cannot identify a transfer benefit. In ScienceWorld, none of the three actors achieved a successful conductivity result and Original formed no memory. Cost per success is undefined there. This boundary is informative because an agent cannot benefit from prior procedures if it rarely produces the public evidence needed to build or use them.

Source: M20 AppWorld final · ScienceWorld Formal50 v2

## 8. WebShop favors No Memory on success and cost (60 s)

The independent complete run used 50 ordered synthetic goals per arm in a one-thousand-product catalogue. No Memory and Basic Strategy each solved eighteen. CSEM solved eleven, ReasoningBank ten and Trajectory five. No Memory alone is nondominated on exact success and modeled cost. Its observed reward exceeds CSEM by 0.191, with a Holm-adjusted p value of 0.0078. Their exact-success contrast is inconclusive. The earlier 89-result run remains supplementary. In the completed run, ReasoningBank safely rejects 24 capacity-limited writes and keeps the evaluated episode. External exposure is unverified, and coverage ranges from 18 to 50 percent.

Source: M25-N final summary and paired statistics | WebShop-Synthetic (1K catalog)

## 9. CSEM uses modeled dollars more efficiently (45 s)

Across the three environments with observed successes, CSEM produces more successes per modeled dollar than both trajectory and adapted ReasoningBank. The WebShop ratio of ten and a half against Trajectory reflects a low baseline success count and high input cost. This comparison is conditional on the system configuration and pricing; it cannot isolate the causal contribution of memory. It does not say CSEM exceeds No Memory or Basic Strategy. ScienceWorld has no observed successes, so these relative ratios are undefined there.

Source: M26-C ratios computed from M25-N formal scope and local ledgers

## 10. WebShop exposure was high with one strategy (40 s)

CSEM formed fifteen candidates but retained one unique procedural strategy. That strategy passed compatibility on forty-eight tasks. Matching context hashes document memory on seven hundred and eighty of eight hundred and four Actor requests. This is strong exposure evidence. A generic strategy might add little new information, and repeating it might add cost after its value has been exhausted. Those explanations require a matched-state test. PACE explored dynamic retrieval on ALFWorld, so its results do not establish a remedy for WebShop.

Source: M25-N memory evidence | hashed Actor transport

## 11. The gate controls admission; Lite increases exposure (35 s)

Under the 256-token budget, actual nonempty sends were zero for Trajectory, 156 for adapted ReasoningBank, 102 for Original CSEM and 53 for PACE Lite. The gate ablation recorded twelve conflicting admissions in the gate-off arm and none under the full gate. The thirty-task paired success contrast was inconclusive. In the PACE formal ablation, Lite had one hundred and fifty memory-bearing requests versus forty for Static, with a lower cost. Lite solved twenty-five tasks and Static twenty-seven. In an exposed 256-token comparison Original solved six of eight while retaining memory activation, whereas complete trajectory units did not fit. These studies show concrete mechanisms and motivate tighter causal tests, rather than claiming that any single change explains the final performance.

Source: M7 gate export · M19-B PACE · M20 low-token DEV32

## 12. Auditable memory is useful even when gains vary (20 s)

To conclude, structured evidence and contract verification make cross-task reuse inspectable. Original CSEM offers higher successes per dollar than two memory baselines in three environments. Simpler controls can still be preferable. PACE changes when relevant memory is exposed but does not improve observed success here. The next scientific step is a controlled, independently audited comparison of memory exposure under a fixed actor. Thank you.

Source: M26 paper · Discussion and conclusion
