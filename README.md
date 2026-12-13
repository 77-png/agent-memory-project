# Agent Memory project

## Final submission and evidence

- [Final nine-page report](deliverables/m26/paper/final_submission/final_report.pdf)
- [Paper source and build instructions](deliverables/m26/paper/README.md)
- [Workspace defense slides](deliverables/m26/defense/final_defense.pptx), [speaker script](deliverables/m26/defense/speaker_script.md), and [Q&A](deliverables/m26/defense/defense_qa.md)
- [Four-benchmark formal results](deliverables/m26/paper/tables/formal_results.csv) and [evidence index](deliverables/m26/paper/evidence_index.csv)
- [Original CSEM state-memory implementation](csem/alfworld_state_memory.py) and [PACE runner](reports/m17_d_pace_final_acceptance/runner.py)
- [Final method freeze](configs/m11_final_method_freeze.json)

The instructions below apply to the earlier M10 report.

# Reproducing the report

Run commands from the workspace root. The offline analysis environment used for this check is Python 3.13.9 with NumPy 2.2.6, pandas 2.2.3, SciPy 1.14.1 and Matplotlib 3.10.0. Install those versions in an isolated environment when rebuilding. For PDF builds, use pdfLaTeX with geometry, amsmath, amssymb, booktabs, graphicx, placeins, PGF/TikZ and hyperref.

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=reports/m10_d msbd6910_final_report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=reports/m10_d msbd6910_final_report.tex
```

## Offline evidence replay

1. Verify each frozen source digest against `reports/m10_c/sources.csv`. Preserve the paths in that file when staging a replay copy.
2. In the replay copy, run `python reports/m10_c/build.py`. The builder writes to `reports/m10_c`. Compare the regenerated task counts, denominators, paired results and coverage CSVs with the submitted tables. Review figure contents separately from PDF metadata.
3. Preserve the original ternary official labels. `tasks.csv` links results and snapshots through source path and line or result index. Inspect `task_deltas.csv` and `paired_transfer.csv` for matched outcomes, `stream_summary.csv` for costs and bank metrics, and `error_signatures.csv` for the recurrence proxy. `slide13_coverage.csv` and `supplemental_coverage.csv` record measurement gaps.
4. Distribute the blinded reviewer directory separately from coordinator keys and outcome tables until manual scoring is locked.

## Native data and execution provenance

- ALFWorld uses native text-game identities. The M8 evidence and frozen configuration are indexed by `artifacts/m8_alfworld_independent50_analysis/final_evidence_index.json` and `configs/m8_alfworld_formal_main_pre_authorization_v5.json`. M9 uses screened training identities from `artifacts/m9_independent_formal50_preparation/pre_authorization_phase6b.json`, with runtime records under `artifacts/m9_independent_formal50_execution_v2`. The M9 runner entry module is `m9_independent50.cli`; execution and adapter construction are in `m9_independent50/production.py`.
- M6 uses the legacy main task export under `artifacts/alfworld_main_experiment_v1_analysis`. M7 uses `docs/m7_gate_ablation_frozen_protocol_20261129.md` and `tools/analyze_m7_gate_ablation_v4.py`. The U pilots use `artifacts/m9_alfworld_u_csem/development_manifest.json` and `development_manifest_v7_adapter_fix.json` in the same directory. The Selective pilot uses `artifacts/m9_selective_u_csem/evaluation_protocol.md` and the `selective_u_csem.cli` entry module.
- AppWorld uses information tasks with native World evaluators. See `appworld_formal50/production_v2.py`, `appworld_csem_extension_v1/contract.py`, and the separate attempt and result exports in `artifacts/appworld_csem_analysis_export_20261205`. The partial ReasoningBank adaptation is separate from the paper's original system. `tools/analyze_appworld_csem_extension.py` analyzes the extension.
- ScienceWorld uses native conductivity test variations. See `configs/scienceworld_formal50_pre_authorization_v2.json`, `scienceworld_formal50/production.py`, `configs/scienceworld_environment_v1.txt`, and `reports/scienceworld_formal50_v2_analysis/evidence_index_sha256.csv`. Preserve underlying native variation IDs and scoring/termination semantics.
- Native re-execution requires the benchmark-specific data and runtime revisions named in each contract. Model identifiers and local pricing assumptions are properties of the historical contracts. The offline replay requires neither provider credentials nor benchmark execution.

## Repository release checklist

- [x] Report source and frozen figure paths recorded.
- [x] Offline analysis entry point and dependency versions documented.
- [x] Source manifests, runtime entry points and evidence indexes linked.
- [x] Official NULL, observed success, resource units and coverage documented.
- [ ] Before packaging a public repository, pin the native runtimes and redistributable dataset versions per contract and check licenses for each export.
- [ ] Publish a clean source revision and verify a fresh-checkout replay in a separate environment. The supplied directory does not expose Git metadata.
- [ ] Exclude local environment files, provider credentials and restricted review keys from any shared bundle. Scan the release bundle before publishing.
