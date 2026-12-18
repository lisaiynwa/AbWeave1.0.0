# Reproducibility map

Paths below are relative to the extracted `archive/`. Tables are the authoritative frozen sources; code under `scripts/` is the historical implementation, not automatically certified by copying it. Keep exact input hashes, eligibility and failure denominators. In particular, 5 Å heavy-atom and 8 Å Cα contact definitions are different.

| Manuscript | Frozen data | Historical workflow |
|---|---|---|
| Figure 2 | `outputs/benchmark_A/results_common944/`: 944 targets, 7 methods, 100 raw draws, 660800 occurrences; `candidate_metrics.csv.gz`, A2 properties, nativeness occurrence mapping; explicit accession map | `scripts/benchmark_a/` (common944 filter, original metric and plotting utilities) |
| Figure 2 external scores | `outputs/benchmark_A/abnativ_common968_fvcomplete/abnativ2_scores/`: original deduplicated evaluator outputs, compressed losslessly; mapping filtered to 944 | Original AbNatiV2 environment and score-mapping/aggregation scripts; historical raw score files may contain excluded targets; never treat them as the final cohort without the explicit map |
| Tables 1–2 | `outputs/bioinformatics_revision/benchmarkB_three_models/structural_evaluation_v3/native/`, `rosetta_interface_v1/rawqc_v1/full/`, `rosetta_interface_v1/B_full/candidate_results.csv` | `scripts/BenchmarkB_ThreeModels_common950_v1/`, `scripts/BenchmarkB_RawQC_v1/`, `scripts/AbWeave_Rosetta_Interface_v1/`; 950 targets, 511 accessions, 28500 predictions; preserve finite denominators |
| Figure 3 | `outputs/bioinformatics_revision/representative_cases_v1/` | `scripts/figure_format/`; two fixed cases and mapped/aligned structures |
| Figure 4 | `outputs/abweave_nmi_ablation_v1/_paper_figures_transfer_v51/`; B/C target means and explicit accession map | `scripts/abweave_figures_893_v51/` and architecture ablation workflow; 893 targets, 493 accessions, seven configurations; complete candidate-level Level C scores and raw paired B/C structures still need provenance/retrieval |
| Figure 5 | `outputs/ablation_strict893/E2_E4_v12/e4_complete/` | `scripts/AbWeave_E2_E4_Strict893_v12/`; 8930 selected sequences and 35720 structural scores |
| Figure 6 | `outputs/ablation_strict893/E2_v3/report/` | `scripts/AbWeave_E2_Strict893_v3/`; 23520 score records; 893-target and 566-target analyses |
| Figure 7 | `outputs/abweave_nmi_ablation_v1/_literature_properties_893_v533/` | `scripts/abweave_literature_bounded_v533/`, `scripts/abweave_literature_recompute_v532/`; 62510 occurrences, 44 unscorable diagnostics; distinguish missingness bounds from CIs |

The published version must include exact commands/configuration for each final figure, bootstrap seeds and statistical procedures, baselines and external dependency versions/links, original data preparation/split provenance and checkpoint-to-run mappings. See the final research audit rather than guessing missing provenance from directory names. Reproducing a mean from archived scores is not the same as independently regenerating the candidate coordinates or scores. Do not claim full end-to-end replay until it has been tested.
