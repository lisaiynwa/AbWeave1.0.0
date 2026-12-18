# Benchmark B raw QC supplement v1

This is a separate analysis package, not a replacement for AbWeave_Rosetta_Interface_v1. Requires its original workflow.py and the original BenchmarkB_ThreeModels_common950_v1 dependencies. No E5, OpenMM, FastRelax, native pose alignment, or candidate replacement. Run in xabgen on the 5090 server.

```
export ROOT=/data/lis/xabgen_v2
export BREV="$ROOT/outputs/bioinformatics_revision/benchmarkB_three_models"
export ROUT="$BREV/rosetta_interface_v1"
export RPKG="$ROOT/scripts/AbWeave_Rosetta_Interface_v1"
export BPKG_NEW="$ROOT/scripts/BenchmarkB_ThreeModels_common950_v1"
export QPKG="$ROOT/scripts/BenchmarkB_RawQC_v1"
export QOUT="$ROUT/rawqc_v1"
export B1="$BREV/structural_evaluation_v3/native/candidate_results.csv"
export PYTHONPATH="$RPKG:$BPKG_NEW${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$QPKG/test_rawqc.py"
python -B "$QPKG/rawqc.py" freeze --root "$ROUT" --out "$QOUT"
python -B -u "$QPKG/rawqc.py" native --root "$ROUT" --out "$QOUT" --workers 1
python -B -u "$QPKG/rawqc.py" analyze --root "$ROUT" --out "$QOUT" --stage smoke --b1 "$B1" --workers 2
# Once B-full has produced the complete candidate_results.csv:
python -B -u "$QPKG/rawqc.py" analyze --root "$ROUT" --out "$QOUT" --stage full --b1 "$B1" --workers 4
```

Freeze writes the thresholds, source hashes and the smoke protocol. Use a separate versioned output directory if the analysis rules change. Native scoring uses the same Rosetta function, flags, score function, executable, database and reference-defined chain fragments; separate cache and manifest, draw 0 seed per target. These controls are cropped common-reference backbones, not original full experimental complexes. Inspect control_qc.csv; RUN_COMPLETE means execution completed, not that energy is physically plausible.

All scoreable candidates (including extreme positive energies) enter all-candidate metric distributions; undefined interface metrics are NA when no interface is found. Technical failures are recorded separately, not assigned zero scores or silently dropped from the attempted-candidate denominator. B1 and raw geometry metrics can still be available for technical Rosetta failures. A complete B-full candidate_results.csv with explicit failed rows can be analyzed even if the original score PASS is absent. Retry the same original B-full to resolve technical failures before final reporting. Strict/relaxed filters are exploratory, frozen after smoke and before full analysis. Strict: observed BB4 complete, residue-level N-CA/CA-C/C-O lengths within listed ranges, same-reference-segment C-N between 1 and 2 Å inclusive, no nonadjacent backbone atom pair <2 Å (same residue and adjacent within continuous segment excluded), no packed cross-interface heavy atom pair <2 Å, finite required interface scores, interface detected, backbone drift <=0.002 Å. Relaxed sensitivity drops only the packed-interface clash requirement. No Fnat/energy cutoff used to filter energy. These are diagnostic rules, not comprehensive validated stereochemical checks. All geometry is on common mapped residues; gaps in original reference define segment splits. Intramolecular side-chain clashes and torsional validity are not comprehensively checked.

Outputs under smoke/ or full/: candidate_flags.csv, raw_geometry.csv, geometry_provenance.json, subset_coverage.csv, failure_rates.csv, cluster_statistics.csv, candidate_distributions.csv, target_means.csv, ANALYSIS_COMPLETE.json. All candidate distributions are candidate-weighted descriptive values; cluster_statistics uses target means and 5000 common PDB-ID cluster bootstrap draws, with full 511 clusters in the sampling universe for full data. Each pairwise contrast uses only common eligible targets, never pairs different models' stochastic draws. Eligible counts refer to the actual common support for a contrast. If no eligible targets, report NA; if few eligible clusters, report coverage and interpret CI cautiously. Rates are fractions (multiply by 100 for percentages). For undefined flags, report known count, positives/known and lower bound positives/all; all10_positive excludes unknown cases, targets_all10_unknown records unresolved all-positive outcomes. Some flags describe passes rather than failures; read metric labels. Native10 controls only support calibration on 10 pilot targets, not full950 IMP. Preserve all raw scores and flags. No evidence of experimental affinity is implied.
