# AbWeave v1.0.0 — release candidate workflow

AbWeave performs template-constrained, epitope-conditioned redesign of paired antibody CDRs. Candidate sequences are re-encoded to predict candidate-specific N/CA/C/O backbone coordinates. PDBFixer reconstructs missing atoms and adds hydrogens; OpenMM performs energy minimization (not molecular dynamics or binding free-energy prediction). DEV4 and Thera-DEV4 auxiliary training heads are retained in the checkpoint and audited separately; literature-defined Joint3 properties are independently computed, not neural predictions.

## Install and run

Core environment: Python 3.14.3, PyTorch 2.10.0+cu128, NumPy 2.4.2, pandas 3.0.1, SciPy 1.17.1, Biopython 1.87. Validated on RTX 5090 for one prepared graph and 100 draws. Use `install_core.sh` and the existing tested requirements. Use `install_preprocess.sh NEW_PREFIX cu128` for a proposed separate ANARCI/ESM-2 environment. Its actual dependency solution and model download must be tested and frozen. ESM-2 650M weights are downloaded by fair-esm into `TORCH_HOME`; the embedding cache is separate. Only use trusted weights and serialized graph files.

All-atom environment: Python 3.12.13, OpenMM 8.5.0, PDBFixer 1.12.0, torch 2.11.0+cu130, NumPy 2.4.3, pandas 3.0.1, SciPy 1.17.1. CPU tested for 100 unique candidates. OpenMM CUDA failed with unsupported PTX on the test machine. Use `install_allatom_replay.sh NEW_PREFIX CONDA_EXPLICIT PACKAGE_JSON` with reviewed exact package manifests, then validate independently. The original environment's lib directory is needed in the process-scoped `LD_LIBRARY_PATH`; never edit the OS libraries.

```bash
CORE=/path/to/core/bin/python
PREP=/path/to/preprocess/bin/python
ATOM=/path/to/allatom/bin/python
$CORE -I abweave.py pipeline --pdb complex.cif --heavy H --light L --antigen A,B --archive /path/to/archive --prep-python "$PREP" --atom-python "$ATOM" --atom-lib /path/to/allatom/lib --esm-cache /path/to/cache/embeddings --torch-home /path/to/cache/torch --out /new/results --draws 100 --mc-passes 20 --workers 4
```

The default epitope is the antigen contact patch derived from the template (5 Å all-heavy-atom cutoff). Optional explicit `--epitope` CSV uses original author chain IDs and residue numbers (`chain,resseq,icode`); this adapter must be validated on a non-native patch before public release. PDB representability is required (single-character chain IDs, one model). Author chains are explicitly normalized to H/L and A/B/...; `chain_mapping.csv` preserves the reversible mapping. Residue numbers and insertion codes are retained. No invented loops, arbitrary chain guessing or silent residue remapping. Input should be a protein antibody–antigen complex with complete CDR backbone and identifiable paired variable domains. The preprocessing recipe retains the historical IMGT, masked ESM-2 and graph parameters. Multi-chain proteins are supported; nonprotein antigens and glycans are not modeled by the current postprocessor.

`prepare` runs preprocessing alone. `generate`, `refine`, `reproduce` and `audit-dev4` forward to the original validated CLI; use the corresponding environment's Python. `pipeline` chains prepare, generate and refine. The number of all-atom structures equals the unique structure candidates, not necessarily the number of raw draws. Outputs include CSV, backbone tensor shards, final PDB and QC JSON. The process-level path guard is a Python audit mechanism, not a security sandbox.

## Reproducibility

`reproduce_results.py` re-aggregates selected frozen score tables. `figure2_replay.py` reconstructs matched target-level nativeness from archived raw scores and candidate occurrence mapping, compares frozen means and eligibility, and reports independent cluster and target bootstrap intervals. A2 sensitivity is reported separately until the exact historical eligible cohort and aggregation rule are verified. `release_evidence.py` searches historical Level C records and validates exact matching candidate score schemas, selected checkpoint digests and training split tables. It does not certify run use from a path mention or claim sequence homology independence. Do not treat reconstructed scores as new experimentally validated antibodies.

## Release gates

This is a local release candidate, not a public DOI or a permission grant. Verify raw custom-template pipeline, explicit epitope adapter if advertised, clean postprocessing installation, frozen statistic and CI provenance, historical Level C candidate scores and structures, actual training/run checkpoint provenance, and third-party license and data redistribution rights. Preserve original evidence separately. Replace placeholder repository and citation fields only with approved author information and actual public URLs. Do not publish internal absolute paths, credentials, logs or package URLs containing tokens.
