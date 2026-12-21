# AbWeave1.0.0
This project contains the source code for the AbWeave antibody redesign model.

AbWeave generates complementarity-determining region (CDR) sequences and predicts candidate-specific antibody backbone conformations while retaining the framework sequence. Optional PDBFixer/OpenMM postprocessing reconstructs all-atom complexes and performs energy minimization.
        
## Installation
Recommended hardware configuration for this software: NVIDIA RTX 5090 (for CUDA inference and ESM-2 feature extraction).
CPU-based structural refinement using OpenMM.
Before proceeding, please install [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html).
If you wish to use the "all-atom" installer (which is optional), you will also need to install Conda. Use a new output directory for each run.

```bash
git clone https://github.com/lisaiynwa/AbWeave1.0.0.git AbWeave
cd AbWeave

ENVROOT="$HOME/.abweave/envs"
mkdir -p "$ENVROOT"
bash install_core.sh "$ENVROOT/core" cu128
PY="$ENVROOT/core/bin/python"
```

## Data and pretrained models
Pretrained model weights, benchmark datasets, experimental
results, and reproducibility resources are available on Zenodo:

https://doi.org/10.5281/zenodo.25387756
        
        

```bash
# Run from AbWeave/
tar -xzf ../AbWeave-archive-weights.tar.gz -C ..
tar -xzf ../AbWeave-archive-dataset.tar.gz -C ..
ARCHIVE="$(realpath ../archive)"
```

The resulting layout is:

```text
AbWeave/
archive/
  weights/full.pt
  dataset/processed/oas_prior_strict_train/oas_chain_prior_train.json
```

## Quick start: prepared example

Run the included prepared antibody–antigen complex example with the pretrained model:

```bash
"$PY" -I run.py example \
  --archive "$ARCHIVE" \
  --device cuda \
  --out example_results
```

This example generates 100 candidate draws and predicts candidate-specific backbone structures. No ANARCI, ESM-2 preprocessing or OpenMM installation is required for this example.
        
## Design from a custom PDB or mmCIF file

### 1. Prepare the input complex

Install the optional preprocessing environment once:

```bash
bash install_preprocess.sh "$ENVROOT/preprocess" cu128
PREP_PY="$ENVROOT/preprocess/bin/abweave-python"
CACHE="$HOME/.cache/abweave"
```

Use the supplied 10OP mmCIF example to illustrate the input format:

```bash
"$PY" -I abweave.py prepare \
  --pdb examples/custom/template.cif \
  --sample-id custom_10op \
  --heavy M --light N --antigen B,F \
  --prep-python "$PREP_PY" \
  --esm-cache "$CACHE/embeddings" \
  --torch-home "$CACHE/torch" \
  --esm-device cuda \
  --out prepared
```

 The default epitope is the template-derived contact patch (5 Å heavy-atom distance). The experimental `--epitope` option accepts a CSV with `chain,resseq,icode` columns.
 
### 2. Generate CDR sequences and backbone structures

```bash
"$PY" -I abweave.py generate \
  --archive "$ARCHIVE" \
  --dataset-root prepared/05_pt_final \
  --sample-ids custom_10op \
  --protocol fair100 --stage all \
  --mc-passes 20 --raw-draws 100 \
  --device cuda \
  --out designs
```

`--raw-draws` specifies the sampling budget, not the guaranteed number of unique sequences. For sequence-only generation, use `--stage sample`. Use `"$PY" -I abweave.py generate --help` for additional options.

### 3. Reconstruct all-atom complexes (optional)

Install the separate all-atom environment once:

```bash
ATOM="$ENVROOT/allatom"
bash install_allatom_replay.sh "$ATOM" \
  docs/validation/allatom_conda_explicit.txt \
  docs/validation/allatom_packages.json
```

Reconstruct and minimize the generated complexes:

```bash
LD_LIBRARY_PATH="$ATOM/lib" CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
"$ATOM/bin/python" -I abweave.py refine \
  --candidate-csv designs/sample_level_designs_with_structure.csv \
  --dataset-root prepared/05_pt_final \
  --template-map prepared/allatom/template_map.csv \
  --platform CPU --workers 4 \
  --stage1-iters 20 --stage2-iters 40 --ph 7.0 \
  --out allatom_results
```

This step produces all-atom PDB structures. It is energy minimization, not molecular dynamics or a binding-affinity prediction.

## Output files

| File | Description |
| --- | --- |
| `prepared/05_pt_final/test/*.pt` | Prepared graph inputs |
| `prepared/chain_mapping.csv` | Original-to-normalized chain mapping |
| `designs/sample_level_designs.csv` | Sampled candidate sequences |
| `designs/sample_level_designs_with_structure.csv` | Candidates associated with backbone predictions |
| `designs/backbone_shard_manifest.csv` | Backbone prediction index |
| `designs/backbone_shards/*.pt` | Predicted backbone tensors |
| `allatom_results/structure_pipeline_summary.csv` | Refinement status and output paths (see `openmm_pdb`) |

For other command-line options, run `"$PY" -I abweave.py --help`.

## Training and paper results

Model architecture, training, preprocessing, benchmark evaluation and plotting scripts are provided under `scripts/`.

To reaggregate selected archived score tables, download and extract the corresponding experiment archives, then run:

```bash
"$PY" -I abweave.py reproduce \
  --archive "$ARCHIVE" --out paper_results
```

## Citation and license

The versioned software and data archive can be cited via [https://doi.org/10.5281/zenodo.25387756](https://doi.org/10.5281/zenodo.25387756). See the archive metadata for the author information. Source-code and data reuse are subject to their applicable licenses; third-party resources retain their original terms.
