# AbWeave v1.0.0

AbWeave (Antibody Sequence–Structure Weaving for Interface-Aware Design) is a template-constrained antibody redesign framework. Given a paired antibody–antigen complex, it generates CDR sequences and predicts candidate-specific backbone conformations while retaining the antibody framework sequence. Optional PDBFixer/OpenMM postprocessing reconstructs all-atom complexes.

## Installation

Tested on Linux with an NVIDIA RTX 5090 and CPU-based OpenMM refinement. Install [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) first (Conda is also required for the optional all-atom environment).

```bash
git clone https://github.com/lisaiynwa/AbWeave1.0.0.git AbWeave
cd AbWeave
ENVROOT="$HOME/.abweave/envs"
mkdir -p "$ENVROOT"
bash install_core.sh "$ENVROOT/core" cu128
PY="$ENVROOT/core/bin/python"
```

## Pretrained models and data

Download `AbWeave-archive-weights.tar.gz` and `AbWeave-archive-dataset.tar.gz` from [Zenodo](https://doi.org/10.5281/zenodo.25387756). Place both beside the cloned repository and extract them:

```bash
tar -xzf ../AbWeave-archive-weights.tar.gz -C ..
tar -xzf ../AbWeave-archive-dataset.tar.gz -C ..
ARCHIVE="$(realpath ../archive)"
```

Keep the archive paths unchanged (`archive/weights/full.pt` and `archive/dataset/processed/oas_prior_strict_train/oas_chain_prior_train.json`). Load only trusted PyTorch files. Run the following commands from the repository root in the same shell, using new output directories.

## Quick start

```bash
"$PY" -I run.py example --archive "$ARCHIVE" --device cuda --out example_results
```

This uses an included graph input and produces 100 candidate draws and corresponding backbone predictions. Preprocessing and OpenMM environments are not required for this example.

## Design from your own PDB/mmCIF

### 1. Prepare the complex

```bash
bash install_preprocess.sh "$ENVROOT/preprocess" cu128
PREP_PY="$ENVROOT/preprocess/bin/abweave-python"
CACHE="$HOME/.cache/abweave"

"$PY" -I abweave.py prepare \
  --pdb examples/custom/template.cif --sample-id custom_10op \
  --heavy M --light N --antigen B,F \
  --prep-python "$PREP_PY" --esm-cache "$CACHE/embeddings" \
  --torch-home "$CACHE/torch" --esm-device cuda --out prepared
```

Replace the example structure, sample ID and author chain IDs with your own. The input requires paired variable domains, complete CDR backbone coordinates and a protein antigen. The default epitope is the template contact patch (5 Å heavy-atom cutoff). The explicit `--epitope` CSV option (`chain,resseq,icode`) is experimental. The first preprocessing run may download ESM-2 weights from their upstream source. Existing trusted ESM-2 model and contact-regression weights can be placed in `$CACHE/torch/hub/checkpoints/`.

### 2. Generate sequences and backbones

```bash
"$PY" -I abweave.py generate \
  --archive "$ARCHIVE" --dataset-root prepared/05_pt_final \
  --sample-ids custom_10op --protocol fair100 --stage all \
  --mc-passes 20 --raw-draws 100 --device cuda --out designs
```

Use the same sample ID as in preparation. For sequence-only generation, use `--stage sample`. The sampling budget does not guarantee 100 unique sequences.

### 3. Optional all-atom reconstruction

```bash
ATOM="$ENVROOT/allatom"
bash install_allatom.sh "$ATOM" \
  environments/allatom_conda_explicit.txt environments/allatom_packages.json

LD_LIBRARY_PATH="$ATOM/lib" CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
"$ATOM/bin/python" -I abweave.py refine \
  --candidate-csv designs/sample_level_designs_with_structure.csv \
  --dataset-root prepared/05_pt_final \
  --template-map prepared/allatom/template_map.csv \
  --platform CPU --workers 4 --stage1-iters 20 --stage2-iters 40 --ph 7.0 \
  --out allatom_results
```

This produces full-atom PDB complexes with energy minimization, not molecular dynamics or binding-affinity predictions.

## Outputs

| File | Description |
| --- | --- |
| `prepared/05_pt_final/test/*.pt` | Prepared graph tensors |
| `designs/sample_level_designs.csv` | Sampled candidate sequences |
| `designs/sample_level_designs_with_structure.csv` | Candidate sequences linked to structures |
| `designs/backbone_shard_manifest.csv` | Backbone index |
| `designs/backbone_shards/*.pt` | Candidate backbone tensors |
| `allatom_results/structure_pipeline_summary.csv` | Reconstruction status and PDB paths |

Run `"$PY" -I abweave.py --help` for available commands. The three individual stages above are the previously exercised usage path; the combined `pipeline` mode is optional and has not been independently certified.

## Research resources and citation

This GitHub checkout focuses on model usage. The original research scripts, frozen source distribution, pretrained weights, and archived benchmark results are available in the [versioned Zenodo deposit](https://doi.org/10.5281/zenodo.25387756), subject to the scope and terms of that deposit. The historical archive retains its original file names and layout. Cite the Zenodo record and the associated paper when available. Third-party tools and data retain their original license terms.
