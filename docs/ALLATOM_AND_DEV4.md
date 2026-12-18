# Auxiliary heads and all-atom postprocessing

## Scope

This is an additive extension to the validated AbWeave v1.0.0 release candidate. It does not change the frozen generation engine, training checkpoint, or benchmark results. Only trusted project-generated `.pt` files should be loaded. The original inference entry point registers OAS context modules but not the two dynamically registered DEV4 heads. `audit_dev4.py` restores both heads with their training architecture, loads the entire state strictly, and checks all saved tensors. This tests checkpoint compatibility, not accuracy or calibration of the four descriptors. The original inference interface remains unchanged to preserve the historical sampling protocol. Graph DEV4 and Thera-DEV4 predictions require their original distinct pooling/tokenization and normalization; independent sequence-derived descriptor scores should not be relabeled as learned predictions.

## Full-state load audit

From the software repository root, with the validated core interpreter:

```bash
python -I audit_dev4.py --checkpoint /path/to/archive/weights/full.pt --out /path/to/full_state_qc.json
```

Expected status after actual execution: `PASS_FULL_STATE_LOAD` (no missing or unexpected parameters). An existing report is not overwritten.

## All-atom reconstruction

The v9 historical engine is adapted to require explicit sample-to-template paths, reject unverified order-based mappings and check mapped design residue identity and sequence through the reconstruction stages. It reconstructs the designed residues on the supplied template, removes their old side chains, uses PDBFixer to add missing atoms and hydrogens, and runs two OpenMM energy minimizations. The protein-complex filter retains the intended antibody and protein antigen chains but excludes non-protein heterogens. It does not create unobserved loops or perform molecular dynamics. Default pH 7.0; two minimization stages with maximum 20 and 40 iterations; `amber14-all.xml`, `NoCutoff`, no constraints. These are the historical **v9 custom-workflow defaults**, not a claim about the exact paper Level C settings. The original code's `mmgbsa_proxy.csv` is only a legacy compatibility output with potential energies, not a calculated binding free energy.

Use a separate Python environment containing compatible versions of torch, numpy, pandas, openmm and pdbfixer. Verify these imports and run the example before freezing that environment. The existing core environment need not be modified. CPU OpenMM is sufficient for the smoke test.

### Example template

```bash
python -I prepare_allatom_example.py --graph examples/input/test/pdb_000010op_M_N.pt --out examples/allatom
```

The helper copies the exact accessible template referenced by the graph metadata and verifies design Cα mapping and chain identities. If metadata does not identify a unique available file, provide `--template /path/to/the/original_graph_construction_template.pdb` only after verifying its provenance. Do not substitute another reference structure just because its PDB accession is the same. `examples/allatom/template_map.csv` uses a relative path. Review the template redistribution rights before publication.

### Run from an existing structural output

```bash
python -I run_allatom.py \
  --candidate-csv /path/to/smoke_clean_env_v2/sample_level_designs_with_structure.csv \
  --dataset-root examples/input --template-map examples/allatom/template_map.csv \
  --out /path/to/smoke_allatom --platform CPU --workers 1 --limit 3
```

Use the actual structural output, not the raw sampling table. Its `backbone_pred_pt` paths must resolve to the matching shard. Omit `--limit` to process all candidates. Multiple shards are processed separately. `--deny-root` rejects explicitly selected inputs inside an old research tree; the adapter itself never selects the original template path embedded in graph metadata. This is an input-path check, not an OS sandbox. The graph's design-node Cα coordinates must map uniquely within 2 Å of the original template, on the correct chains. The release adapter checks design identity, finite final coordinates and energy, and Amber14 parameterization. Failures remain in the summary; successful completion writes `allatom_qc.json` and the per-shard `stage2_openmm/` PDBs. The adapter does not select or discard candidates based on final contact recovery. Antigen retention threshold inherited from v9 is 0.90 with all specified protein chains required; report retention, rather than assuming every residue is retained.

The full-state and all-atom extensions require real server-side tests. They do not close the historical Level C missing-data, normalization/CI replay, training-data audit or publication-license gates. See ALLATOM_SOURCE.txt for the exact historical source and adapter hashes.
