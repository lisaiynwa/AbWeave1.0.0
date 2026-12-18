# Publication gates (author review required)

- Public software URL: TO BE ASSIGNED
- Immutable data/weights/code archive DOI: TO BE ASSIGNED
- Confirm copyright holders, license(s), citation metadata and redistribution terms for each original or third-party component. Create the actual `LICENSE` after approval; do not invent a license or DOI.
- Run isolated core example on a clean environment; record `portable_run_qc.json` and dependency freeze. Validate raw-PDB pipeline, training and scoring environments separately if claimed.
- Verify all source/config dependencies, exact checkpoints per run, complete train/validation/test and auxiliary data exposure audits. Exact paired-sequence nonoverlap is not equivalent to homologous-antigen disjointness.
- Recover final Figure 4 Level C candidate scores/raw structures and exact OpenMM protocol, or explicitly document limits and supply a reproducible source from which they can be regenerated.
- Recompute final Figure 2 A2/nativeness statistics, Figure 4–7 contrasts/CIs, Table 1/2 confidence intervals and all figure generation from the archived evidence and exact historical scripts.
- Resolve all old-machine paths that affect execution. Keep immutable audit files separate from portable runtime manifests; no unreviewed absolute path or credential should be published.
- Review redistribution of all test/training metadata, baseline predictions, original structure files and external scores. Do not include third-party executables or weights without permission.
- Build release files from reviewed allowlists. Tag the exact public repository commit; archive the matching source, approved weights, data and test inputs; verify archive hashes and anonymous access. Add the actual URL/DOI to the manuscript Availability and implementation and Data availability statements only after release.

The local staging status is NOT_READY_FOR_PUBLICATION. No GitHub or Zenodo action is performed automatically.
