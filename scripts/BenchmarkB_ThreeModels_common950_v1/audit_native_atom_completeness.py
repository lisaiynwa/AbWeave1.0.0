#!/usr/bin/env python3
"""Compatibility with MAX_PER_MODEL=30 python -u audit_native_atom_completeness.py."""
import os,sys
from pathlib import Path
from benchmark_b import main
root=Path(os.environ.get('ROOT','/data/lis/xabgen_v2'))
brev=Path(os.environ.get('BREV',root/'outputs/bioinformatics_revision/benchmarkB_three_models'))
if len(sys.argv)==1:
    sys.argv += ['--manifest',str(brev/'manifests/benchmarkB_native_structures_3models.csv'),'--out',str(brev/'native_atom_audit_v1'),'--workers',os.environ.get('WORKERS','4'),'--max-per-model',os.environ.get('MAX_PER_MODEL','0'),'--resume']
sys.argv.insert(1,'audit');main()
