#!/usr/bin/env python3
"""Synthetic only; verifies unchanged formula, undefined HI preserved, missing-sequence block."""
import importlib.util, sys, tempfile, subprocess
from pathlib import Path
import pandas as pd
PATH=Path(__file__).resolve().parent
ENGINE=PATH.parent/'abweave_literature_recompute_v532/literature_metrics_v53.py'
if not ENGINE.is_file():ENGINE=PATH.parent/'_debug532/abweave_literature_recompute_v532/literature_metrics_v53.py'
script=PATH/'literature_bounded_v533.py'
spec=importlib.util.spec_from_file_location('v533',script)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
e=m.load_engine(ENGINE)
valid={'vh_seq':e.HERCEPTIN_VH,'vl_seq':e.HERCEPTIN_VL,'cdr_h3':'SRWGGDGFYAMDY','cdr_l1':'QDVNTA','cdr_l3':'QQHYTTPPT'}
r=m.evaluate_record(valid,e)
r0=e.score_one(*[valid[x] for x in ['vh_seq','vl_seq','cdr_h3','cdr_l1','cdr_l3']])
assert r['score_status']=='OK'
for k in r0:assert abs(r[k]-r0[k])<1e-9,k
zero=valid|{'vl_seq':valid['vl_seq']+'YYY','cdr_l1':'YYY'}
z=m.evaluate_record(zero,e)
assert z['score_status']!='OK' and 'ZERO_EISENBERG_DENOM' in z['score_error']
assert pd.isna(z['lit_HISum']) and pd.notna(z['lit_FvCSP'])
no=valid|{'cdr_l1':'INVALID'}
z2=m.evaluate_record(no,e)
assert z2['score_status']!='OK' and 'ZERO_EISENBERG_DENOM' not in z2['score_error']
print('[PASS] unchanged valid-case formulas; undefined Eisenberg retained; missing CDR different from undefined')
