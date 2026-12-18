#!/usr/bin/env python3
"""Synthetic tests; no biological data, no server files."""
import tempfile,subprocess,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from bootstrap_audit import boot
from audit import DEV
x=pd.Series([0.,0.,1.],index=['a','b','c']);p=pd.Series(['P','P','Q'],index=x.index)
r=boot(x,p,5000,2026);assert abs(r['mean']-1/3)<1e-12 and r['cluster_equal_mean']==.5 and r['n_clusters']==2 and r['n_targets']==3;assert r['ci95_low']==0 and r['ci95_high']==1
assert boot(x,p,5000,2026)==r
with tempfile.TemporaryDirectory() as td:
 root=Path(td);script=Path(__file__).parent
 # paired test: pairing before resampling yields 0.1 for every resample
 d=pd.DataFrame([{'sample_id':sid,'pdb_id':p[sid],'metric':'m','arm':arm,'value':float(x[sid]+delta)} for sid in x.index for arm,delta in [('A',.1),('B',0.)]])
 d.to_csv(root/'targets.csv',index=False);(root/'recipe.json').write_text(json.dumps({'name':'synthetic','target_csv':str(root/'targets.csv'),'comparisons':[['A','B']]}))
 subprocess.run([sys.executable,str(script/'bootstrap_audit.py'),'--root',td,'--out',str(root/'boot'),'--skip-builtins','--recipe',str(root/'recipe.json')],check=True);z=pd.read_csv(root/'boot/bootstrap_comparison.csv');p1=z[z.key.str.contains('A_minus_B')].iloc[0];assert np.allclose([p1['mean'],p1.ci95_low,p1.ci95_high],.1)
 pd.DataFrame([dict(n_native=5,n_pred=0,n_overlap=0,fnat=0,precision=np.nan,f1=0),dict(n_native=5,n_pred=3,n_overlap=2,fnat=.4,precision=2/3,f1=.5)]).to_csv(root/'metric.csv',index=False)
 subprocess.run([sys.executable,str(script/'audit.py'),'--root',td,'--out',str(root/'metrics'),'--sections','metrics','--metric-table',str(root/'metric.csv')],check=True);assert not pd.read_csv(root/'metrics/status.csv').status.eq('FAIL').any()
 print('SYNTHETIC TESTS PASS: target weighting, cluster-equal sensitivity, paired bootstrap, metric zero denominator')
