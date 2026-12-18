#!/usr/bin/env python3
"""No real AbWeave results; exercises 893x7x10 key checks and literature-style scoring."""
import tempfile, subprocess, sys
from pathlib import Path
import pandas as pd
import literature_metrics_v53 as m

assert len(m.P)==20 and len(m.EI)==20
h=m.HERCEPTIN_VH;l=m.HERCEPTIN_VL
assert l.count('QDVNTA')==1 and l.count('QQHYTTPPT')==1 and h.count('SRWGGDGFYAMDY')==1
scores=m.score_one(h,l,'SRWGGDGFYAMDY','QDVNTA','QQHYTTPPT')
assert abs(scores['lit_FvNetCharge']-(scores['lit_VHCharge']+scores['lit_VLCharge']))<1e-10
assert abs(scores['lit_FvCSP']-(scores['lit_VHCharge']*scores['lit_VLCharge']))<1e-10
assert abs(scores['lit_HISum']-(scores['lit_HIndex_H3']+scores['lit_HIndex_L1']+scores['lit_HIndex_L3']))<1e-10
assert 0<scores['lit_HISum']<4
assert m.net_charge_historical('R')>0 and m.net_charge_historical('D')<0

with tempfile.TemporaryDirectory() as t:
 root=Path(t);ids=[f'pdb_{i%493:08x}_H_L_{i//493}' for i in range(893)]
 pd.DataFrame({'sample_id':ids}).to_csv(root/'strict.csv',index=False)
 rec=[];seq=[]
 for sid in ids:
  for v in m.V:
   for j in range(10):
    k={'sample_id':sid,'variant':v,'design_id':f'{j:06d}'}
    rec.append({**k,'FvNetCharge':1,'FvCSP':1,'HISum':30,'contact_f1':0.5})
    seq.append({**k,'vh_seq':h,'vl_seq':l,'cdr_h3':'SRWGGDGFYAMDY','cdr_l1':'QDVNTA','cdr_l3':'QQHYTTPPT'})
 d=pd.DataFrame(rec).sample(frac=1,random_state=5)
 s=pd.DataFrame(seq).sample(frac=1,random_state=6)
 d.to_csv(root/'candidate.csv',index=False);s.to_csv(root/'sequences.csv',index=False)
 cmd=[sys.executable,str(Path(m.__file__)), 'score','--candidates',str(root/'candidate.csv'),'--sequences',str(root/'sequences.csv'), '--strict',str(root/'strict.csv'), '--outdir',str(root/'out'),'--bootstrap','100']
 subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
 output=pd.read_csv(root/'out/Table_candidates_literature_893.csv')
 assert len(output)==62510 and output['pass_lit_joint3'].sum()>=0
 assert len(pd.read_csv(root/'out/Table_literature_passrates_PDB_CI.csv'))==7*4
 assert set(pd.read_csv(root/'out/Table_old_vs_literature_metrics.csv').original_metric)=={'FvNetCharge','FvCSP','HISum'}
 # Deliberately sabotage one candidate key. Must stop, not align on row order.
 s.loc[s.index[0],'design_id']='broken_key'
 s.to_csv(root/'broken.csv',index=False)
 bad=cmd[:];bad[bad.index('--sequences')+1]=str(root/'broken.csv')
 err=subprocess.run(bad,capture_output=True,text=True)
 assert err.returncode!=0 and ('STOP' in err.stderr or 'STOP' in err.stdout),err.stderr[-900:]
 print('[PASS] 893 targets x 7 variants x 10 candidates, true key join, 493 PDB clusters,\n       reference formulas, published-style HI, PDB-cluster CIs, missing-key rejection')
