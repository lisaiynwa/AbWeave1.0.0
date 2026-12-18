#!/usr/bin/env python3
import sys,tempfile,subprocess,os
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import literature_bounded_v533 as v
engine=HERE.parent/'abweave_literature_recompute_v532/literature_metrics_v53.py'
if not engine.is_file():engine=HERE.parent/'_debug532/abweave_literature_recompute_v532/literature_metrics_v53.py'
m=v.load_engine(engine)
with tempfile.TemporaryDirectory(prefix='testv533_') as td:
 p=Path(td)
 ids=[f'pdb_{i%493:08x}_H_L_{i//493}' for i in range(893)]
 pd.DataFrame({'sample_id':ids}).to_csv(p/'strict.csv',index=False)
 rr=[];cc=[];kk=0
 for sid in ids:
  for variant in m.V:
   for j in range(10):
    key={'sample_id':sid,'variant':variant,'design_id':f'{sid}__raw{j:03d}'}
    r={**key,'vh_seq':m.HERCEPTIN_VH,'vl_seq':m.HERCEPTIN_VL,'cdr_h3':'SRWGGDGFYAMDY','cdr_l1':'QDVNTA','cdr_l3':'QQHYTTPPT'}
    if kk<44:
     r['vl_seq']+='YYY';r['cdr_l1']='YYY'
    rr.append(r);cc.append({**key,'contact_f1':0.5,'FvNetCharge':3.0})
    kk+=1
 pd.DataFrame(rr).to_csv(p/'seq.csv',index=False)
 pd.DataFrame(cc).to_csv(p/'cand.csv',index=False)
 cmd=[sys.executable,str(HERE/'literature_bounded_v533.py'),'bounded-score','--engine',str(engine),'--candidates',str(p/'cand.csv'),'--sequences',str(p/'seq.csv'),'--strict',str(p/'strict.csv'),'--outdir',str(p/'out'),'--bootstrap','100']
 z=subprocess.run(cmd,capture_output=True,text=True,timeout=160)
 assert z.returncode==0,(z.stdout[-1500:],z.stderr[-1000:])
 audit=pd.read_json(p/'out/audit.json',typ='series')
 assert audit['rows']==62510 and audit['unscorable_candidates']==44,audit.to_dict()
 cand=pd.read_csv(p/'out/Table_all_62510_candidates_with_missingness.csv')
 assert len(cand)==62510 and cand.lit_HISum.isna().sum()==44
 assert cand.lit_FvNetCharge.notna().all()
 summary=pd.read_csv(p/'out/Table_variant_rate_bounds_PDB_bootstrap.csv')
 assert len(summary)==7*4
 assert (summary.rate_upper>=summary.rate_lower).all()
 # a malformed CDR must block even bounded scoring
 df=pd.read_csv(p/'seq.csv');df.loc[0,'cdr_l1']='MISSINGMOTIF';df.to_csv(p/'bad.csv',index=False)
 bad=cmd.copy();bad[bad.index('--sequences')+1]=str(p/'bad.csv');bad[bad.index('--outdir')+1]=str(p/'bad_out')
 z=subprocess.run(bad,capture_output=True,text=True,timeout=160)
 assert z.returncode!=0 and 'Non-denominator errors' in z.stdout,z.stdout[-400:]
 print('[PASS] synthetic 893×7×10; 44 undefined HI retained; charge and CSP retained; bounds and CI complete; malformed CDR blocked')
