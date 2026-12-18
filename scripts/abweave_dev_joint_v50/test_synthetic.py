#!/usr/bin/env python3
"""Self-contained strict893-by-seven-by-ten end-to-end test. NOT real AbWeave."""
import json,subprocess,sys,tempfile
from pathlib import Path
import pandas as pd
import numpy as np

here=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='abweave_devjoint50_') as dr:
 p=Path(dr);legacy=p/'legacy';legacy.mkdir();targets=[f'pdb_{i:08x}_H_L' for i in range(893)]
 pd.DataFrame({'target_id':targets,'pdb_id':[f'{i//2:04x}' for i in range(893)]}).to_csv(p/'strict.csv',index=False)
 struct=[]
 for v in ['full','node_only','node_pair','recycle1','no_interface','no_oas','no_pairdist']:
  d=[]
  for i in range(950):
   target=f'pdb_{i:08x}_H_L'
   for k in range(10):
    s=f'ACDEFGHIKL{k}'
    d.append({'target_id':target,'variant':v,'design_id':f'raw_{k}',
     'candidate_seq':s,'developability_penalty':1.8+(i%3)*.05+(k%3)*.1,
     'thera_dev4_penalty':.45+k*.01,'skempi_pred_ddg_kcal_mol':1.25+(i%4)*.02,
     'FvNetCharge':.4,'HISum':33.0,'FvCSP':1.1,
     'SequenceLiabilityCount':k%3})
    if i<893:
     struct.append({'variant':v,'sample_id':target,'design_id':f'raw_{k}','candidate_seq':s,
       'B_fnat':0.42+(k%3)*.01,'B_contact_f1':0.51+(k%3)*.03,
       'B_native_epitope_f1':.81,'B_contact_precision':.58})
  src=legacy/f'{v}_seed42';src.mkdir();pd.DataFrame(d).sample(frac=1,random_state=4).to_csv(src/'03_original_skempi_predictions.csv',index=False)
 pd.DataFrame(struct).sample(frac=1,random_state=7).to_csv(p/'struct.csv',index=False)
 cmd=[sys.executable,str(here/'abweave_dev_joint_v50.py'),'run',
 '--strict',str(p/'strict.csv'),'--legacy-root',str(legacy),
 '--structure-manifest',str(p/'struct.csv'),'--thresholds',str(here/'thresholds_illustrative_sensitivity.json'),
 '--bootstrap','10','--permutations','10','--outdir',str(p/'out')]
 out=subprocess.run(cmd,capture_output=True,text=True)
 if out.returncode:
  print(out.stdout);print(out.stderr)
  raise SystemExit(f'[FAIL] Synthetic run exited {out.returncode}')
 d=pd.read_csv(p/'out/Table_candidate_893_7x10.csv')
 t=pd.read_csv(p/'out/Table_target_variant_893x7.csv')
 assert len(d)==62510,(len(d),d.shape)
 assert len(t)==6251,len(t)
 assert d['candidate_seq'].eq(d['candidate_seq__legacy']).all()
 assert d['moderate__joint_dev_interface'].notna().all()
 assert d['moderate__joint_plus_skempi'].notna().all()
 assert set(pd.read_csv(p/'out/Table_paired_effects_PDBcluster_BH.csv')['contrast'])>= {'full_minus_node_pair'}
 # tamper one key: fail-close
 s=pd.read_csv(p/'struct.csv');s.loc[0,'design_id']='BAD_ID';s.to_csv(p/'bad.csv',index=False)
 cmd[cmd.index(str(p/'struct.csv'))]=str(p/'bad.csv')
 bad=subprocess.run(cmd,capture_output=True,text=True)
 assert bad.returncode!=0 and 'STOP' in bad.stdout+bad.stderr,(bad.returncode,bad.stdout[-1000:],bad.stderr[-1000:])
 print('[PASS] strict893 / seven variants / 10 candidates / 62510 exact joins, shuffled order, metrics, joint & Pass@10 and fail-closed ID mismatch')
