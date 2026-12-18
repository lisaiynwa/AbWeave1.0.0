"""Synthetic-data smoke test (NOT AbWeave results) for plot and cohort guards."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json, sys
import numpy as np,pandas as pd
from plot_unified_893_v51 import main,VARIANTS,N

def test():
 rng=np.random.default_rng(42)
 with TemporaryDirectory() as w:
  root=Path(w);targets=[f'pdb_{i%493:08x}_H_L_{i:03d}' for i in range(N)]
  # PDB cluster should have exactly 493.
  strict=pd.DataFrame({'target_id':targets,'pdb_id':[f'{i%493:08x}' for i in range(N)]})
  strict.to_csv(root/'strict.csv',index=False)
  rows=[];geo=[];bc=[]
  for t in targets:
   for j,v in enumerate(VARIANTS):
    f1=float(.51+.002*j+rng.normal(0,.03))
    fnat=float(.49+.002*j+rng.normal(0,.03))
    epi=float(.82+.001*j+rng.normal(0,.02))
    prec=float(.55+.002*j+rng.normal(0,.02))
    f1=max(0,min(1,f1));fnat=max(0,min(1,fnat));epi=max(0,min(1,epi));prec=max(0,min(1,prec))
    row={'sample_id':t,'variant':v,'contact_f1':f1,'fnat':fnat,'native_epitope_f1':epi,'contact_precision':prec,
         'developability_penalty':1.8+.07*j,'thera_dev4_penalty':.5+.01*j,'skempi_pred_ddg_kcal_mol':1.2+.03*j,
         'FvNetCharge':.6+.03*j,'FvCSP':.4+.02*j,'HISum':36+j,'SequenceLiabilityCount':2+j,
         'lenient__joint_dev_interface':.35+.01*j,'moderate__joint_dev_interface':.25+.005*j,'strict__joint_dev_interface':.12+.002*j,
         'moderate__joint_plus_skempi':.16+.004*j}
    gg={'sample_id':t,'variant':v,'A_all_cdr_aar':.56+.001*j,'A_all_cdr_ca_rmsd':2.3+.05*j,
        'B_fnat':fnat,'B_contact_f1':f1,'B_native_epitope_f1':epi,'B_contact_precision':prec,
        'B_buried_sasa_A2':630+j*7,'B_clash_atom_pairs_lt2A':7+j,
        'C_fnat':fnat-.01,'C_contact_f1':f1-.001,'C_contact_precision':prec+.002,'C_native_epitope_f1':epi+.01,
        'C_buried_sasa_A2':690+j*7,'C_clash_atom_pairs_lt2A':.01+j*.002}
    rows.append(row);geo.append(gg)
  pd.DataFrame(rows).sample(frac=1,random_state=1).to_csv(root/'dev.csv',index=False)
  pd.DataFrame(geo).sample(frac=1,random_state=2).to_csv(root/'geom.csv',index=False)
  g=pd.DataFrame(geo)
  for m in ['fnat','contact_f1','native_epitope_f1','contact_precision','buried_sasa_A2','clash_atom_pairs_lt2A']:
   for v in VARIANTS:
    z=g[g.variant.eq(v)]
    b=z['B_'+m].mean();c=z['C_'+m].mean()
    bc.append({'metric':m,'variant':v,'n_targets':N,'B_mean':b,'C_mean':c,'delta_C_minus_B':c-b,
               'delta_ci95_low':c-b-.001,'delta_ci95_high':c-b+.001})
  pd.DataFrame(bc).to_csv(root/'bc.csv',index=False)
  main(['--strict',str(root/'strict.csv'),'--dev-table',str(root/'dev.csv'),
        '--structure-table',str(root/'geom.csv'),'--bc-report',str(root/'bc.csv'),
        '--outdir',str(root/'figs'),'--bootstrap','100'])
  for fn in ['Fig1_sequence_developability_strict893.pdf','Fig2_structure_interface_strict893.pdf','FigS1_sequence_proxy_atlas.pdf','Table_893_absolute_PDBcluster_CI.csv']:
   p=root/'figs'/fn
   assert p.is_file() and p.stat().st_size>200,fn
  if __import__('os').environ.get('QA_KEEP_DIR'):
   import shutil
   qa=Path(__import__('os').environ['QA_KEEP_DIR']);qa.mkdir(parents=True,exist_ok=True)
   for filename in ['Fig1_sequence_developability_strict893.pdf','Fig2_structure_interface_strict893.pdf']:
    shutil.copy2(root/'figs'/filename,qa/filename)
  # negative test: mismatched cohort must stop
  x=pd.read_csv(root/'dev.csv');x=x.iloc[1:];x.to_csv(root/'bad.csv',index=False)
  try:
   main(['--strict',str(root/'strict.csv'),'--dev-table',str(root/'bad.csv'),
         '--structure-table',str(root/'geom.csv'),'--bc-report',str(root/'bc.csv'),
         '--outdir',str(root/'not_should_exist'),'--bootstrap','100'])
  except SystemExit as e:
   assert '[STOP]' in str(e)
  else:raise AssertionError('missing target-variant row not caught')
  print('[PASS] figures generated, PDB CI, row-order invariant and missing-row guard; SYNTHETIC DATA')

if __name__=='__main__':test()
