#!/usr/bin/env python3
import tempfile, subprocess, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import benchmark_b as b

def pdb(path,shift=0,backbone=False,ag_bad=False,renumber=False):
    rows=[];i=1
    for ch,y in [('H',0),('L',3),('A',6)]:
        for j in range(1,4):
            for a,(dx,dy,dz) in {'N':(-.5,0,0),'CA':(0,0,.2),'C':(.5,.2,0),'O':(.7,.4,0),'CB':(0,-.5,.8)}.items():
                if ch!='A' and backbone and a=='CB':continue
                if ag_bad and ch=='A' and a=='CB' and j==1:continue
                x=j*3.5+dx+(shift if ch!='A' else 0);Y=y+dy;z=dz
                k=j+100 if renumber and ch=='H' else j
                rows.append(f'ATOM  {i:5d} {a:>4s} ALA {ch}{k:4d}    {x:8.3f}{Y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {a[0]:>2s}');i+=1
        rows.append('TER')
    path.write_text('\n'.join(rows)+'\nEND\n')

def run(*args):
    q=subprocess.run([sys.executable,'-B',str(Path(b.__file__)),*map(str,args)],capture_output=True,text=True)
    if q.returncode:raise RuntimeError(q.stdout+'\n'+q.stderr)
    return q.stdout

with tempfile.TemporaryDirectory() as td:
    p=Path(td);ref=p/'ref.pdb';pdb(ref);rows=[];allatoms=[]
    for j,sid in enumerate(['pdb_000010op_H_L','pdb_000010op_I_M','pdb_000010oq_H_L']):
        for model,shift in zip(b.MODELS,[0,1,3]):
            for i in range(10):
                f=p/f'{sid}_{model}_{i}.pdb';s=f.with_suffix('.all.pdb');pdb(f,shift,backbone=model=='AbWeave');pdb(s,shift)
                r=dict(model=model,sample_id=sid,candidate_index=i,candidate_id=f.stem,native_pdb=str(f),reference_pdb=str(ref),pred_heavy_chain='H',pred_light_chain='L',pred_antigen_chains='["A"]',reference_heavy_chain='H',reference_light_chain='L',reference_antigen_chains='["A"]',antigen_mapping_csv='');rows.append(r);allatoms.append(dict(**{k:r[k] for k in b.KEY},standardized_allatom_pdb=str(s)))
    m=p/'manifest.csv';pd.DataFrame(rows).to_csv(m,index=False);a=p/'allatom.csv';pd.DataFrame(allatoms).to_csv(a,index=False)
    common=['--manifest',m,'--out',p/'out','--workers',2,'--expected-targets',3]
    run('audit',*common);d=pd.read_csv(p/'out/audit/candidate_results.csv');assert len(d)==90 and d.heavy_antigen_inventory_ok.eq(1).all();assert d[d.model=='AbWeave'].pred_ab_missing_sidechain_atoms.eq(6).all()
    print('[PASS] 90-row common cohort; distinguish backbone-only and all-heavy; exact mapping')
    run('native',*common);run('heavy',*common,'--allatom-manifest',a);d=pd.read_csv(p/'out/heavy/candidate_results.csv');assert np.allclose(d[d.model=='AbWeave'].dockq_ab_ag,1);assert np.allclose(d[d.model=='AbWeave'].contact_f1_heavy5,1)
    print('[PASS] identical reference scores 1; antigen/backbone preservation and heavy-atom scoring')
    run('report','--scores',p/'out/heavy/candidate_results.csv','--out',p/'report','--expected-targets',3,'--bootstrap',1000);z=json.loads((p/'report/PASS.json').read_text());assert z['targets']==3 and z['clusters']==2
    print('[PASS] target-equal PDB-cluster paired statistics and figure output')
    # Deliberately remove an antigen atom and renumber a candidate heavy chain.
    f=Path(rows[0]['native_pdb']);pdb(f,backbone=True,ag_bad=True);rr=b.worker((rows[0]['sample_id'],[r for r in rows if r['sample_id']==rows[0]['sample_id']],{'stage':'audit','out':str(p),'allow_positional_antibody':False,'seed':2026}));assert all(x.get('heavy_antigen_inventory_ok')==0 for x in rr)
    pdb(f,backbone=True,renumber=True);rr=b.worker((rows[0]['sample_id'],[r for r in rows if r['sample_id']==rows[0]['sample_id']],{'stage':'audit','out':str(p),'allow_positional_antibody':False,'seed':2026}));assert rr[0]['status']=='error' and 'numbering differs' in rr[0]['error']
    print('[PASS] antigen inventory discrepancy and ambiguous antibody renumbering are not silently accepted')
