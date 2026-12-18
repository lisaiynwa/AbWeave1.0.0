import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import rawqc as r

def main():
    # A synthetic linear backbone tests exact bond thresholds and clash exclusions.
    res=[]
    for c,role,y in [('A','ab',0.),('B','ag',10.)]:
        for n in range(1,4):
            x=(n-1)*4.31
            res.append((dict(chain=c,resseq=n,role=role),dict(name='GLY',atoms={k:np.array([x+v,y,0.]) for k,v in [('N',0),('CA',1.46),('C',2.98),('O',4.21)]})))
    z=r.geometry(res);assert z['ab_CN_long']==0 and z['ab_CN_short']==0 and z['ab_N_CA_bad']==0 and z['bb_clash_cross']==0
    res[1][1]['atoms']['N']+=np.array([4.,0.,0.]);bad=r.geometry(res);assert bad['ab_CN_long']==1 and bad['ab_N_CA_bad']==1
    rows=[]
    for sid,pid in [('pdb_a_H_L','a'),('pdb_a_I_M','a'),('pdb_b_H_L','b')]:
        for arm in r.ARMS:
            for i in range(10):
                row=dict(z,arm=arm,sample_id=sid,pdb_id=pid,candidate_index=str(i),status='ok',interface_present=int(i!=9),sep_dG_separated=1000 if i==0 else -3.,rigid_dG_separated=-2.,sep_sc_value=.5,sep_packstat=.5,backbone_max_delta_A=0.,clash_atom_pairs_lt2A=int(i==1),fullref_ca8_fnat=.5,predicted_peptide_breaks=0)
                if i==2: row['ab_CN_long']=1
                rows.append(row)
    d=r.flags(pd.DataFrame(rows));assert d.strict_pass.sum()==63 and d.relaxed_pass.sum()==72 and d.no_interface.sum()==9
    # Large positive energy is NOT a screening criterion.
    assert d.loc[d.candidate_index.eq('0'),'strict_pass'].eq(1).all()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);r.stats(d,'smoke',p);q=pd.read_csv(p/'cluster_statistics.csv');s=q.query("subset=='all' and metric=='sep_dG_separated' and contrast=='AbWeave'").iloc[0];assert np.isclose(s['mean'],(1000-8*3)/9) and s.n_targets==3 and s.bootstrap_universe_clusters==2 and s.eligible_candidates_first==27
        t=q.query("subset=='strict' and metric=='sep_dG_separated' and contrast=='AbWeave_minus_DiffAb'").iloc[0];assert t['mean']==0 and t.eligible_candidates_first==21 and t.eligible_candidates_second==21
    # Technical failure is not automatically no-interface, or negative energy.
    a=d.iloc[:1].copy();a['status']='error';a['interface_present']=np.nan;a['clash_atom_pairs_lt2A']=np.nan;a['sep_dG_separated']=np.nan;f=r.flags(a);assert f.score_failed.iloc[0]==1 and pd.isna(f.no_interface.iloc[0]) and f.strict_pass.iloc[0]==0
    print('[PASS] geometry thresholds, frozen screening logic, high-energy retention, missing-score handling, paired cluster bootstrap')
if __name__=='__main__':main()
