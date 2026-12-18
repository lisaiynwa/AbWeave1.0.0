#!/usr/bin/env python3
"""Select illustrative cases from the frozen Benchmark B common950 scores.
Read-only inputs; no new prediction, rescoring or bootstrap. Python 3.9+, pandas/numpy.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ['AbWeave', 'DiffAb', 'dyMEAN']
METRICS = {
    'fullref_ca8_fnat': 'Fnat',
    'fullref_ca8_precision': 'Precision',
    'fullref_ca8_contact_f1': 'F1',
    'irmsd_bb_A': 'iRMSD_A',
    'ab_bb_rmsd_ag_aligned_A': 'Ab_RMSD_A',
}
EXPECTED = np.array([[.7447212293,.6718978154,.6887051737,1.7146482374,1.0734153918],
                     [.7227853375,.6177561276,.6495014363,2.2416692566,1.3987854206],
                     [.3121925107,.1807235339,.2119416745,6.5788824031,22.6356860701]])
F1 = 'fullref_ca8_contact_f1'
KEY = ['sample_id', 'model', 'candidate_id']
RANK_FEATURES = MODELS + ['delta_A_DiffAb', 'delta_A_dyMEAN']


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def centrality(frame):
    # Distance from the marginal median ranks; average over five features.
    # Midranks, rather than raw units, give every feature equal scale.
    p=(frame[RANK_FEATURES].rank(method='average')-.5)/len(frame)
    return (p-.5).abs().mean(axis=1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('/data/lis/xabgen_v2'))
    ap.add_argument('--scores',type=Path)
    ap.add_argument('--rawqc-targets',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    base=a.root/'outputs/bioinformatics_revision/benchmarkB_three_models'
    src=a.scores or base/'structural_evaluation_v3/native/candidate_results.csv'
    raw=a.rawqc_targets or base/'rosetta_interface_v1/rawqc_v1/full/target_means.csv'
    need(src.is_file(),f'Missing score file: {src}')
    need(raw.is_file(),f'Missing RawQC target file: {raw}')
    need(not a.out.exists() or (a.out.is_dir() and not any(a.out.iterdir())),f'Output is not empty: {a.out}; choose a new directory')
    digest=sha(src)
    marker=src.parent/'PASS.json'
    if marker.is_file():
        recorded=json.loads(marker.read_text()).get('table_sha256')
        need(recorded is not None and recorded==digest,'Frozen score hash differs from PASS.json')
        print('[PASS] Score file SHA256 matches PASS.json')
    else:
        print('[NOTE] PASS.json absent; verifying score contents and frozen aggregate means')
    d=pd.read_csv(src,dtype={x:str for x in ['pdb_id','sample_id','model','candidate_id']},low_memory=False)
    required=set(KEY+['pdb_id','status','native_pdb','reference_pdb']+list(METRICS))
    need(required<=set(d),f'Missing score columns: {required-set(d)}')
    need(d[list(required)].notna().all().all(),'Missing required candidate fields')
    need(len(d)==28500 and d.status.eq('ok').all(),'Expected 28500 successfully scored records')
    need(set(d.model)==set(MODELS) and not d.duplicated(KEY).any(),'Unexpected models or duplicate candidate keys')
    need(d.sample_id.nunique()==950 and d.pdb_id.nunique()==511,'Expected 950 targets / 511 PDB accessions')
    need(d.groupby('sample_id').pdb_id.nunique().eq(1).all(),'Inconsistent PDB mapping')
    need(d.groupby('sample_id').model.nunique().eq(3).all() and d.groupby(['sample_id','model']).size().eq(10).all(),'Incomplete paired cohort')
    for m in METRICS:
        d[m]=pd.to_numeric(d[m],errors='raise')
        need(np.isfinite(d[m]).all(),f'Nonfinite {m}')
        need(d[m].ge(0).all(),f'Negative {m}')
        if m.startswith('fullref_'): need(d[m].le(1).all(),f'Out-of-range {m}')
    t=d.groupby(['sample_id','pdb_id','model'],sort=True)[list(METRICS)].mean().reset_index()
    means=t.groupby('model')[list(METRICS)].mean().loc[MODELS]
    need(np.allclose(means.to_numpy(),EXPECTED,rtol=0,atol=1.1e-6),'Aggregate means disagree with manuscript Benchmark B; stop')
    print('[PASS] 950 targets / 511 PDB accessions / 28,500 candidate records; 15/15 frozen aggregate means match')
    print(means.rename(columns=METRICS).round(6).to_string())
    # Raw backbone clashes, not repacked atom clashes. Only target means are available here.
    c=pd.read_csv(raw,dtype={'sample_id':str,'pdb_id':str,'arm':str},low_memory=False)
    need({'sample_id','pdb_id','arm','metric','mean','count','subset'}<=set(c),'Unexpected RawQC schema')
    c=c.loc[c.subset.eq('all') & c.metric.eq('bb_clash_cross')].rename(columns={'arm':'model','mean':'raw_backbone_clashes_mean'})
    ck=['sample_id','pdb_id','model']
    need(len(c)==2850 and not c.duplicated(ck).any() and c['count'].eq(10).all(),'Raw clash cohort/count mismatch')
    need(set(map(tuple,c[ck].to_numpy()))==set(map(tuple,t[ck].to_numpy())),'Raw clash target keys differ from B1')
    c['raw_backbone_clashes_mean']=pd.to_numeric(c['raw_backbone_clashes_mean'],errors='raise')
    need(np.isfinite(c.raw_backbone_clashes_mean).all() and c.raw_backbone_clashes_mean.ge(0).all(),'Invalid raw clash means')
    need(np.allclose(c.groupby('model').raw_backbone_clashes_mean.mean().loc[MODELS],[3.2464210526,4.7056842105,30.2073684211],rtol=0,atol=1.1e-6),'Raw clash grand means differ')
    print('[PASS] Raw backbone clash target means match frozen Table 1')
    w=t.pivot(index=['sample_id','pdb_id'],columns='model',values=F1).reset_index()
    w['delta_A_DiffAb']=w.AbWeave-w.DiffAb
    w['delta_A_dyMEAN']=w.AbWeave-w.dyMEAN
    w['typical_distance']=centrality(w)
    w['AbWeave_percentile']=w.AbWeave.rank(method='average',pct=True)*100
    typical=w.sort_values(['typical_distance','sample_id']).copy()
    first=typical.iloc[0]
    q25=float(w.AbWeave.quantile(.25))
    hard=w.loc[(w.AbWeave<=q25)&(w.delta_A_DiffAb<0)].copy()
    need(len(hard)>0,'No difficult target meets frozen selection rule')
    hard['challenging_distance']=centrality(hard)
    hard=hard.sort_values(['challenging_distance','sample_id'])
    hard=hard[hard.pdb_id.ne(first.pdb_id)]
    need(len(hard)>0,'No challenging target from a different PDB accession')
    selected=pd.DataFrame([dict(first,case='A_typical'),dict(hard.iloc[0],case='B_challenging')])
    a.out.mkdir(parents=True,exist_ok=True)
    typical.to_csv(a.out/'typical_ranked_all950.csv',index=False)
    hard.to_csv(a.out/'challenging_ranked.csv',index=False)
    selected.to_csv(a.out/'selected_cases.csv',index=False)
    sel=d.merge(selected[['sample_id','pdb_id','case']],on=['sample_id','pdb_id'],validate='many_to_one')
    need(len(sel)==60,'Expected 60 selected candidate records')
    # In B1, native_pdb is the model-generated complex, not the experimental reference.
    sel['predicted_file_exists']=sel.native_pdb.map(lambda p:Path(p).is_file())
    sel['reference_file_exists']=sel.reference_pdb.map(lambda p:Path(p).is_file())
    sel.sort_values(['case','model','candidate_id']).to_csv(a.out/'selected_candidate_records.csv',index=False)
    summary=sel.groupby(['case','sample_id','pdb_id','model'])[list(METRICS)].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(x for x in pair if x) for pair in summary.columns]
    summary=summary.merge(c[ck+['raw_backbone_clashes_mean']],on=ck,validate='one_to_one')
    summary.to_csv(a.out/'selected_case_metrics.csv',index=False)
    print('\n===== COHORT SELECTION =====')
    print(f'AbWeave F1 Q25 = {q25:.6f}; challenging pool after PDB exclusion = {len(hard)}')
    print('\nTypical top 5:')
    print(typical[['sample_id','pdb_id']+RANK_FEATURES+['typical_distance']].head(5).round(6).to_string(index=False))
    print('\nChallenging top 5:')
    print(hard[['sample_id','pdb_id']+RANK_FEATURES+['challenging_distance']].head(5).round(6).to_string(index=False))
    print('\n===== SELECTED CASES =====')
    print(selected[['case','sample_id','pdb_id']+RANK_FEATURES+['AbWeave_percentile']].round(6).to_string(index=False))
    print('\n===== FIGURE VALUES (within-target mean and sample SD, n=10) =====')
    print(summary[['case','model',F1+'_mean',F1+'_std','fullref_ca8_fnat_mean','fullref_ca8_fnat_std','irmsd_bb_A_mean','irmsd_bb_A_std','raw_backbone_clashes_mean']].round(4).to_string(index=False))
    missing=sel.loc[~(sel.predicted_file_exists & sel.reference_file_exists),['case','model','candidate_id','native_pdb','reference_pdb','predicted_file_exists','reference_file_exists']]
    missing.to_csv(a.out/'missing_structure_files.csv',index=False)
    print('\n===== STRUCTURE FILES =====')
    print(f'Predicted paths found: {sel.predicted_file_exists.sum()}/60; reference paths found: {sel.reference_file_exists.sum()}/60')
    if len(missing):
        print('[REVIEW] Missing paths: see missing_structure_files.csv. Do not silently replace selected cases.')
    else:
        print('[PASS] All selected paths exist; residue/chain mapping and actual structures still require rendering-stage QC')
    manifest={'scores':str(src),'scores_sha256':digest,'rawqc_targets':str(raw),'rawqc_sha256':sha(raw),'n_targets':950,'n_pdb_accessions':511,'n_candidates':28500,'rule':'Typical: minimum mean absolute distance to 0.5 midranks of three model F1s and two paired F1 differences across 950 targets. Challenging: AbWeave F1 <= cohort Q25 and AbWeave F1 < DiffAb F1; minimum same rank distance within this subset, different PDB from typical; ties sorted by sample_id.','q25':q25,'missing_candidate_or_reference_paths':len(missing),'clash_note':'RawQC target means only; candidate-level clash SD not available from this input.'}
    (a.out/'selection_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('[SAVED]',a.out)

if __name__=='__main__':
    main()
