#!/usr/bin/env python3
"""Reaggregate archived Figure 2 score occurrences; independent percentile CIs."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

def need(x,m):
    if not x:raise RuntimeError(m)
def ci(x,clusters,draws,seed):
    z=pd.DataFrame({'v':np.asarray(x,float),'cluster':np.asarray(clusters)});need(np.isfinite(z.v).all(),'Nonfinite eligible value')
    g=z.groupby('cluster',sort=True).v.agg(['sum','count']);s=g['sum'].to_numpy();n=g['count'].to_numpy();rng=np.random.default_rng(seed);bs=[]
    for start in range(0,draws,256):
        i=rng.integers(0,len(g),size=(min(256,draws-start),len(g)));bs.extend(s[i].sum(1)/n[i].sum(1))
    return len(g),*map(float,np.quantile(bs,[.025,.975]))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--draws',type=int,default=10000);p.add_argument('--seed',type=int,default=20260903);a=p.parse_args();arc=a.archive.resolve();out=a.out.resolve();need(a.draws>=1000 and not out.is_relative_to(arc),'Invalid output or draws');out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(Path(__file__).resolve().parent/'scripts/benchmark_a'));from abnativ2_common import load_pair_scores,norm_seq
    base=arc/'outputs/benchmark_A';f=base/'results_common944';nat=base/'abnativ_common968_fvcomplete';model=['AbWeave','AntiBMPNN','AntiFold','DiffAb','ProteinMPNN-Ab','ProteinMPNN-AbAg','dyMEAN'];keys=['model','sample_id'];ids=set(pd.read_csv(f/'common_targets_944.csv').sample_id);need(len(ids)==944,'Wrong cohort');mp=pd.read_csv(f/'sample_to_pdb_verified.csv',dtype=str);need(len(mp)==944 and mp.sample_id.is_unique and set(mp.sample_id)==ids and mp.pdb_id.nunique()==507,'Invalid accession map');mp=mp.set_index('sample_id').pdb_id
    seq=pd.read_csv(f/'target_metrics.csv');need(len(seq)==6608 and not seq.duplicated(keys).any() and set(seq.sample_id)==ids and set(seq.model)==set(model),'Sequence table identity')
    ns=pd.read_csv(f/'naturalness_model_summary_long.csv');es=pd.read_csv(f/'nativeness_metric_target_ids.csv',dtype=str);need(set(['metric','sample_id'])<=set(es),'Eligibility schema');m=pd.read_csv(f/'abnativ_mapping_all_rows.csv.gz',dtype=str,keep_default_na=False,usecols=['model','sample_id','candidate_index','kind','heavy_seq','light_seq']);need(len(m)==661744,'Mapping size');m['_vh']=m.heavy_seq.map(norm_seq);m['_vl']=m.light_seq.map(norm_seq);scores=load_pair_scores(nat/'abnativ2_scores/paired_full/common968_paired_abnativ_seq_scores.csv.gz');m=m.merge(scores,on=['_vh','_vl'],how='left',validate='many_to_one');c=m[m.kind.eq('candidate')];n=m[m.kind.eq('native')].set_index('sample_id');need(len(c)==660800 and len(n)==944 and n.index.is_unique and set(n.index)==ids and not c.duplicated(keys+['candidate_index']).any() and c.groupby(keys).size().eq(100).all(),'Occurrence identity')
    result=[];values=[];issues=[]
    def emit(z,metric,model_name,ref=None,counts=None,ref_type='none'):
        z=z.sort_index();need(z.index.is_unique and set(z.index)<=ids and np.isfinite(z).all(),'Invalid target values');clusters,lo,hi=ci(z,mp.loc[z.index],a.draws,a.seed);_,tl,th=ci(z,z.index,a.draws,a.seed)
        r={'metric':metric,'model':model_name,'n_targets':len(z),'n_clusters':clusters,'mean':float(z.mean()),'cluster_ci95_low':lo,'cluster_ci95_high':hi,'target_ci95_low':tl,'target_ci95_high':th,'n_valid_candidates':int(counts.sum()) if counts is not None else None,'reference_type':ref_type}
        if ref is not None:
            r.update(frozen_mean=float(ref['mean']),frozen_ci95_low=float(ref['ci95_low']),frozen_ci95_high=float(ref['ci95_high']));r['mean_matches']=abs(r['mean']-r['frozen_mean'])<=1.1e-6;r['cluster_ci_matches']=max(abs(lo-r['frozen_ci95_low']),abs(hi-r['frozen_ci95_high']))<=1.1e-6;r['target_ci_matches']=max(abs(tl-r['frozen_ci95_low']),abs(th-r['frozen_ci95_high']))<=1.1e-6
            if not r['mean_matches']:issues.append('Mean mismatch '+metric+'/'+model_name)
        result.append(r);values.extend({'metric':metric,'model':model_name,'sample_id':i,'pdb_id':mp[i],'value':float(v),'valid_candidates':int(counts.loc[i]) if counts is not None else None} for i,v in z.items())
    source=arc/'scripts/benchmark_a/figures_bib_common944_cluster507/model_summary_long_cluster507.csv';ss=pd.read_csv(source if source.is_file() else f/'model_summary_long.csv');need(not ss.duplicated(['metric','model']).any(),'Sequence summary duplicate')
    for _,r in ss.iterrows():
        metric=r.metric;arm=r.model;need(metric in seq,'Unknown sequence metric '+metric);z=seq[seq.model.eq(arm)].set_index('sample_id')[metric];need(len(z)==int(r.n_targets),'Frozen sequence denominator');emit(z,metric,arm,r,ref_type='cluster_summary' if source.is_file() else 'target_summary')
    for metric,refs in ns.groupby('metric'):
        base_metric=metric.removeprefix('delta_');need(base_metric in scores,'Unrecognized paired metric '+base_metric);need(refs.min_valid_candidates.nunique()==1,'Inconsistent threshold');thr=int(refs.min_valid_candidates.iloc[0]);g=c.groupby(keys)[base_metric].agg(['mean','count']);wide=g['count'].unstack('model').reindex(columns=model);eligible=set(wide.index[wide.ge(thr).all(axis=1)]);delta=metric.startswith('delta_')
        if delta:eligible &= set(n.index[np.isfinite(n[base_metric])])
        frozen_ids=set(es.loc[es.metric.eq(metric),'sample_id']);need(eligible==frozen_ids,'Frozen eligibility mismatch '+metric)
        for _,r in refs.iterrows():
            z=g.loc[r.model].loc[sorted(eligible)];v=z['mean']-(n.loc[z.index,base_metric] if delta else 0);need(len(v)==int(r.n_common_targets),'Frozen naturalness denominator');emit(v,metric,r.model,r,z['count'],'frozen_naturalness_target_summary')
    del m,c,n,scores
    props=pd.read_csv(f/'candidate_A2_properties.csv.gz',usecols=keys+['candidate_index','delta_TheraDev4Penalty_vs_native']);need(len(props)==660800 and not props.duplicated(keys+['candidate_index']).any() and props.groupby(keys).size().eq(100).all(),'A2 occurrence identity');metric='delta_TheraDev4Penalty_vs_native';props[metric]=pd.to_numeric(props[metric],errors='raise');props.loc[~np.isfinite(props[metric]),metric]=np.nan;pg=props.groupby(keys)[metric].agg(['mean','count']);pg.to_csv(out/'A2_target_values_and_counts.csv');wide=pg['count'].unstack('model').reindex(columns=model)
    # A2 eligibility rule has not been established for final figure: publish explicit 100/100 and >=95 sensitivity, no assertion of historical cohort.
    for threshold in (95,100):
        good=sorted(wide.index[wide.ge(threshold).all(axis=1)])
        for arm in model:
            if good:
                z=pg.loc[arm].loc[good];emit(z['mean'],metric+'_min'+str(threshold),arm,counts=z['count'],ref_type='independent_sensitivity_not_frozen')
    pd.DataFrame(result).to_csv(out/'figure2_comparison.csv',index=False);pd.DataFrame(values).to_csv(out/'figure2_target_values.csv.gz',index=False)
    report={'status':'FAIL_MEANS' if issues else 'PASS_MEANS_REVIEW_CI_AND_A2','issues':issues,'draws':a.draws,'seed':a.seed,'cluster_rule':'resample accession clusters with replacement, target-weighted ratio of sums/counts','scope':'reaggregate stored scores, not rerun AbNatiV or physicochemical evaluator','limitations':['Historical CI RNG, ordering and exact recipe must match before claiming exact replay.','A2 is independent sensitivity because final historical eligible cohort/summary not confirmed.','Frozen nativeness table may be target-bootstrap; both target and cluster intervals are reported.']};(out/'figure2_qc.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return 1 if issues else 0
if __name__=='__main__':sys.exit(main())
