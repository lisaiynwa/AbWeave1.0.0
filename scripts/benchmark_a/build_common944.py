#!/usr/bin/env python3
"""Filter existing target-level benchmark tables to the audited nativeness cohort.
No candidate generation/scoring. Refuses to publish if source cohorts disagree.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ['AbWeave','AntiBMPNN','AntiFold','DiffAb','ProteinMPNN-Ab','ProteinMPNN-AbAg','dyMEAN']
REGIONS = ['HCDR1','HCDR2','HCDR3','LCDR1','LCDR2','LCDR3']
SEQ = ['mean_all_cdr_aar','pairwise_diversity','unique_rate','best100_all_cdr_aar'] + [f'mean_{r}_aar' for r in REGIONS]
NAT = ['pAbNatiV_HL'] + [f'pAbNatiV_{r}' for r in REGIONS]
ID = 'sample_id'

def require(test, msg):
    if not test: raise ValueError(msg)

def load_module(path, name):
    sys.path.insert(0,str(path.parent))
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def read(path):
    return pd.read_csv(path, dtype={ID:str}, low_memory=False)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def metric_rows(obj, metric):
    if isinstance(obj,pd.DataFrame):
        yield from metric_rows(obj.to_dict('records'),metric)
    elif isinstance(obj,dict):
        if obj.get('metric') == metric and all(k in obj for k in ['model','mean','ci95_low','ci95_high']):
            yield obj
        else:
            for v in obj.values(): yield from metric_rows(v,metric)
    elif isinstance(obj,(tuple,list)):
        for v in obj: yield from metric_rows(v,metric)

def exact_models(df, label):
    require(len(df)==7 and set(df.model)==set(MODELS) and not df.model.duplicated().any(),f'{label}: invalid model rows')
    return df.set_index('model').loc[MODELS]

def nat_ids(module,t,n,m):
    ids=module.common_targets_for_metric(t,n,m,95,need_native=True)
    return set(map(str,ids))

def validate_nat(module,t,n,old,allids,seed,full=True):
    out={}; rows=[]
    for m in NAT if full else NAT[:1]:
        k='delta_'+m
        ids=nat_ids(module,t,n,m)
        require(len(ids)==944 and ids<=allids,f'{k}: n={len(ids)}, not a 944-target subset')
        ref=exact_models(old.loc[old.metric.eq(k)],k)
        require(pd.to_numeric(ref.n_common_targets).eq(944).all(),f'{k}: original n != 944')
        require(pd.to_numeric(ref.min_valid_candidates).eq(95).all(),f'{k}: original threshold != 95')
        # Replay the original evaluator on the saved target/native tables.
        result=module.summarize_metric(t,n,m,95,10000 if full else 20,seed,delta=True)
        current=exact_models(pd.DataFrame(list(metric_rows(result,k))),k+' replay')
        require(np.allclose(current['mean'].astype(float),ref['mean'].astype(float),atol=5e-8,rtol=0),f'{k}: replay means disagree with original summary')
        if full:
            for field in ['ci95_low','ci95_high']:
                require(np.allclose(current[field].astype(float),ref[field].astype(float),atol=5e-8,rtol=0),f'{k}: replay {field} disagrees; check original seed/order')
        out[k]=ids
        rows.append(dict(metric=k,n_targets=len(ids),mean_reproduced=True,ci_reproduced=full))
    if full:
        first=out['delta_pAbNatiV_HL']
        for k,ids in out.items():
            require(ids==first,f'{k}: same count but different IDs; common intersection = {len(set.intersection(*out.values()))}. Stop; do not force 944.')
    return out,rows

def find_tables(folder, explicit_target, explicit_native):
    # Only inspect saved analysis CSVs, not raw predictions or large mapping files.
    candidates=[]
    for p in sorted(folder.rglob('*.csv')):
        if p.stat().st_size>100_000_000: continue
        header=pd.read_csv(p,nrows=0).columns.tolist()
        if ID not in header: continue
        if not any('pabnativ' in c.lower() for c in header): continue
        candidates.append((p,header))
    ts=[explicit_target] if explicit_target else [p for p,c in candidates if 'model' in c]
    ns=[explicit_native] if explicit_native else [p for p,c in candidates if 'model' not in c or 'native' in p.name.lower()]
    print('[NAT TARGET OPTIONS]',*[str(p) for p in ts],sep='\n')
    print('[NAT NATIVE OPTIONS]',*[str(p) for p in ns],sep='\n')
    require(ts and ns,'No saved nativeness target/native tables found. Inspect original analyzer and specify --nat-target / --nat-native.')
    return ts,ns

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('/data/lis/xabgen_v2'))
    ap.add_argument('--nat-target',type=Path)
    ap.add_argument('--nat-native',type=Path)
    ap.add_argument('--nat-seed',type=int,default=20260903)
    ap.add_argument('--seq-seed',type=int,default=20260903,help='Explicit seed for new sequence bootstrap; 10,000 target resamples')
    a=ap.parse_args()
    pkg=a.root/'scripts/benchmark_a'; base=a.root/'outputs/benchmark_A'
    seqdir=base/'results_common968'; ndir=base/'abnativ_common968_fvcomplete/final_analysis_common968/results'
    out=base/'results_common944'
    for p in [seqdir/'target_metrics.csv',seqdir/'model_summary_long.csv',ndir/'naturalness_model_summary_long.csv']:
        require(p.is_file(),f'Missing {p}')
    seq=read(seqdir/'target_metrics.csv'); old=read(seqdir/'model_summary_long.csv'); nat=read(ndir/'naturalness_model_summary_long.csv')
    require(set([ID,'model','n_candidates',*SEQ])<=set(seq),f'Sequence target table columns: {list(seq)}')
    require(seq[ID].notna().all() and seq[ID].str.strip().ne('').all(), 'Empty sample ID')
    require(set(seq.model)==set(MODELS) and not seq.duplicated(['model',ID]).any(),'Invalid sequence model/target keys')
    require(pd.to_numeric(seq.n_candidates).eq(100).all(),'Not 100 draws for each sequence target')
    allids=set(seq[ID]); require(len(allids)==968 and len(seq)==7*968,'Unexpected sequence cohort size')
    require(all(set(g[ID])==allids for _,g in seq.groupby('model')),'Sequence models have different IDs')
    for m in SEQ:
        seq[m]=pd.to_numeric(seq[m],errors='raise')
        require(seq[m].between(0,1).all(),f'{m}: invalid sequence values')
        ref=exact_models(old.loc[old.metric.eq(m)],m)
        require(pd.to_numeric(ref.n_targets).eq(968).all(),f'{m}: old count not 968')
        actual=seq.groupby('model')[m].mean().reindex(MODELS)
        require(np.allclose(actual,ref['mean'].astype(float),atol=5e-8,rtol=0),f'{m}: old mean does not reproduce')
    print('[PASS] 968 targets x 7 models x 100 draws; all 10 original sequence means reproduce')
    nm=load_module(pkg/'09_analyze_abnativ2_naturalness.py','original_naturalness')
    sm=load_module(pkg/'03_evaluate_benchmark_a.py','original_benchmark_a')
    ts,ns=find_tables(ndir,a.nat_target,a.nat_native)
    matches=[]; errors=[]
    for tp in ts:
        t=read(tp)
        for npth in ns:
            if tp==npth: continue
            try:
                n=read(npth)
                validate_nat(nm,t,n,nat,allids,a.nat_seed,full=False)
                matches.append((tp,npth))
            except Exception as e:
                errors.append(f'{tp.name} + {npth.name}: {type(e).__name__}: {e}')
    if len(matches)!=1:
        print('[MATCHES]',matches)
        print('\n'.join(errors[:30]))
        require(False,'Need exactly one original nativeness table pair; specify --nat-target and --nat-native, or inspect original function schema.')
    tp,npth=matches[0]
    ids_by_metric,nat_audit=validate_nat(nm,read(tp),read(npth),nat,allids,a.nat_seed,full=True)
    ids=ids_by_metric['delta_pAbNatiV_HL']
    print('[PASS] Seven nativeness endpoints share identical 944 IDs; original means and CIs reproduced')
    keep=seq.loc[seq[ID].isin(ids)].copy().sort_values(['model',ID])
    require(len(keep)==7*944 and all(set(g[ID])==ids for _,g in keep.groupby('model')),'Filtered sequence cohort invalid')
    rows=[]; rng=np.random.default_rng(a.seq_seed)
    for model in MODELS:
        sub=keep.loc[keep.model.eq(model)]
        for m in SEQ:
            v=sub[m].to_numpy(float)
            lo,hi=sm.bootstrap_mean_ci(v,10000,rng)
            rows.append(dict(model=model,metric=m,n_targets=944,mean=float(v.mean()),ci95_low=float(lo),ci95_high=float(hi)))
    new=pd.DataFrame(rows)
    comp=old.loc[old.metric.isin(SEQ),['model','metric','n_targets','mean','ci95_low','ci95_high']].merge(new,on=['model','metric'],suffixes=('_968','_944'),validate='one_to_one')
    comp['delta_944_minus_968']=comp.mean_944-comp.mean_968
    wide=keep.pivot(index=ID,columns='model',values='pairwise_diversity')
    both=(wide.AbWeave>wide.AntiFold)&(wide.AbWeave<wide.DiffAb)
    # Write only after all checks pass. Never overwrite original 968 outputs.
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({ID:sorted(ids)}).to_csv(out/'common_targets_944.csv',index=False)
    pd.DataFrame({ID:sorted(allids-ids)}).to_csv(out/'excluded_targets_24.csv',index=False)
    pd.DataFrame([(k,i) for k,v in ids_by_metric.items() for i in sorted(v)],columns=['metric',ID]).to_csv(out/'nativeness_metric_target_ids.csv',index=False)
    keep.to_csv(out/'target_metrics.csv',index=False)
    new.to_csv(out/'model_summary_long.csv',index=False)
    nat.loc[nat.metric.isin(['delta_'+m for m in NAT])].to_csv(out/'naturalness_model_summary_long.csv',index=False)
    comp.to_csv(out/'comparison_968_vs_944.csv',index=False)
    audit=dict(status='PASS',n_targets=944,n_excluded=24,n_models=7,n_draws=100,sequence_occurrences=7*944*100,seq_seed=a.seq_seed,nat_seed=a.nat_seed,n_bootstrap=10000,nat_min_valid=95,nativeness_audit=nat_audit,abweave_diversity_between_antifold_diffab=int(both.sum()),inputs={str(p):digest(p) for p in [seqdir/'target_metrics.csv',seqdir/'model_summary_long.csv',ndir/'naturalness_model_summary_long.csv',tp,npth,pkg/'09_analyze_abnativ2_naturalness.py',pkg/'03_evaluate_benchmark_a.py']})
    (out/'cohort_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('[PASS] Outputs:',out)
    print(new.loc[new.metric.isin(SEQ[:3])].to_string(index=False))
    print('[PAPER] AbWeave diversity between AntiFold and DiffAb:',int(both.sum()),'/944')

if __name__=='__main__':
    main()
