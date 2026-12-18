#!/usr/bin/env python3
"""Honest handling of undefined historical Eisenberg HI, retaining every frozen AbWeave candidate.

Uses the exact *v5.3.2* formulas, without altering or regularizing denominators.
Undefined outcomes are NA, not failure/pass; report strict lower/upper rate bounds.
This is a post-hoc statistical sensitivity analysis, not a claim of exact AB-Gen implementation equivalence.
"""
import argparse, importlib.util, json, math, collections, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

METRICS=['pass_lit_FvNetCharge','pass_lit_FvCSP','pass_lit_HISum','pass_lit_joint3']
SEQ=['vh_seq','vl_seq','cdr_h3','cdr_l1','cdr_l3']

def load_engine(path):
    p=Path(path).resolve()
    if not p.is_file(): raise SystemExit('[STOP] missing v532 engine: '+str(p))
    spec=importlib.util.spec_from_file_location('published_style_v532',str(p))
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def hindex_details(s,m):
    counts=collections.Counter(s)
    num=sum(counts[a]*m.EI[a] for a in m.PHOBIC)
    den=sum(counts[a]*m.EI[a] for a in m.PHILIC)
    v=math.nan if abs(den)<1e-12 else -num/den
    return float(num),float(den),float(v)

def evaluate_record(row,m):
    result={k:float('nan') for k in ['lit_VHCharge','lit_VLCharge','lit_FvNetCharge','lit_FvCSP',
                                     'lit_HIndex_H3','lit_HIndex_L1','lit_HIndex_L3','lit_HISum']}
    errs=[]
    h=l=None
    try:
        h=m.clean_seq(row['vh_seq'],'vh_seq');l=m.clean_seq(row['vl_seq'],'vl_seq')
        qh=m.net_charge_historical(h);ql=m.net_charge_historical(l)
        result.update(lit_VHCharge=qh,lit_VLCharge=ql,lit_FvNetCharge=qh+ql,lit_FvCSP=qh*ql)
    except Exception as ex: errs.append(f'CHARGE:{ex!r}')
    cds=[('H3','cdr_h3',h,'lit_HIndex_H3'),('L1','cdr_l1',l,'lit_HIndex_L1'),('L3','cdr_l3',l,'lit_HIndex_L3')]
    hi_valid=True
    for nm,col,chain,dst in cds:
        try:
            cd=m.clean_seq(row[col],col)
            if chain is None or cd not in chain: raise ValueError(f'{nm} IMGT CDR absent from corresponding variable chain')
            num,den,score=hindex_details(cd,m)
            if not math.isfinite(score):
                raise ValueError(f'{nm} ZERO_EISENBERG_DENOM numerator={num:.9g} denominator={den:.9g} cdr={cd}')
            result[dst]=score
        except Exception as ex:
            hi_valid=False
            errs.append(f'{nm}:{ex!s}')
    if hi_valid:
        result['lit_HISum']=result['lit_HIndex_H3']+result['lit_HIndex_L1']+result['lit_HIndex_L3']
    result['score_status']='OK' if not errs else 'PARTIALLY_UNSCORABLE'
    result['score_error']='; '.join(errs)
    result['n_invalid_submetrics']=len(errs)
    return result

def pass_indicator(values,predicate):
    x=pd.to_numeric(values,errors='coerce').to_numpy(dtype=float)
    o=np.full(len(x),np.nan,dtype=float)
    ok=np.isfinite(x)
    o[ok]=predicate(x[ok]).astype(float)
    return o

def ci_cluster(values,groups,boot,seed):
    # Re-sample PDB clusters, preserving all target rows in each sampled cluster.
    g=pd.DataFrame({'v':np.asarray(values,float),'cluster':np.asarray(groups,str)}).groupby('cluster',sort=True).v.agg(['sum','count'])
    ss=g['sum'].to_numpy(float);nn=g['count'].to_numpy(float)
    rng=np.random.default_rng(seed)
    draws=np.empty(boot)
    for i in range(boot):
        ix=rng.integers(len(ss),size=len(ss))
        draws[i]=ss[ix].sum()/nn[ix].sum()
    return float(np.mean(values)),float(np.quantile(draws,.025)),float(np.quantile(draws,.975)),len(ss)

def run(args):
    m=load_engine(args.engine)
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    strict=m.strict_ids(args.strict)
    seq=m.verify_candidates(m.read_csv(args.sequences),strict,'v531 extracted sequence table')
    cand=m.verify_candidates(m.read_csv(args.candidates),strict,'v50 candidate score table')
    if not set(SEQ)<=set(seq):raise SystemExit('[STOP] missing sequence columns '+str(set(SEQ)-set(seq)))
    joined=cand.merge(seq[m.KEY+SEQ],on=m.KEY,how='left',validate='one_to_one',indicator=True)
    if not joined['_merge'].eq('both').all():raise SystemExit('[STOP] candidate keys unmatched')
    joined=joined.drop(columns=['_merge']).sort_values(m.KEY).reset_index(drop=True)
    scored=[]
    for i,row in enumerate(joined[SEQ].to_dict('records')):
        scored.append(evaluate_record(row,m))
        if (i+1)%10000==0:print('[CALC]',i+1,'/',len(joined),flush=True)
    d=pd.concat([joined,pd.DataFrame(scored)],axis=1)
    d['pass_lit_FvNetCharge']=pass_indicator(d.lit_FvNetCharge,lambda x:x<6.20)
    d['pass_lit_FvCSP']=pass_indicator(d.lit_FvCSP,lambda x:x>6.61)
    d['pass_lit_HISum']=pass_indicator(d.lit_HISum,lambda x:(x>=0)&(x<=4))
    triplet=d[['pass_lit_FvNetCharge','pass_lit_FvCSP','pass_lit_HISum']].to_numpy(float)
    # In 3-valued logic a known failure implies joint failure; otherwise a missing value implies unknown.
    d['pass_lit_joint3']=np.where(np.nan_to_num(triplet,nan=1).min(axis=1)==0,0.0,
                                   np.where(np.isfinite(triplet).all(axis=1),1.0,np.nan))
    for met in METRICS:
        vals=d[met].to_numpy(float)
        d[met+'_lower']=np.nan_to_num(vals,nan=0.0)
        d[met+'_upper']=np.nan_to_num(vals,nan=1.0)
        d[met+'_known']=np.isfinite(vals).astype(int)
    assert len(d)==62510 and d[m.KEY].duplicated().sum()==0
    diagnostics=d.loc[d.score_status!='OK',m.KEY+SEQ+['score_status','score_error','n_invalid_submetrics']].copy()
    diagnostics.to_csv(out/'Table_unscorable_candidate_diagnostics.csv',index=False)
    # A missing CDR, malformed VH/VL or numbering inconsistency is a data-integrity
    # failure, unlike an undefined ratio. Never silently treat it as missing-at-random.
    bad=diagnostics[~diagnostics.score_error.map(lambda s: all('ZERO_EISENBERG_DENOM' in piece for piece in str(s).split('; ') if piece))]
    if len(bad):
        print('[STOP] Non-denominator errors require source-PDB/IMGT repair:',len(bad))
        print(bad[m.KEY+['score_error']].head(10).to_string(index=False))
        raise SystemExit('[STOP] See Table_unscorable_candidate_diagnostics.csv; do not publish bounded pass rates from mismatched chain data.')
    d.to_csv(out/'Table_all_62510_candidates_with_missingness.csv',index=False)
    if len(diagnostics):
        print('[WARNING] Unscorable candidates:',len(diagnostics))
        print(diagnostics.score_error.value_counts().head(12).to_string())
    else:print('[PASS] All candidate properties evaluable')
    grouped=d.groupby(['variant','sample_id'],sort=True)
    target=grouped[[k for met in METRICS for k in (met+'_lower',met+'_upper',met+'_known')]].mean().reset_index()
    for met in METRICS:
        maximum=grouped[[met+'_lower',met+'_upper']].max().reset_index()
        target=target.merge(maximum.rename(columns={met+'_lower':met+'_PassAt10_lower',met+'_upper':met+'_PassAt10_upper'}),on=['variant','sample_id'],validate='one_to_one')
    assert len(target)==6251
    target.to_csv(out/'Table_893x7_target_property_pass_bounds.csv',index=False)
    rows=[];pairs=[]
    for idx,met in enumerate(METRICS):
        p_lo=target.pivot(index='sample_id',columns='variant',values=met+'_lower')[m.V].sort_index()
        p_hi=target.pivot(index='sample_id',columns='variant',values=met+'_upper')[m.V].sort_index()
        clusters=np.array([m.pdb_cluster(s) for s in p_lo.index])
        if len(np.unique(clusters))!=493:raise SystemExit('[STOP] unexpected PDB cluster count')
        for j,v in enumerate(m.V):
            lo,lo_ci_low,lo_ci_high,n=ci_cluster(p_lo[v].to_numpy(),clusters,args.bootstrap,args.seed+11*idx+j)
            hi,hi_ci_low,hi_ci_high,n2=ci_cluster(p_hi[v].to_numpy(),clusters,args.bootstrap,args.seed+911*idx+j)
            rows.append({'metric':met,'variant':v,'rate_lower':lo,'rate_upper':hi,
                         'pdb_bootstrap_ci95_lower_rate_low':lo_ci_low,'pdb_bootstrap_ci95_lower_rate_high':lo_ci_high,
                         'pdb_bootstrap_ci95_upper_rate_low':hi_ci_low,'pdb_bootstrap_ci95_upper_rate_high':hi_ci_high,
                         'n_targets':893,'n_clusters':n,'n_unscorable_candidates':int((d.variant.eq(v)&d[met].isna()).sum())})
        for j,v in enumerate(m.V[1:]):
            diff_low=(p_lo.full-p_hi[v]).to_numpy(float)
            diff_up=(p_hi.full-p_lo[v]).to_numpy(float)
            l,l0,l1,n=ci_cluster(diff_low,clusters,args.bootstrap,args.seed+2020+15*idx+j)
            u,u0,u1,n=ci_cluster(diff_up,clusters,args.bootstrap,args.seed+4040+15*idx+j)
            pairs.append({'metric':met,'contrast':'full_minus_'+v,'delta_lower':l,'delta_upper':u,
                          'bootstrap_lower_envelope':l0,'bootstrap_upper_envelope':u1,'n_targets':893,'n_clusters':n})
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'Table_variant_rate_bounds_PDB_bootstrap.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'Table_paired_full_delta_bounds.csv',index=False)
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(1,4,figsize=(17.6,4.7),layout='constrained')
        labels=['Full','Node only','Node+Pair','Recycle1','No interface','No OAS','No pairdist']
        for k,met in enumerate(METRICS):
            z=summary[summary.metric==met].set_index('variant').reindex(m.V)
            a=axs[k];x=np.arange(7);y=z.rate_lower.to_numpy();u=z.rate_upper.to_numpy()
            a.bar(x,y,color=['#226486']+['#9BAEB9']*6,width=.7,label='Certain pass')
            if np.any(u>y+1e-12):
                a.bar(x,np.maximum(u-y,0),bottom=y,color='none',edgecolor='#C28D47',hatch='///',width=.7,linewidth=.6,label='Unscorable bound')
            yerrlo=np.maximum(0,y-z.pdb_bootstrap_ci95_lower_rate_low.to_numpy())
            yerrhi=np.maximum(0,z.pdb_bootstrap_ci95_lower_rate_high.to_numpy()-y)
            a.errorbar(x,y,yerr=np.vstack([yerrlo,yerrhi]),fmt='none',color='#222222',capsize=2,linewidth=.7)
            a.set_xticks(x,labels,rotation=55,ha='right',fontsize=7)
            a.set_ylim(0,1.03);a.set_ylabel('Candidate pass proportion')
            a.set_title(chr(65+k)+'  '+met.replace('pass_lit_',''),loc='left')
            a.grid(axis='y',alpha=.16)
        fig.suptitle('Literature-style developability proxies | bounds retain all 62,510 candidates',fontsize=12)
        fig.text(.5,0,'Hatched cap: strict unknown-outcome upper bound (not an observed success). Black whisker: PDB bootstrap CI on known-pass lower bound.',ha='center',fontsize=8)
        fig.savefig(out/'Fig_property_rate_bounds_v533.pdf',bbox_inches='tight')
        fig.savefig(out/'Fig_property_rate_bounds_v533.png',dpi=220,bbox_inches='tight')
        plt.close(fig)
    except ImportError:print('[NOTE] matplotlib unavailable; CSVs produced')
    audit={'scope':'7 variants x 893 targets x 10 occurrences; no rows dropped or imputed',
           'rows':62510,'targets':893,'pdb_clusters':493,'unscorable_candidates':len(diagnostics),
           'source_formula':'Imported unchanged from v532; Eisenberg zero-denominator retained as undefined, no epsilon',
           'engine_sha256':m.file_hash(args.engine),
           'input_sha256':{s:m.file_hash(p) for s,p in [('strict',args.strict),('candidates',args.candidates),('sequences',args.sequences)]},
           'missingness_semantics':'Each unknown pass indicator is bounded 0..1. Joint3 is known false if any known component fails, even if another component unscorable. Upper is not estimated success.',
           'warning':'Historical implementation is not yet calibrated to AB-Gen Herceptin FvCSP reference 6.61; these are exploratory historical-style proxies.'}
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print('[DONE] all=',len(d),'unscorable=',len(diagnostics),'target_variant=',len(target),'out=',out,flush=True)
    print(summary.pivot(index='variant',columns='metric',values='rate_lower').round(4).to_string())
    print('[NOTE] If any upper>lower, report range, not point estimate. No missing values were assigned biological pass/fail.')

def diagnose(a):
    m=load_engine(a.engine)
    err=pd.read_csv(a.errors,dtype={k:str for k in m.KEY},low_memory=False).fillna('')
    if not set(m.KEY+['error'])<=set(err):raise SystemExit('[STOP] preflight errors missing keys/error column')
    strict=m.strict_ids(a.strict)
    seq=m.verify_candidates(m.read_csv(a.sequences),strict,'sequence table')
    err=err.merge(seq[m.KEY+SEQ],on=m.KEY,how='left',validate='one_to_one',indicator=True)
    if not err['_merge'].eq('both').all():raise SystemExit('[STOP] error IDs not in sequence table')
    rows=[]
    for r in err.to_dict('records'):
        rec={k:r[k] for k in m.KEY};rec['reported_error']=r['error']
        for nm,seg,par in [('H3','cdr_h3','vh_seq'),('L1','cdr_l1','vl_seq'),('L3','cdr_l3','vl_seq')]:
            try:
                c=m.clean_seq(r[seg],seg);full=m.clean_seq(r[par],par)
                num,den,v=hindex_details(c,m)
                rec.update({f'{nm}_seq':c,f'{nm}_length':len(c),f'{nm}_occurrences':full.count(c),
                            f'{nm}_numerator':num,f'{nm}_denominator':den,f'{nm}_value':v,
                            f'{nm}_zero_denom':abs(den)<1e-12})
            except Exception as ex: rec[f'{nm}_detail_error']=repr(ex)
        rows.append(rec)
    d=pd.DataFrame(rows);out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'Table_preflight_failure_details.csv',index=False)
    print('[ERROR TYPES]');print(err.error.value_counts().to_string())
    print('\n[VARIANT/TARGET]');print(err.groupby(['variant','sample_id']).size().to_string())
    print('\n[CDR DENOM COUNTS]')
    for nm in ['H3','L1','L3']:
        print(nm,'zero denominator=',int(d.get(nm+'_zero_denom',pd.Series(dtype=bool)).fillna(False).sum()),
              'motif absent=',int(d.get(nm+'_occurrences',pd.Series(dtype=int)).eq(0).sum()))
    print('\n[PER-CANDIDATE DETAILS]');print(d[[c for c in d if c in m.KEY+['reported_error','H3_length','L1_length','L3_length','H3_zero_denom','L1_zero_denom','L3_zero_denom','H3_occurrences','L1_occurrences','L3_occurrences']]].head(60).to_string(index=False))
    print('[SAVED]',out/'Table_preflight_failure_details.csv')

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='mode',required=True)
    d=sp.add_parser('diagnose');d.add_argument('--engine',required=True);d.add_argument('--errors',required=True);d.add_argument('--sequences',required=True);d.add_argument('--strict',required=True);d.add_argument('--outdir',required=True)
    a=sp.add_parser('bounded-score');a.add_argument('--engine',required=True);a.add_argument('--candidates',required=True);a.add_argument('--sequences',required=True);a.add_argument('--strict',required=True);a.add_argument('--outdir',required=True);a.add_argument('--bootstrap',type=int,default=2000);a.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.mode=='diagnose':diagnose(args)
    else:
        if args.bootstrap<100:raise SystemExit('[STOP] --bootstrap must be >= 100')
        run(args)
if __name__=='__main__':main()
