#!/usr/bin/env python3
"""Supplement to the frozen Rosetta workflow; never changes original inputs/caches."""
import argparse, json, os, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import workflow as w

ARMS=['AbWeave','DiffAb','dyMEAN']; KEY=['arm','sample_id','candidate_index']
POLICY=dict(version='rawqc_v1',scope='common mapped residues, reference-defined continuous segments; no minimization',
    intra_bond_A={'N_CA':[1.2,1.7],'CA_C':[1.2,1.8],'C_O':[1.0,1.5]}, peptide_CN_A=[1.0,2.0],
    nonadjacent_backbone_clash_A=2.0,packed_interface_clash_A=2.0, max_backbone_drift_A=.002,
    strict='successful score, interface present, finite dG/rigid dG/Sc/packstat, complete observed BB4, zero abnormal intraresidue bonds, zero short/long C-N in same reference segment, zero nonadjacent BB clashes, zero packed interface clashes; no energy or Fnat threshold',
    sensitivity='same as strict except allow packed interface clashes (still require zero nonadjacent backbone clashes)',
    fnat_thresholds=[0.1,0.25,0.5],bootstrap=5000,seed=2026,weight='equal targets, resample PDB IDs with replacement; conditional pairwise common eligible targets; full stage uses all 511 clusters as sampling universe',
    note='exploratory screening rules fixed after smoke, not validated physical validity criteria; no angle/torsion/full intramolecular side-chain validity assessment')

def need(x,msg): w.need(x,msg)
def write(p,x): w.write(p,x)
def csv(p,x): w.b.csvwrite(p,x)
def sha(p): return w.sha(p)
def unique(d,k): need(not d.duplicated(k).any(),f'duplicate {k}')
def load_ctx(root):
    mf=root/'B_manifest.csv'; prep=w.load(root/'B_prepare_PASS.json'); sm=w.load(root/'B_smoke/PASS.json'); p=sm['protocol']
    need(sha(mf)==prep['manifest_sha256']==sm['manifest_sha256']==p['manifest_sha256'],'manifest hash mismatch')
    need(sha(w.__file__)==p['script_sha256'],'original workflow differs from smoke')
    need(sha(root/'B_smoke/candidate_results.csv')==sm['score_sha256'],'smoke score hash mismatch')
    d=w.read(mf); unique(d,KEY);need(len(d)==28500 and d.sample_id.nunique()==950 and d.pdb_id.nunique()==511,'wrong full cohort')
    need(set(d.arm)==set(ARMS) and d.groupby(['sample_id','arm']).size().eq(10).all() and d.groupby('sample_id').arm.nunique().eq(3).all(),'wrong budget')
    need(d.groupby('sample_id').pdb_id.nunique().eq(1).all(),'cluster inconsistency')
    s=d[d.smoke.eq('1')];need(len(s)==300 and s.pdb_id.nunique()==10 and set(s.sample_id)==set(prep['smoke_targets']),'wrong smoke cohort')
    return d,p

def freeze(root,out):
    d,p=load_ctx(root); f=out/'frozen_policy.json'; z=dict(policy=POLICY, manifest_sha256=p['manifest_sha256'],protocol=p,analysis_script_sha256=sha(__file__))
    if f.exists():need(w.load(f)==z,'frozen policy differs; use new output version')
    else:write(f,z)
    print('[FROZEN]',f,sha(f),flush=True)

def check_policy(root,out):
    d,p=load_ctx(root); f=out/'frozen_policy.json'; need(f.is_file(),'run freeze first'); z=w.load(f);need(z==dict(policy=POLICY,manifest_sha256=p['manifest_sha256'],protocol=p,analysis_script_sha256=sha(__file__)),'policy or script changed');return d,p

def geometry(res):
    z={}; coords=[]; ids=[]; roles=[]; chains=[]; nums=[]
    for role in ['ab','ag']:
        rr=[(x,r) for x,r in res if x['role']==role]; vals={k:[] for k in POLICY['intra_bond_A']}; cn=[]; missing=0; prev=None
        for x,r in rr:
            a=r['atoms'];missing+=sum(k not in a for k in w.BB)
            for k in vals:
                i,j=k.split('_');
                if i in a and j in a: vals[k].append(float(np.linalg.norm(a[i]-a[j])))
            if prev is not None and prev[0]['chain']==x['chain'] and prev[0]['resseq']+1==x['resseq']:
                if 'C' in prev[1]['atoms'] and 'N' in a:cn.append(float(np.linalg.norm(prev[1]['atoms']['C']-a['N'])))
            prev=(x,r)
        z[role+'_missing_bb']=missing; z[role+'_n_residues']=len(rr); z[role+'_n_CN']=len(cn);z[role+'_CN_short']=sum(v<1. for v in cn);z[role+'_CN_long']=sum(v>2. for v in cn);z[role+'_CN_max_A']=max(cn,default=np.nan)
        for k,vs in vals.items():
            lo,hi=POLICY['intra_bond_A'][k];z[role+'_'+k+'_bad']=sum(v<lo or v>hi for v in vs)
    for i,(x,r) in enumerate(res):
        for an in w.BB:
            if an in r['atoms']: coords.append(r['atoms'][an]);ids.append(i);roles.append(x['role']);chains.append(x['chain']);nums.append(x['resseq'])
    coords=np.asarray(coords);need(np.isfinite(coords).all(),'nonfinite geometry');ids=np.asarray(ids);roles=np.asarray(roles);chains=np.asarray(chains);nums=np.asarray(nums)
    pairs=cKDTree(coords).query_pairs(2.,output_type='ndarray');i,j=pairs.T
    good=(ids[i]!=ids[j]) & ~((chains[i]==chains[j]) & (np.abs(nums[i]-nums[j])==1)) & (np.linalg.norm(coords[i]-coords[j],axis=1)<2.)
    i,j=i[good],j[good]
    z['bb_clash_ab_internal']=int(((roles[i]=='ab')&(roles[j]=='ab')).sum());z['bb_clash_ag_internal']=int(((roles[i]=='ag')&(roles[j]=='ag')).sum());z['bb_clash_cross']=int((roles[i]!=roles[j]).sum())
    return z

def geo_job(r):
    res=w.b_structure(r);return dict(**{k:r[k] for k in KEY},**geometry(res))

def native(root,out,workers):
    d,p=check_policy(root,out);need(sha(p['exe'])==p['exe_sha256'],'executable changed');need(not p['database'] or Path(p['database']).is_dir(),'database missing'); nd=out/'native10';nd.mkdir(exist_ok=True); rows=[];geos=[]
    for r in d[d.smoke.eq('1')].drop_duplicates('sample_id').to_dict('records'):
        need(sha(r['map_path'])==r['map_sha256'],'map changed');z=w.load(r['map_path']);ref=z['reference'];need(sha(ref)==z['reference_sha256'],'reference changed'); can=z['canonical']; m=[dict(pred_chain=x['ref_chain'],pred_resseq=str(x['ref_resseq']),pred_icode=x['ref_icode'],reference_chain=x['ref_chain'],reference_resseq=str(x['ref_resseq']),reference_icode=x['ref_icode']) for x in can]; f=nd/(r['sample_id']+'_map.json'); obj=dict(canonical=can,mapping={'Native':m},reference=ref,reference_sha256=sha(ref))
        if f.exists():need(w.load(f)==obj,'native map changed')
        else:write(f,obj)
        nr=dict(track='B',uid=r['sample_id']+'__native',sample_id=r['sample_id'],pdb_id=r['pdb_id'],candidate_index='0',arm='Native',source='common_reference',source_path=ref,source_sha256=sha(ref),map_path=str(f),map_sha256=sha(f));rows.append(nr);geos.append(geo_job(nr))
    csv(nd/'manifest.csv',rows);csv(nd/'geometry.csv',geos)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores=list(pool.map(w.one,[(r,nd/'scores',p['exe'],p['database'],p) for r in rows]))
    t=pd.DataFrame(scores);csv(nd/'candidate_results.csv',t);csv(nd/'failures.csv',t[t.status.ne('ok')]);print(t.to_string(index=False));need(len(t)==10 and t.status.eq('ok').all(),'native scoring failed; inspect native10/failures.csv');g=t.merge(pd.DataFrame(geos),on=KEY,validate='one_to_one');g=flags(g);csv(nd/'control_qc.csv',g);print(g[['sample_id','sep_dG_separated','rigid_dG_separated','predicted_peptide_breaks','clash_atom_pairs_lt2A','strict_pass','relaxed_pass']].to_string(index=False));write(nd/'RUN_COMPLETE.json',dict(rows=10,score_sha256=sha(nd/'candidate_results.csv'),policy_sha256=sha(out/'frozen_policy.json'),note='execution success only; inspect actual native energies and geometry'))

def flags(d):
    d=d.copy(); ok=d.status.eq('ok'); d['score_failed']=(~ok).astype(int); has=d.interface_present.eq(1)&ok; d['no_interface']=np.where(ok,(~has).astype(int),np.nan)
    d['missing_bb_flag']=((d.ab_missing_bb+d.ag_missing_bb)>0).astype(int)
    d['bad_intra_bond']=sum(d[r+'_'+k+'_bad'] for r in ['ab','ag'] for k in POLICY['intra_bond_A']).gt(0).astype(int)
    d['short_CN']=(d.ab_CN_short+d.ag_CN_short).gt(0).astype(int);d['long_CN']=(d.ab_CN_long+d.ag_CN_long).gt(0).astype(int)
    d['bb_clash']= (d.bb_clash_ab_internal+d.bb_clash_ag_internal+d.bb_clash_cross).gt(0).astype(int)
    d['packed_interface_clash']=np.where(ok,d.clash_atom_pairs_lt2A.gt(0).astype(int),np.nan)
    fin=np.isfinite(d[['sep_dG_separated','rigid_dG_separated','sep_sc_value','sep_packstat']].to_numpy(float)).all(1)
    relax=has&fin&d.backbone_max_delta_A.le(.002)&d[['missing_bb_flag','bad_intra_bond','short_CN','long_CN','bb_clash']].eq(0).all(1)
    d['relaxed_pass']=relax.astype(int);d['strict_pass']=(relax&d.packed_interface_clash.eq(0)).astype(int);d['strict_fail']=1-d.strict_pass
    d['unfavorable_dG']=np.where(has & np.isfinite(d.sep_dG_separated),d.sep_dG_separated.ge(0).astype(int),np.nan)
    d['no_interface_or_unfavorable_dG']=np.where(ok & (~has | np.isfinite(d.sep_dG_separated)),(~has | d.sep_dG_separated.ge(0)).astype(int),np.nan)
    if 'fullref_ca8_fnat' in d:
        d['zero_native_recovery']=d.fullref_ca8_fnat.eq(0).astype(int)
        for v in POLICY['fnat_thresholds']:d['fnat_lt_'+str(v)]=d.fullref_ca8_fnat.lt(v).astype(int)
    return d

CONDITIONAL={'sep_dG_separated','rigid_dG_separated','dg_per_100A2','sep_sc_value','sep_packstat','sep_delta_unsatHbonds','sep_hbonds_int'}
METRICS=['fullref_ca8_fnat','fullref_ca8_precision','fullref_ca8_contact_f1','ab_bb_rmsd_ag_aligned_A','irmsd_bb_A','interface_present','heavy5_contacts','clash_atom_pairs_lt2A','predicted_peptide_breaks','sep_dSASA_int','fa_rep','total_score']+sorted(CONDITIONAL)+[r+'_'+k for r in ['ab','ag'] for k in ['CN_short','CN_long','N_CA_bad','CA_C_bad','C_O_bad','missing_bb']]+['bb_clash_ab_internal','bb_clash_ag_internal','bb_clash_cross']
FAIL=['score_failed','no_interface','missing_bb_flag','bad_intra_bond','short_CN','long_CN','bb_clash','packed_interface_clash','unfavorable_dG','no_interface_or_unfavorable_dG','strict_fail','strict_pass','relaxed_pass','zero_native_recovery']+['fnat_lt_'+str(x) for x in POLICY['fnat_thresholds']]

def boot(v,clusters,weights):
    cl=v.dropna().groupby(level='pdb_id'); sums=cl.sum().reindex(clusters,fill_value=0).to_numpy(float);ns=cl.size().reindex(clusters,fill_value=0).to_numpy(float);den=weights@ns;good=den>0
    if not good.any():return np.nan,np.nan,0
    q=(weights@sums)[good]/den[good];lo,hi=np.quantile(q,[.025,.975]);return lo,hi,int(good.sum())

def stats(d,stage,out):
    clusters=sorted(d.pdb_id.unique()); rng=np.random.default_rng(POLICY['seed']);weights=rng.multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=POLICY['bootstrap']);rows=[];dist=[];coverage=[];target_tables=[]
    for subset in ['all','strict','relaxed']:
        keep=pd.Series(True,index=d.index) if subset=='all' else d[subset+'_pass'].eq(1)
        for arm in ARMS:
            g=d[d.arm.eq(arm)];e=g.loc[keep[g.index]];coverage.append(dict(subset=subset,arm=arm,total_candidates=len(g),retained_candidates=len(e),candidate_fraction=len(e)/len(g),total_targets=g.sample_id.nunique(),retained_targets=e.sample_id.nunique(),retained_clusters=e.pdb_id.nunique()))
        for metric in METRICS+(FAIL if subset=='all' else []):
            if metric not in d:continue
            x=d[['arm','sample_id','pdb_id',metric]].copy();x[metric]=pd.to_numeric(x[metric],errors='raise').astype(float);x.loc[~keep,metric]=np.nan
            if metric in CONDITIONAL:x.loc[~d.status.eq('ok')|~d.interface_present.eq(1),metric]=np.nan
            x.loc[~np.isfinite(x[metric]),metric]=np.nan
            g=x.groupby(['sample_id','pdb_id','arm'])[metric].agg(['mean','count']).reset_index();g['metric']=metric;g['subset']=subset;target_tables.append(g);v=g.pivot(index=['sample_id','pdb_id'],columns='arm',values='mean');n=g.pivot(index=['sample_id','pdb_id'],columns='arm',values='count')
            for arm in ARMS:
                a=x.loc[x.arm.eq(arm),metric].dropna();dist.append(dict(subset=subset,metric=metric,arm=arm,n_candidates=len(a),candidate_mean=a.mean(),median=a.median(),q25=a.quantile(.25),q75=a.quantile(.75),p95=a.quantile(.95),minimum=a.min(),maximum=a.max()))
            for a,b in [(a,None) for a in ARMS]+[('AbWeave',a) for a in ARMS[1:]]:
                u=v[a] if b is None else v[a]-v[b];u=u.dropna();lo,hi,nb=boot(u,clusters,weights);rows.append(dict(subset=subset,metric=metric,contrast=a if b is None else a+'_minus_'+b,mean=u.mean(),ci95_low=lo,ci95_high=hi,n_targets=len(u),n_pdb_clusters=u.index.get_level_values('pdb_id').nunique(),bootstrap_universe_clusters=len(clusters),valid_bootstrap_draws=nb,eligible_candidates_first=int(n.loc[u.index,a].sum()),eligible_candidates_second=int(n.loc[u.index,b].sum()) if b else np.nan))
    csv(out/'cluster_statistics.csv',rows);csv(out/'candidate_distributions.csv',dist);csv(out/'subset_coverage.csv',coverage);csv(out/'target_means.csv',pd.concat(target_tables,ignore_index=True));s=[]
    for arm,g in d.groupby('arm'):
        for m in FAIL:
            if m not in g:continue
            t=g.groupby('sample_id')[m];c=t.count();known=t.sum();all10=(c.eq(10)&known.eq(10));unknown=(known.eq(c)&c.lt(10));s.append(dict(arm=arm,metric=m,total_candidates=len(g),known_candidates=int(g[m].notna().sum()),positive_candidates=int(g[m].sum()),positive_fraction_known=g[m].mean(),positive_fraction_all_lower_bound=g[m].sum()/len(g),total_targets=len(c),targets_all10_positive=int(all10.sum()),targets_all10_unknown=int(unknown.sum()),targets_all10_positive_fraction=all10.mean()))
    csv(out/'failure_rates.csv',s)
    print(pd.DataFrame(coverage).to_string(index=False));print(pd.DataFrame(s).to_string(index=False))

def analyze(root,out,stage,workers,b1):
    d,p=check_policy(root,out); d=d[d.smoke.eq('1')].copy() if stage=='smoke' else d; src=root/('B_'+stage); f=src/'candidate_results.csv';need(f.is_file(),'score table not ready');need(w.load(src/'protocol.json')==p,'score protocol mismatch'); score=w.read(f);unique(score,KEY);need(set(map(tuple,score[KEY].values))==set(map(tuple,d[KEY].values)),'score cohort mismatch')
    if (src/'PASS.json').exists():need(w.load(src/'PASS.json')['score_sha256']==sha(f),'score hash mismatch')
    else:print('[WARN] No score PASS; retaining explicit failed rows as technical failures',flush=True)
    need(score.status.isin(['ok','error']).all(),'unknown status'); identity=score[KEY+['uid','pdb_id']].merge(d[KEY+['uid','pdb_id']],on=KEY,validate='one_to_one');need(identity.uid_x.eq(identity.uid_y).all() and identity.pdb_id_x.eq(identity.pdb_id_y).all(),'score identity or cluster mismatch');out=out/stage;out.mkdir(exist_ok=True);gfile=out/'raw_geometry.csv';gstamp=out/'geometry_provenance.json';signature=dict(manifest_sha256=p['manifest_sha256'],policy_sha256=sha(out.parent/'frozen_policy.json'),stage=stage)
    if gfile.exists() and gstamp.exists():
        z=w.load(gstamp);need(z==dict(**signature,sha256=sha(gfile)),'stale geometry cache');geo=w.read(gfile)
    else:
        rr=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,g in enumerate(pool.map(geo_job,d.to_dict('records'),chunksize=10),1):
                rr.append(g)
                if i%500==0:print('[GEOMETRY]',i,'/',len(d),flush=True)
        geo=pd.DataFrame(rr);csv(gfile,geo);write(gstamp,dict(**signature,sha256=sha(gfile)))
    unique(geo,KEY);need(set(map(tuple,geo[KEY].values))==set(map(tuple,d[KEY].values)),'geometry cohort mismatch');t=score.merge(geo,on=KEY,validate='one_to_one');q=w.read(b1); marker=w.load(b1.parent/'PASS.json');need(marker['table_sha256']==sha(b1) and marker['protocol']['manifest_sha256']==w.load(root/'B_prepare_PASS.json')['original_manifest_sha256'],'B1 score or original manifest hash mismatch');need(len(q)==28500 and q.sample_id.nunique()==950,'B1 cohort mismatch');q=q.rename(columns={'model':'arm'});unique(q,KEY);bm=[x for x in METRICS if x.startswith('fullref_') or x in ['ab_bb_rmsd_ag_aligned_A','irmsd_bb_A']];need(q.status.eq('ok').all(),'B1 failed rows'); check=d[KEY+['candidate_id','pdb_id']].merge(q[KEY+['candidate_id','pdb_id']],on=KEY,validate='one_to_one');need(len(check)==len(d) and check.candidate_id_x.eq(check.candidate_id_y).all() and check.pdb_id_x.eq(check.pdb_id_y).all(),'B1 candidate or cluster mismatch');t=t.merge(q[KEY+bm],on=KEY,how='left',validate='one_to_one');need(t[bm].ne('').all().all() and t[bm].notna().all().all(),'B1 join failed')
    for c in t.columns:
        if c in set(METRICS+['backbone_max_delta_A']) or c in set(geo.columns)-set(KEY):t[c]=pd.to_numeric(t[c],errors='raise')
    need(np.isfinite(t[bm].to_numpy(float)).all(),'nonfinite B1');ok=t.status.eq('ok');need(t.loc[ok,'predicted_peptide_breaks'].eq((t.ab_CN_long+t.ag_CN_long)[ok]).all(),'raw geometry peptide breaks differ from scorer');t=flags(t);csv(out/'candidate_flags.csv',t);stats(t,stage,out);write(out/'ANALYSIS_COMPLETE.json',dict(rows=len(t),targets=t.sample_id.nunique(),clusters=t.pdb_id.nunique(),technical_failures=int(t.score_failed.sum()),score_sha256=sha(f),policy_sha256=signature['policy_sha256'],b1_sha256=sha(b1)));print('[DONE]',out)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('command',choices=['freeze','native','analyze']);a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--stage',choices=['smoke','full'],default='smoke');a.add_argument('--workers',type=int,default=4);a.add_argument('--b1',type=Path);x=a.parse_args();need(x.workers>0,'invalid workers');need(x.out.resolve()!=x.root.resolve() and x.root.resolve() in x.out.resolve().parents,'use dedicated output under ROUT');x.out.mkdir(parents=True,exist_ok=True)
    if x.command=='freeze':freeze(x.root,x.out)
    elif x.command=='native':native(x.root,x.out,x.workers)
    else:need(x.b1 is not None,'--b1 required');analyze(x.root,x.out,x.stage,x.workers,x.b1)
if __name__=='__main__':main()
