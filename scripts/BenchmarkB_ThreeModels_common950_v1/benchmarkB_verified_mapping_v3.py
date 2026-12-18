#!/usr/bin/env python3
"""Independent v3: full-reference CA8 recovery + common observed backbone RMSD.
Requires the unchanged v1 benchmark_b.py and v2 runner alongside this script.
Validates v2 signatures against CURRENT inputs; no alteration to v2 or PDB files.
"""
import argparse, hashlib, json, os
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
import benchmark_b as b
import benchmarkB_verified_mapping_v2 as v2
from benchmarkB_verified_mapping_v2 import bridge_path, antigen_map, natural_terminal_map
CORE={'N','CA','C'}

def fmtkeys(keys):
    return ';'.join(f'{c}:{k[0]}{k[1]}' for c,k in sorted(keys))

def track(p,m,missing,sources,path):
    for k,v in m.items():
        c,j=k; atoms=p[c][j]['atoms'];b.need(CORE<=set(atoms),f'missing N/CA/C at {path} {k}')
        if 'O' not in atoms:
            missing.setdefault(v,True);sources.append(f'{path} {c}:{j[0]}{j[1]}')

def observed_bb(p,keep,drop=()):
    out=OrderedDict()
    for c,rs in p.items():
        for k,r in rs.items():
            if (c,k) not in keep:continue
            b.need(CORE<=set(r['atoms']),f'missing N/CA/C at {c}:{k}')
            out.setdefault(c,OrderedDict())[k]={'name':r['name'],'atoms':{a:r['atoms'][a] for a in b.BB if a in r['atoms'] and not (a=='O' and (c,k) in drop)}}
    return out

def paired_coords(p,q,m,keys):
    x=[];y=[]
    for c,k in keys:
        e,j=m[c,k];a=p[c][k]['atoms'];z=q[e][j]['atoms'];b.need(CORE<=set(a) and CORE<=set(z),f'missing N/CA/C at {(c,k)} -> {(e,j)}')
        for n in b.BB:
            if n in a and n in z:x.append(a[n]);y.append(z[n])
    return np.array(x),np.array(y)

def refmap_observed(r,q,anchor,ref):
    h,ag=b.roles(r,'reference');ah,aag=b.roles(anchor,'reference');b.chaincheck(q,h+ag);b.chaincheck(ref,ah+aag);m={}
    for c,d in list(zip(h,ah))+list(b.match_ag(q,ag,ref,aag).items()):
        pairs,_=b.resmap(q,c,ref,d,'reference');m.update({(c,x):(d,y) for x,y in pairs})
    a,z=paired_coords(q,ref,m,list(m));R,T=b.fit(a,z);err=float(np.linalg.norm(a@R+T-z,axis=1).max());b.need(err<=.05,f'reference backbone differs across models: {err} A');return m,err

def score_observed(r,p,ref,m):
    ph,pa=b.roles(r,'pred');ab=b.make_keys(p,ph);ag=b.make_keys(p,pa);rab=[m[k] for k in ab];rag=[m[k] for k in ag]
    for c,k in ab+ag:
        e,j=m[c,k];b.need(set(p[c][k]['atoms'])==set(ref[e][j]['atoms']),'common atom mask differs')
    rc,_=b.contacts(ref,rab,rag,8.,{'CA'});pc,_=b.mapped_contacts(p,ab,ag,m,8.,{'CA'});f,pr,f1=b.values(pc,rc)
    a,z=paired_coords(p,ref,m,ag);R,T=b.fit(a,z);a,z=paired_coords(p,ref,m,ab);ar=b.rms(a@R+T,z)
    rc10,_=b.contacts(ref,rab,rag,10.);iface={k for pair in rc10 for k in pair};keys=[k for k in ab+ag if m[k] in iface];a,z=paired_coords(p,ref,m,keys);R,T=b.fit(a,z)
    return dict(ca8_fnat=f,ca8_precision=pr,ca8_contact_f1=f1,ca8_pred_contacts=len(pc),ab_bb_rmsd_ag_aligned_A=ar,irmsd_bb_A=b.rms(a@R+T,z))

def diffab_map_observed(r,p,q,source,cap,tol):
    ph,pa=b.roles(r,'pred');qh,qa=b.roles(r,'reference')
    b.chaincheck(source,ph+pa);b.chaincheck(p,ph+pa);b.chaincheck(q,qh+qa)
    # Candidate and inference-native template must have identical residue IDs and order.
    for c in ph+pa:
        b.need(list(p[c])==list(source[c]),f'DiffAb candidate differs from its own run template residue keys: chain {c}; no positional fallback')
    for c,col in zip(ph,['heavy_seq','light_seq']):
        if r.get(col,''):b.need(b.seq(p[c])==r[col].strip(),f'{col} differs from manifest')
    for c in pa:b.need(b.seq(p[c])==b.seq(source[c]),f'DiffAb antigen sequence differs from source chain {c}')
    m={}
    for c,e in zip(ph,qh):
        pairs=natural_terminal_map(source[c],q[e],cap)
        m.update({(c,k):(e,j) for k,j in pairs})
    m.update(antigen_map(r,p,q))
    # Check source natural structure against common reference by one rigid fit over all mapped backbone atoms.
    ks=list(m);a,z=paired_coords(source,q,m,ks);R,T=b.fit(a,z)
    dev=float(np.linalg.norm(a@R+T-z,axis=1).max())
    b.need(dev<=tol,f'DiffAb source/reference geometry discrepancy: {dev:.6g} A > {tol} A')
    return m,dev


def worker(job):
    sid,rows,opts=job;cache={};out=[];maps={};seen={};sources={};phase='anchor';current=''
    def get(path):
        path=str(path)
        if path not in cache:cache[path]=b.readpdb(path)
        return cache[path]
    try:
        anchor=next(r for r in rows if r['model']=='AbWeave');rawref=get(anchor['reference_pdb']);ah,ag=b.roles(anchor,'reference');b.chaincheck(rawref,ah+ag)
        abkeys=set(b.make_keys(rawref,ah));agkeys=set(b.make_keys(rawref,ag));allkeys=abkeys|agkeys
        ref=observed_bb(rawref,allkeys);fullcontacts,_=b.contacts(ref,b.make_keys(ref,ah),b.make_keys(ref,ag),8.,{'CA'})
        b.need(bool(fullcontacts),'no native CA8 contacts')
        common=set(allkeys);records=[]; oxygen_missing={}; missing_sources=[]
        track(rawref, {k:k for k in allkeys}, oxygen_missing, missing_sources, "anchor")
        for r in rows:
            phase='candidate mapping';current=r['candidate_id'];p=get(r['native_pdb']);q=get(r['reference_pdb']);ph,pa=b.roles(r,'pred');qh,qa=b.roles(r,'reference')
            b.chaincheck(p,ph+pa);b.chaincheck(q,qh+qa);rm,err=refmap_observed(r,q,anchor,rawref);track(q,rm,oxygen_missing,missing_sources,str(r["reference_pdb"]))
            o={k:r[k] for k in b.KEY+['candidate_id','native_pdb','reference_pdb']};o.update(pdb_id=sid.split('_')[1],status='ok',error='',ref_backbone_max_aligned_A=err)
            o.update(b.audit_one(r,p,q,None,'not_verified'))
            if r['model']=='DiffAb':
                sp=bridge_path(r);b.need(sp.is_file(),f'missing exact DiffAb run reference: {sp}')
                b.need(sp.resolve()!=Path(r['reference_pdb']).resolve(),'bridge is common reference rather than DiffAb run-native template')
                local,dev=diffab_map_observed(r,p,q,get(sp),opts['cap'],opts['tol']);track(get(sp),{k:rm[v] for k,v in local.items()},oxygen_missing,missing_sources,str(sp));o.update(mapping_method='diffab_source_ids_natural_terminal_verified',diffab_run_reference_pdb=str(sp),diffab_bridge_max_aligned_A=dev);sources[str(sp)]=b.sha(sp) if str(sp) not in sources else sources[str(sp)]
            else:
                local,method=b.map_candidate(r,p,q,False);o.update(mapping_method=method)
            m={k:rm[v] for k,v in local.items()};b.need(len(m)==len(set(m.values())) and set(m.values())<=allkeys,'invalid canonical mapping')
            b.need({m[k] for k in b.make_keys(p,pa)}==agkeys,'incomplete antigen coverage')
            b.need(set(m)==set(b.make_keys(p,ph+pa)),'incomplete candidate map')
            track(p,m,oxygen_missing,missing_sources,str(r['native_pdb']))
            if r['model']!='DiffAb':b.need(set(m.values())==allkeys,'non-DiffAb antibody coverage differs')
            fingerprint=tuple(sorted(m.items()));model=r['model']
            if model in seen:b.need(seen[model]==fingerprint,'within-target mapping varies between candidate occurrences')
            else:
                seen[model]=fingerprint
                maps[model]=[dict(pred_chain=c,pred_resseq=k[0],pred_icode=k[1],reference_chain=e,reference_resseq=j[0],reference_icode=j[1]) for (c,k),(e,j) in m.items()]
            common &= set(m.values());records.append((r,p,m,o))
        phase='common coverage';current='';b.need(agkeys<=common,'antigen coverage changed')
        removed=abkeys-common;rmcontact={x for x in fullcontacts if x[0] in removed}
        # Never silently hide an omitted native contact. Stop for explicit protocol review.
        # Keep full-reference contacts and report the removed contact count explicitly.
        coverage=dict(sample_id=sid,pdb_id=sid.split('_')[1],n_reference_ab=len(abkeys),n_common_ab=len(abkeys&common),n_removed_ab=len(removed),ab_coverage_fraction=len(abkeys&common)/len(abkeys),n_reference_ag=len(agkeys),removed_reference_residues=';'.join(f'{c}:{k[0]}{k[1]}' for c,k in sorted(removed)),removed_native_ca8_contact_pairs=len(rmcontact),n_full_reference_ca8_contacts=len(fullcontacts))
        drop=set(oxygen_missing)&common
        cref=observed_bb(ref,common,drop)
        coverage.update(n_common_O_excluded=len(drop),n_common_bb_atoms=4*len(common)-len(drop),excluded_O_reference_residues=fmtkeys(drop),missing_O_sources=sorted(set(missing_sources)),removed_native_ca8_contact_pairs=len(rmcontact))
        for r,p,m,o in records:
            phase='common scoring';current=r['candidate_id'];ph,pa=b.roles(r,'pred');keep={k for k,v in m.items() if v in common};cm={k:m[k] for k in keep};pbb=observed_bb(p,keep,{k for k in keep if m[k] in drop})
            o.update(n_common_ab=coverage['n_common_ab'],n_reference_ab=len(abkeys),n_removed_ab=len(removed),ab_coverage_fraction=coverage['ab_coverage_fraction'],n_pred_ab_mapped=len(set(m.values())&abkeys),removed_reference_residues=coverage['removed_reference_residues'])
            if opts['score']:
                o.update(score_observed(r,pbb,cref,cm));o.update(n_common_O_excluded=len(drop),n_common_bb_atoms=coverage['n_common_bb_atoms'])
                # Secondary full-reference CA8 comparison: missing residues do not disappear from reference denominator.
                pc,_=b.mapped_contacts(p,b.make_keys(p,ph),b.make_keys(p,pa),m,8.,{'CA'});f,pr,f1=b.values(pc,fullcontacts);o.update(fullref_ca8_fnat=f,fullref_ca8_precision=pr,fullref_ca8_contact_f1=f1)
            out.append(o)
        return dict(rows=out,coverage=coverage,mapping=maps,bridge_sha256=sources)
    except Exception as e:
        return dict(rows=[dict(**{k:r[k] for k in b.KEY+['candidate_id','native_pdb','reference_pdb']},pdb_id=sid.split('_')[1],status='error',error=f'{phase} [{current}]: {type(e).__name__}: {e}') for r in rows],coverage=None,mapping={},bridge_sha256=sources)


def report(a):
    p=Path(a.scores);marker=p.parent/'PASS.json';b.need(marker.is_file(),'scoring PASS.json absent');z=json.loads(marker.read_text());b.need(z['table_sha256']==b.sha(p),'score table changed');d=pd.read_csv(p,dtype={'pdb_id':str,'sample_id':str});b.need(set(d.model)==set(b.MODELS) and len(d)==30*a.expected_targets and d.status.eq('ok').all(),'incomplete score table');b.need(d.groupby(['model','sample_id']).size().eq(10).all() and d.groupby('sample_id').model.nunique().eq(3).all() and d.sample_id.nunique()==a.expected_targets and not d.duplicated(b.KEY).any(),'invalid paired cohort');b.need(d.groupby('sample_id').pdb_id.nunique().eq(1).all(),'PDB ID mismatch')
    metrics=[m for m in ['fullref_ca8_fnat','fullref_ca8_precision','fullref_ca8_contact_f1','ca8_fnat','ca8_precision','ca8_contact_f1','ab_bb_rmsd_ag_aligned_A','irmsd_bb_A','all_cdr_bb_rmsd_framework_aligned_A','hcdr3_bb_rmsd_framework_aligned_A','fnat_heavy5','contact_precision_heavy5','contact_f1_heavy5','epitope_f1_heavy5','clash_atom_pairs_lt2A','dockq_ab_ag','pred_contacts_heavy5'] if m in d];b.need(metrics,'no metrics');b.need(np.isfinite(d[metrics].to_numpy()).all(),'nonfinite metric');t=d.groupby(['model','sample_id','pdb_id'],as_index=False)[metrics].mean();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);b.need(not (out/'PASS.json').exists(),'report exists')
    clusters=sorted(t.pdb_id.unique());rng=np.random.default_rng(a.seed);draws=rng.integers(0,len(clusters),size=(a.bootstrap,len(clusters)));rows=[]
    def ci(x):
        g=x.groupby(level='pdb_id');s=g.sum().reindex(clusters).to_numpy();n=g.size().reindex(clusters).to_numpy();v=s[draws].sum(axis=1)/n[draws].sum(axis=1);return float(x.mean()),*map(float,np.quantile(v,[.025,.975]))
    for m in metrics:
        w=t.pivot(index=['sample_id','pdb_id'],columns='model',values=m);b.need(len(w)==a.expected_targets and not w.isna().any().any(),'incomplete target pairs')
        for label,x in [(model,w[model]) for model in b.MODELS]+[(f'AbWeave_minus_{model}',w.AbWeave-w[model]) for model in b.MODELS[1:]]:
            mean,lo,hi=ci(x);rows.append(dict(metric=m,contrast=label,mean=mean,ci95_low=lo,ci95_high=hi,n_targets=len(w),n_pdb_clusters=len(clusters),fraction_abweave_better=(float((x<0).mean()) if m.endswith('_A') or m=='clash_atom_pairs_lt2A' else float((x>0).mean())) if label.startswith('AbWeave_minus_') and m!='pred_contacts_heavy5' else np.nan, fraction_equal=float((x==0).mean()) if label.startswith('AbWeave_minus_') else np.nan))
    b.csvwrite(out/'target_means.csv',t);b.csvwrite(out/'paired_statistics.csv',rows)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    stats=pd.DataFrame(rows);fig,axes=plt.subplots(len(metrics),1,figsize=(7,1.5*len(metrics)),squeeze=False,layout='constrained')
    for ax,m in zip(axes[:,0],metrics):
        q=stats[(stats.metric==m)&stats.contrast.isin(b.MODELS)].set_index('contrast').loc[b.MODELS];y=np.arange(3);ax.errorbar(q['mean'],y,xerr=np.maximum(0,np.vstack([q['mean']-q.ci95_low,q.ci95_high-q['mean']])),fmt='o',color='#0072B2',capsize=2);ax.set_yticks(y,b.MODELS);ax.invert_yaxis();ax.set_xlabel(m,fontweight='bold')
    for fmt in ['pdf','svg','png']:fig.savefig(out/f'BenchmarkB_model_means.{fmt}',dpi=300);plt.close(fig) if fmt=='png' else None
    b.atomwrite(out/'PASS.json',{'targets':a.expected_targets,'clusters':len(clusters),'rows':len(d),'bootstrap':a.bootstrap,'seed':a.seed,'score_sha256':b.sha(p)});print(stats.to_string(index=False));print('[PASS] report',out)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--old-native',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--expected-targets',type=int,default=950);a=p.parse_args()
    d=b.validate_manifest(a.manifest,a.expected_targets);ids=sorted(d.sample_id.unique());old=Path(a.old_native).resolve();out=Path(a.out).resolve();b.need(old!=out and old not in out.parents,'use new output outside v2 native');b.need(not (out/'PASS.json').exists(),'v3 already complete');out.mkdir(parents=True,exist_ok=True)
    opts=dict(cap=3,tol=.05,score=True);proto=dict(manifest_sha256=b.sha(a.manifest),runner_sha256=b.sha(v2.__file__),dependency_sha256=b.sha(b.__file__),opts=opts,selected_ids=ids)
    oldtab=pd.read_csv(old/'candidate_results.csv',dtype=str,keep_default_na=False);b.need(len(oldtab)==len(d) and not oldtab.duplicated(b.KEY).any(),'old budget invalid');b.need(set(map(tuple,oldtab[b.KEY].values))==set(map(tuple,d[b.KEY].values)),'old cohort differs');good=set(oldtab.loc[oldtab.status.eq('ok'),'sample_id']);bad=set(oldtab.loc[oldtab.status.ne('ok'),'sample_id']);b.need(not good&bad and good|bad==set(ids),'mixed old target status');b.need(set(f.stem for f in (old/'shards').glob('*.json'))==good,'old shard set differs')
    if a.expected_targets==950:b.need(len(good)==947 and bad=={'pdb_00004nzr_H_L','pdb_00004yqx_N_O','pdb_00008dki_A_B'},'unexpected old failure cohort')
    results=[];jobs=[];audit=[]
    for sid,g in d.groupby('sample_id',sort=True):
        rows=g.to_dict('records');paths={r[k] for r in rows for k in ['native_pdb','reference_pdb','antigen_mapping_csv'] if r.get(k)};paths.update(str(bridge_path(r)) for r in rows if r['model']=='DiffAb');hashes={f:b.sha(f) if Path(f).is_file() else 'MISSING' for f in sorted(paths)};sig=hashlib.sha256(json.dumps([proto,hashes],sort_keys=True).encode()).hexdigest()
        f=old/'shards'/(sid+'.json')
        if sid in good:
            z=json.loads(f.read_text());b.need(z['signature']==sig,f'stale v2 shard {sid}; do not bypass hashes');v=z['data'];rr=v['rows'];c=v['coverage'];b.need(len(rr)==30 and all(x['status']=='ok' for x in rr) and set(tuple(x[k] for k in b.KEY) for x in rr)==set(tuple(x[k] for k in b.KEY) for x in rows),'invalid old shard');b.need(c['removed_native_ca8_contact_pairs']==0,'unexpected cached contact exclusion');b.need(all(x['pred_ab_missing_bb_atoms']==x['pred_ag_missing_bb_atoms']==x['ref_ab_missing_bb_atoms']==x['ref_ag_missing_bb_atoms']==0 for x in rr),'old shard atom coverage not complete');c.update(n_common_O_excluded=0,n_common_bb_atoms=4*(c['n_common_ab']+c['n_reference_ag']),excluded_O_reference_residues='',missing_O_sources=[])
            for x in rr:x.update(n_common_O_excluded=0,n_common_bb_atoms=c['n_common_bb_atoms'],result_source='v2_verified_cache')
            results.append(v);audit.append(dict(sample_id=sid,source='v2_verified_cache',v2_signature=sig,shard_sha256=b.sha(f)))
        else:jobs.append((sid,rows,opts));audit.append(dict(sample_id=sid,source='v3_repaired',v2_signature=sig,shard_sha256=''))
    print(f'[CACHE VERIFIED] {len(results)} targets; repair {len(jobs)}',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for job,z in zip(jobs,pool.map(worker,jobs)):
            for x in z['rows']:x['result_source']='v3_repaired'
            results.append(z);print('[REPAIR]',job[0],sum(x['status']!='ok' for x in z['rows']),flush=True)
            b.atomwrite(out/'repair_shards'/(job[0]+'.json'),z)
    tab=pd.DataFrame([x for z in results for x in z['rows']]).sort_values(b.KEY);b.need(len(tab)==len(d) and not tab.duplicated(b.KEY).any(),'v3 budget invalid');b.csvwrite(out/'candidate_results.csv',tab);b.csvwrite(out/'failures.csv',tab[tab.status.ne('ok')]);b.csvwrite(out/'target_coverage.csv',[z['coverage'] for z in results if z['coverage'] is not None]);b.csvwrite(out/'cache_audit.csv',audit)
    b.need(tab.status.eq('ok').all(),f'{tab.status.ne("ok").sum()} failed rows; inspect failures.csv');metrics=['fullref_ca8_fnat','fullref_ca8_precision','fullref_ca8_contact_f1','ca8_fnat','ca8_precision','ca8_contact_f1','ab_bb_rmsd_ag_aligned_A','irmsd_bb_A'];b.need(np.isfinite(tab[metrics].to_numpy(float)).all(),'nonfinite scores');b.atomwrite(out/'PASS.json',dict(rows=len(tab),targets=len(ids),clusters=tab.pdb_id.nunique(),v2_cache_targets=len(good),v3_repaired_targets=len(bad),protocol=proto,v3_runner_sha256=b.sha(__file__),primary_contacts='fullref_ca8',rmsd='common observed N/CA/C/O, O may be omitted for all models at affected mapped residues',table_sha256=b.sha(out/'candidate_results.csv'),coverage_sha256=b.sha(out/'target_coverage.csv')))
    report(SimpleNamespace(scores=str(out/'candidate_results.csv'),out=str(out/'report'),expected_targets=a.expected_targets,bootstrap=5000,seed=2026))
    print('[PASS] v3 complete',out,flush=True)
if __name__=='__main__':main()
