#!/usr/bin/env python3
"""Verified DiffAb template -> common-reference mapping; common-coverage backbone evaluation only.
Place alongside benchmark_b.py (v1). Never modifies input PDBs. No heavy-atom claims.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import benchmark_b as b


def bridge_path(r):
    if r.get('diffab_run_reference_pdb','').strip():
        return Path(r['diffab_run_reference_pdb'])
    p=Path(r['native_pdb'])
    return p.parent.parent/'reference.pdb'


def natural_terminal_map(src, ref, cap):
    x,y=b.seq(src),b.seq(ref)
    # Only a unique contiguous substring, with limited terminal truncation, is accepted.
    starts=[i for i in range(len(y)-len(x)+1) if y[i:i+len(x)]==x]
    b.need(len(starts)==1, f'original natural sequence not a unique contiguous match (length {len(x)}/{len(y)}, hits {starts})')
    i=starts[0];j=len(y)-i-len(x)
    b.need(i+j<=cap, f'terminal truncation exceeds predeclared cap: N={i}, C={j}, cap={cap}')
    return list(zip(src,list(ref)[i:i+len(x)]))


def antigen_map(r,p,q):
    ph,pa=b.roles(r,'pred');qh,qa=b.roles(r,'reference')
    path=r.get('antigen_mapping_csv','').strip();m={}
    if path:
        cols=['pred_chain','pred_resseq','pred_icode','reference_chain','reference_resseq','reference_icode']
        d=pd.read_csv(path,dtype=str,keep_default_na=False)
        b.need(set(cols)<=set(d),f'unsupported antigen mapping schema {path}: {list(d)}')
        for c,x,i,e,y,j in d[cols].itertuples(index=False,name=None):
            c,x,i,e,y,j=map(str.strip,(c,x,i,e,y,j));k=(c,(x,i));v=(e,(y,j));b.need(k not in m,'duplicate antigen map');m[k]=v
    else:
        for c,e in b.match_ag(p,pa,q,qa).items():
            pairs,_=b.resmap(p,c,q,e,'antigen');m.update({(c,x):(e,y) for x,y in pairs})
    b.need(set(m)==set(b.make_keys(p,pa)) and set(m.values())==set(b.make_keys(q,qa)) and len(set(m.values()))==len(m),'antigen map not complete bijection')
    b.need(all(p[c][k]['name']==q[e][j]['name'] for (c,k),(e,j) in m.items()),'antigen map sequence mismatch')
    return m


def diffab_map(r,p,q,source,cap,tol):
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
    ks=list(m);a=b.bbcoords(source,ks);z=b.bbcoords(q,[m[k] for k in ks]);R,T=b.fit(a,z)
    dev=float(np.linalg.norm(a@R+T-z,axis=1).max())
    b.need(dev<=tol,f'DiffAb source/reference geometry discrepancy: {dev:.6g} A > {tol} A')
    return m,dev


def bb_only(p,keep=None):
    return OrderedDict((c,OrderedDict((k,{'name':r['name'],'atoms':{a:r['atoms'][a] for a in b.BB}}) for k,r in rs.items() if keep is None or (c,k) in keep)) for c,rs in p.items() if keep is None or any((c,k) in keep for k in rs))


def worker(job):
    sid,rows,opts=job;cache={};out=[];maps={};seen={};sources={};phase='anchor';current=''
    def get(path):
        path=str(path)
        if path not in cache:cache[path]=b.readpdb(path)
        return cache[path]
    try:
        anchor=next(r for r in rows if r['model']=='AbWeave');rawref=get(anchor['reference_pdb']);ah,ag=b.roles(anchor,'reference');b.chaincheck(rawref,ah+ag)
        abkeys=set(b.make_keys(rawref,ah));agkeys=set(b.make_keys(rawref,ag));allkeys=abkeys|agkeys
        ref=bb_only(rawref,allkeys);fullcontacts,_=b.contacts(ref,b.make_keys(ref,ah),b.make_keys(ref,ag),8.,{'CA'})
        b.need(bool(fullcontacts),'no native CA8 contacts')
        common=set(allkeys);records=[]
        for r in rows:
            phase='candidate mapping';current=r['candidate_id'];p=get(r['native_pdb']);q=get(r['reference_pdb']);ph,pa=b.roles(r,'pred');qh,qa=b.roles(r,'reference')
            b.chaincheck(p,ph+pa);b.chaincheck(q,qh+qa);rm,err=b.refmap(r,q,anchor,rawref)
            o={k:r[k] for k in b.KEY+['candidate_id','native_pdb','reference_pdb']};o.update(pdb_id=sid.split('_')[1],status='ok',error='',ref_backbone_max_aligned_A=err)
            o.update(b.audit_one(r,p,q,None,'not_verified'))
            if r['model']=='DiffAb':
                sp=bridge_path(r);b.need(sp.is_file(),f'missing exact DiffAb run reference: {sp}')
                b.need(sp.resolve()!=Path(r['reference_pdb']).resolve(),'bridge is common reference rather than DiffAb run-native template')
                local,dev=diffab_map(r,p,q,get(sp),opts['cap'],opts['tol']);o.update(mapping_method='diffab_source_ids_natural_terminal_verified',diffab_run_reference_pdb=str(sp),diffab_bridge_max_aligned_A=dev);sources[str(sp)]=b.sha(sp) if str(sp) not in sources else sources[str(sp)]
            else:
                local,method=b.map_candidate(r,p,q,False);o.update(mapping_method=method)
            m={k:rm[v] for k,v in local.items()};b.need(len(m)==len(set(m.values())) and set(m.values())<=allkeys,'invalid canonical mapping')
            b.need({m[k] for k in b.make_keys(p,pa)}==agkeys,'incomplete antigen coverage')
            b.need(set(m)==set(b.make_keys(p,ph+pa)),'incomplete candidate map')
            b.need(all(set(b.BB)<=set(p[c][k]['atoms']) for c,k in m),'missing predicted backbone atom')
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
        b.need(not rmcontact,f'terminal exclusion removes {len(rmcontact)} native CA8 contact pairs; review full-reference scoring protocol')
        coverage=dict(sample_id=sid,pdb_id=sid.split('_')[1],n_reference_ab=len(abkeys),n_common_ab=len(abkeys&common),n_removed_ab=len(removed),ab_coverage_fraction=len(abkeys&common)/len(abkeys),n_reference_ag=len(agkeys),removed_reference_residues=';'.join(f'{c}:{k[0]}{k[1]}' for c,k in sorted(removed)),removed_native_ca8_contact_pairs=len(rmcontact),n_full_reference_ca8_contacts=len(fullcontacts))
        cref=bb_only(ref,common)
        for r,p,m,o in records:
            phase='common scoring';current=r['candidate_id'];ph,pa=b.roles(r,'pred');keep={k for k,v in m.items() if v in common};cm={k:m[k] for k in keep};pbb=bb_only(p,keep)
            o.update(n_common_ab=coverage['n_common_ab'],n_reference_ab=len(abkeys),n_removed_ab=len(removed),ab_coverage_fraction=coverage['ab_coverage_fraction'],n_pred_ab_mapped=len(set(m.values())&abkeys),removed_reference_residues=coverage['removed_reference_residues'])
            if opts['score']:
                o.update(b.score_one(r,pbb,cref,cm))
                # Secondary full-reference CA8 comparison: missing residues do not disappear from reference denominator.
                pc,_=b.mapped_contacts(p,b.make_keys(p,ph),b.make_keys(p,pa),m,8.,{'CA'});f,pr,f1=b.values(pc,fullcontacts);o.update(fullref_ca8_fnat=f,fullref_ca8_precision=pr,fullref_ca8_contact_f1=f1)
            out.append(o)
        return dict(rows=out,coverage=coverage,mapping=maps,bridge_sha256=sources)
    except Exception as e:
        return dict(rows=[dict(**{k:r[k] for k in b.KEY+['candidate_id','native_pdb','reference_pdb']},pdb_id=sid.split('_')[1],status='error',error=f'{phase} [{current}]: {type(e).__name__}: {e}') for r in rows],coverage=None,mapping={},bridge_sha256=sources)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--expected-targets',type=int,default=950);p.add_argument('--smoke-targets',type=int,default=0);p.add_argument('--max-terminal-trim',type=int,default=3);p.add_argument('--bridge-tol-A',type=float,default=.05);p.add_argument('--audit-only',action='store_true');a=p.parse_args()
    b.need(a.workers>=1 and 0<=a.max_terminal_trim<=3 and 0<a.bridge_tol_A<=.05,'invalid conservative protocol')
    d=b.validate_manifest(a.manifest,a.expected_targets);ids=sorted(d.sample_id.unique());n=len(ids)
    if a.smoke_targets:
        reps={}
        for s in ids:reps.setdefault(s.split('_')[1],s)
        b.need(1<=a.smoke_targets<=len(reps),'invalid smoke target count')
        rr=list(reps.values());inds=np.linspace(0,len(rr)-1,a.smoke_targets,dtype=int);ids=[rr[i] for i in inds]
    d=d[d.sample_id.isin(ids)];out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);sh=out/'shards';sh.mkdir(exist_ok=True);b.need(not (out/'PASS.json').exists(),'completed stage exists; preserve it')
    opts=dict(cap=a.max_terminal_trim,tol=a.bridge_tol_A,score=not a.audit_only)
    proto=dict(manifest_sha256=b.sha(a.manifest),runner_sha256=b.sha(__file__),dependency_sha256=b.sha(b.__file__),opts=opts,selected_ids=ids)
    jobs=[];results=[]
    for sid,g in d.groupby('sample_id',sort=True):
        rows=g.to_dict('records');paths={r[k] for r in rows for k in ['native_pdb','reference_pdb','antigen_mapping_csv'] if r.get(k)};paths.update(str(bridge_path(r)) for r in rows if r['model']=='DiffAb')
        hashes={f:b.sha(f) if Path(f).is_file() else 'MISSING' for f in sorted(paths)};sig=hashlib.sha256(json.dumps([proto,hashes],sort_keys=True).encode()).hexdigest();f=sh/(sid+'.json')
        if f.exists():
            z=json.loads(f.read_text());b.need(z['signature']==sig,f'stale shard {f}; use fresh output');b.need(len(z['data']['rows'])==30 and all(x['status']=='ok' for x in z['data']['rows']),'invalid shard');results.append(z['data'])
        else:jobs.append((sid,rows,opts,sig,f))
    print(f'[COMMON BACKBONE] targets={len(ids)}/{n}; resume={len(results)}; pending={len(jobs)}',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for j,z in zip(jobs,pool.map(worker,[x[:3] for x in jobs],chunksize=1)):
            results.append(z);bad=sum(x['status']!='ok' for x in z['rows'])
            if not bad:b.atomwrite(j[4],dict(signature=j[3],data=z))
            if bad or len(results)%10==0 or len(results)==len(ids):print(f'[TARGET] {len(results)}/{len(ids)} {j[0]} failed_rows={bad}',flush=True)
    tab=pd.DataFrame([r for z in results for r in z['rows']]).sort_values(b.KEY);b.need(len(tab)==len(ids)*30 and not tab.duplicated(b.KEY).any(),'incorrect output budget');b.csvwrite(out/'candidate_results.csv',tab);bad=tab[tab.status!='ok'];b.csvwrite(out/'failures.csv',bad);b.csvwrite(out/'target_coverage.csv',[z['coverage'] for z in results if z['coverage'] is not None]);b.need(bad.empty,f'{len(bad)} failed rows; see {out}/failures.csv (all occurrences retained)')
    b.atomwrite(out/'PASS.json',dict(rows=len(tab),targets=len(ids),clusters=tab.pdb_id.nunique(),protocol=proto,table_sha256=b.sha(out/'candidate_results.csv'),coverage_sha256=b.sha(out/'target_coverage.csv')));print('[PASS]',out,flush=True)

if __name__=='__main__':main()
