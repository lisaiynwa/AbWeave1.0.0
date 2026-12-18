#!/usr/bin/env python3
"""Frozen native structures -> common coverage fixed-backbone Rosetta scoring.
Run with existing benchmark_b.py, v2, v3 on PYTHONPATH. No model or source PDB edits.
"""
import argparse, hashlib, json, os, re, string, subprocess, tempfile, shutil, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import benchmark_b as b
import benchmarkB_verified_mapping_v2 as v2

AA='ACDEFGHIKLMNPQRSTVWY'; AA3={v:k for k,v in b.AA.items()}
SEED=2026; BB=('N','CA','C','O'); CORE=set(BB[:3]); CHAIN=string.ascii_uppercase+string.ascii_lowercase+string.digits

def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
def sha(p):return b.sha(p)
def load(p):return json.loads(Path(p).read_text())
def write(p,o):b.atomwrite(p,o)
def need(x,msg):b.need(x,msg)
def keys(d):return set(map(tuple,d[b.KEY].values))
def frozen(path, rows):
    path=Path(path); need(not path.exists(),f'already exists: {path}');b.csvwrite(path,rows)
def select(ids,n):
    groups={}
    for s in sorted(ids):groups.setdefault(s.split('_')[1],[]).append(s)
    rng=np.random.default_rng(SEED); names=sorted(groups);need(n<=len(names),'not enough clusters')
    return sorted(groups[names[i]][int(rng.integers(len(groups[names[i]])))] for i in rng.choice(len(names),n,replace=False))
def build_b(a):
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); need(not (root/'B_manifest.csv').exists(),'B manifest already frozen; preserve it'); old=Path(a.v2);new=Path(a.v3)
    d=b.validate_manifest(a.manifest,950); z=load(new/'PASS.json'); need(z['rows']==28500 and z['targets']==950 and z['clusters']==511,'unexpected v3 cohort');need(z['table_sha256']==sha(new/'candidate_results.csv') and z['coverage_sha256']==sha(new/'target_coverage.csv'),'v3 outputs changed'); need(z['protocol']['manifest_sha256']==sha(a.manifest),'manifest changed');need(z['protocol']['runner_sha256']==sha(v2.__file__) and z['protocol']['dependency_sha256']==sha(b.__file__),'v2 dependency changed')
    audit=read(new/'cache_audit.csv').set_index('sample_id'); cov=read(new/'target_coverage.csv').set_index('sample_id'); results=read(new/'candidate_results.csv');need(keys(results)==keys(d) and results.status.eq('ok').all(),'invalid scores'); smoke=select(d.sample_id.unique(),10); rows=[]; mapsdir=root/'B_maps';mapsdir.mkdir(exist_ok=True)
    for sid,g in d.groupby('sample_id',sort=True):
        rr=g.to_dict('records');paths={r[k] for r in rr for k in ['native_pdb','reference_pdb','antigen_mapping_csv'] if r.get(k)};paths.update(str(v2.bridge_path(r)) for r in rr if r['model']=='DiffAb'); hashes={f:sha(f) if Path(f).is_file() else 'MISSING' for f in sorted(paths)}; sig=hashlib.sha256(json.dumps([z['protocol'],hashes],sort_keys=True).encode()).hexdigest();need(sig==audit.loc[sid,'v2_signature'],f'changed input {sid}')
        if audit.loc[sid,'source']=='v2_verified_cache':
            f=old/'shards'/f'{sid}.json';need(sha(f)==audit.loc[sid,'shard_sha256'],f'changed shard {sid}'); zz=load(f);need(zz['signature']==sig,'signature mismatch');obj=zz['data']
        else:
            # v3 repair shard was not independently hashed in cache_audit; recompute its mapping on current inputs.
            import benchmarkB_verified_mapping_v3 as v3
            need(z['v3_runner_sha256']==sha(v3.__file__),'v3 dependency changed');obj=v3.worker((sid,rr,z['protocol']['opts']));need(all(x['status']=='ok' for x in obj['rows']),'repair replay failed')
        mp={m:{(x['pred_chain'],(str(x['pred_resseq']),x['pred_icode'])):(x['reference_chain'],(str(x['reference_resseq']),x['reference_icode'])) for x in xs} for m,xs in obj['mapping'].items()};need(set(mp)==set(b.MODELS),'missing maps'); common=set.intersection(*(set(x.values()) for x in mp.values()))
        anchor=next(r for r in rr if r['model']=='AbWeave'); ref=b.readpdb(anchor['reference_pdb']);h,ag=b.roles(anchor,'reference');need(len(common)==int(cov.loc[sid,'n_common_ab'])+int(cov.loc[sid,'n_reference_ag']),'common coverage mismatch')
        canonical=segments(ref,h,ag,common); mpfile=mapsdir/f'{sid}.json';write(mpfile,dict(canonical=canonical,mapping=obj['mapping'],reference=anchor['reference_pdb'],reference_sha256=hashes[anchor['reference_pdb']],removed_native_ca8_contact_pairs=int(cov.loc[sid,'removed_native_ca8_contact_pairs'])))
        for r in rr:
            rows.append(dict(**r,track='B',uid=r['candidate_id'],pdb_id=sid.split('_')[1],arm=r['model'],source_path=r['native_pdb'],source_sha256=hashes[r['native_pdb']],map_path=str(mpfile),map_sha256=sha(mpfile),smoke=int(sid in smoke)))
    out=root/'B_manifest.csv';need(len(rows)==28500 and not pd.DataFrame(rows).duplicated(['uid','arm']).any(),'duplicate B occurrence UID');frozen(out,rows);write(root/'B_prepare_PASS.json',dict(rows=len(rows),targets=950,clusters=511,smoke_targets=smoke,manifest_sha256=sha(out),original_manifest_sha256=sha(a.manifest))); b.csvwrite(root/'dymean_pilot_occurrences.csv',pd.DataFrame(rows).loc[lambda x:x.arm.eq('dyMEAN')&x.smoke.eq(1),['sample_id','candidate_index','candidate_id','native_pdb','reference_pdb','heavy_seq','light_seq']]);print('[PASS] B manifest',len(rows),'smoke',smoke)

def segments(ref,h,ag,keep):
    # Split only reference-defined discontinuities, never prediction-defined breaks.
    out=[];nch=0
    for role,cs in [('ab',h),('ag',ag)]:
        for c in cs:
            prev=None; number=0
            for k,r in ref[c].items():
                if (c,k) not in keep:continue
                need(CORE<=set(r['atoms']),f'core atom missing {c} {k}')
                if prev is None or np.linalg.norm(prev['atoms']['C']-r['atoms']['N'])>2.0:
                    need(nch<len(CHAIN),'too many chain fragments');ch=CHAIN[nch];nch+=1;number=0
                number+=1;out.append(dict(ref_chain=c,ref_resseq=k[0],ref_icode=k[1],chain=ch,resseq=number,role=role));prev=r
    need(len(out)==len(keep),'coverage mismatch');return out

def b_structure(r):
    need(sha(r['source_path'])==r['source_sha256'] and sha(r['map_path'])==r['map_sha256'],'changed input or map'); z=load(r['map_path']);p=b.readpdb(r['source_path']);m=z['mapping'][r['arm']];inv={(x['reference_chain'],(str(x['reference_resseq']),x['reference_icode'])):(x['pred_chain'],(str(x['pred_resseq']),x['pred_icode'])) for x in m};res=[]
    for x in z['canonical']:
        c,k=inv[x['ref_chain'],(str(x['ref_resseq']),x['ref_icode'])];res.append((x,p[c][k]))
    return res

def get_refkeys(z):return [(x['ref_chain'],(str(x['ref_resseq']),x['ref_icode'])) for x in z['canonical']]
def geom(a):
    root=Path(a.out);d=read(root/'B_manifest.csv');need(sha(root/'B_manifest.csv')==load(root/'B_prepare_PASS.json')['manifest_sha256'],'B manifest changed');rows=[]
    for i,r in enumerate(d[d.arm.eq('dyMEAN')].to_dict('records'),1):
        z=load(r['map_path']);ref=b.readpdb(z['reference']); need(sha(z['reference'])==z['reference_sha256'],'reference changed'); res=b_structure(r)
        def ca(role):
            p=[];q=[]
            for x,y in res:
                if x['role']!=role:continue
                p.append(y['atoms']['CA']);q.append(ref[x['ref_chain']][str(x['ref_resseq']),x['ref_icode']]['atoms']['CA'])
            return np.array(p),np.array(q)
        ag,rag=ca('ag');ab,rab=ca('ab');R,T=b.fit(ag,rag);Q,U=b.fit(ab,rab)
        rows.append(dict(sample_id=r['sample_id'],candidate_index=r['candidate_index'],candidate_id=r['candidate_id'],ag_ca_rmsd_aligned=b.rms(ag@R+T,rag),ag_ca_rmsd_raw=b.rms(ag,rag),ab_ca_rmsd_ag_aligned=b.rms(ab@R+T,rab),ab_ca_rmsd_self_aligned=b.rms(ab@Q+U,rab),ab_centroid_shift_A=float(np.linalg.norm((ab@R+T).mean(0)-rab.mean(0))),min_ab_ag_ca_A=float(cKDTree(ag).query(ab)[0].min())))
        if i%1000==0:print('[DYMEAN GEOMETRY]',i,flush=True)
    b.csvwrite(root/'dymean_geometry.csv',rows);print(pd.DataFrame(rows).describe().to_string()); print('[DONE] geometry is diagnostic, not proof of correct export')

def verify_dy(a):
    # Evidence: exact saved/replayed X/S through official generate.to_cplx; no ref fitting allowed.
    root=Path(a.out);d=read(root/'B_manifest.csv');d=d[d.arm.eq('dyMEAN')&d.smoke.eq('1')]; e=read(a.evidence);required={'sample_id','candidate_index','official_pdb','origin','xs_pt','xs_sha256','input_template','input_template_sha256'};need(required<=set(e),'evidence schema');need(not e.duplicated(['sample_id','candidate_index']).any(),'duplicate evidence');q=d.merge(e,on=['sample_id','candidate_index'],validate='one_to_one');need(len(q)==100,'require all 100 frozen dyMEAN pilot occurrences');need(q.origin.isin(['saved_final_XS_official_export','exact_replay_final_XS_official_export']).all(),'wrong evidence origin');source=Path(a.exporter_source);need(source.is_file(),'actual exporter source needed');rows=[]
    for r in q.to_dict('records'):
        need(sha(r['xs_pt'])==r['xs_sha256'] and sha(r['input_template'])==r['input_template_sha256'],'X/S evidence or input template changed');p=b.readpdb(r['native_pdb']);f=Path(r['official_pdb']);need(f.resolve()!=Path(r['native_pdb']).resolve(),'official export cannot be same file');o=b.readpdb(f);h,ag=b.roles(r,'pred'); b.chaincheck(p,h+ag);b.chaincheck(o,h+ag);mx=0.
        for c in h+ag:
            need(list(p[c])==list(o[c]) and b.seq(p[c])==b.seq(o[c]),f'official output residue mismatch {r["candidate_id"]}')
            for k,x in p[c].items():
                y=o[c][k];need(CORE<=set(x['atoms']) and CORE<=set(y['atoms']),'missing core');need(set(x['atoms'])==set(y['atoms']),'official output atom inventory mismatch');mx=max(mx,max(float(np.linalg.norm(x['atoms'][an]-y['atoms'][an])) for an in x['atoms']))
        need(mx<=.002,f'coordinate export mismatch {r["candidate_id"]}: {mx} A (no alignment)');rows.append(dict(sample_id=r['sample_id'],candidate_index=r['candidate_index'],max_raw_atom_delta_A=mx,official_pdb=str(f),official_sha256=sha(f),origin=r['origin']))
    b.csvwrite(root/'dymean_export_check.csv',rows);write(root/'DYMEAN_PASS.json',dict(pilot_rows=100,B_manifest_sha256=sha(root/'B_manifest.csv'),evidence_sha256=sha(a.evidence),exporter_source=str(source),exporter_sha256=sha(source),check_sha256=sha(root/'dymean_export_check.csv'),scope='exact occurrence pilot; provenance origin must be independently confirmed by operator'));print('[PASS] dyMEAN pilot export coordinates')

def e5prep(a):
    import torch
    root=Path(a.out);need(not (root/'E5_manifest.csv').exists(),'E5 manifest already frozen; preserve it');e5=Path(a.e5);z=load(e5/'report/PASS.json');need(z['n_targets']==893 and z['n_pdb_clusters']==493 and z['n_pairs']==8930,'invalid E5 PASS'); d=read(e5/'report/candidate_pairs.csv');need(len(d)==8930 and d.seq_uid.is_unique and set(d.source)=={'full','node_only'} and d.groupby('sample_id').size().eq(10).all() and d.groupby(['sample_id','source']).size().eq(5).all() and d.sample_id.nunique()==893 and d.pdb_id.nunique()==493,'E5 cohort mismatch')
    # Cross-check batch CSV hashes and repeat-audited E5 data; no old E4 substitution.
    batch=[]
    for p in sorted((e5/'batches').glob('*/PASS.json')):
        z=load(p);f=p.parent/'candidate_pairs.csv';need(z['candidate_pairs_sha256']==sha(f) and z['pairs']==z['repeat_on_forwards']==z['repeat_off_forwards'],'E5 batch not repeat verified');batch.append(read(f))
    need(bool(batch),'no verified E5 batches');q=pd.concat(batch);cols=['seq_uid','sample_id','candidate_seq','paired_pt','source'];need(q.seq_uid.is_unique and q[cols].sort_values('seq_uid').reset_index(drop=True).equals(d[cols].sort_values('seq_uid').reset_index(drop=True)),'E5 report/batch mismatch')
    pt=read(a.ptmap);need({'sample_id','pt_path'}<=set(pt) and pt.sample_id.is_unique,'invalid PT manifest');pt=pt.set_index('sample_id');need(sha(root/'B_manifest.csv')==load(root/'B_prepare_PASS.json')['manifest_sha256'],'B manifest changed');bm=read(root/'B_manifest.csv');anchor=bm[bm.arm.eq('AbWeave')].drop_duplicates('sample_id').set_index('sample_id');smoke=select(d.sample_id.unique(),10);mpdir=root/'E5_maps';mpdir.mkdir(exist_ok=True);rows=[]
    for i,(sid,g) in enumerate(d.groupby('sample_id'),1):
        f=Path(pt.loc[sid,'pt_path']);raw=torch.load(f,map_location='cpu',weights_only=False); ar=anchor.loc[sid].to_dict();ref=b.readpdb(ar['reference_pdb']);h,ag=b.roles(ar,'reference');ch=raw['node_chain_id_str'];ch=list(ch);xyz=np.asarray(raw['bb_coords']).reshape(-1,4,3);pos=np.asarray(raw['node_pos']);roles=np.asarray(raw['chain_role_ids']);tokens=np.asarray(raw['seq_tokens']);mask=np.asarray(raw['node_mask_design']).astype(bool); n=len(ch);need(xyz.shape==(n,4,3) and pos.shape==(n,3) and roles.shape==tokens.shape==mask.shape==(n,),'graph shape mismatch');need(np.isfinite(xyz).all() and np.isfinite(pos).all() and np.max(np.linalg.norm(xyz[:,1]-pos,axis=1))<=.05,'raw CA/backbone convention mismatch');offsets=set(g.aa_token_offset.astype(int));need(len(offsets)==1,'inconsistent AA encoding');off=next(iter(offsets));need(set(roles.tolist())<={0,1,2} and not np.any(mask & (roles==2)),'invalid graph roles');mp={};
        for c in h+ag:
            k=list(ref[c]);ids=[j for j,x in enumerate(ch) if str(x)==c];need(ids,'graph chain missing '+c);dist,ind=cKDTree(np.array([ref[c][j]['atoms']['CA'] for j in k])).query(pos[ids]);need(max(dist)<=.05 and len(set(ind))==len(ind),'ambiguous graph CA mapping');
            for j,t in zip(ids,ind):
                key=k[t];res=ref[c][key];need(0<=int(tokens[j])-off<20 and AA[int(tokens[j])-off]==b.AA[res['name']],'raw token/reference sequence mismatch');need((int(roles[j])==2)==(c in ag),'role mismatch');need(max(np.linalg.norm(xyz[j,k0]-res['atoms'][an]) for k0,an in enumerate(BB) if an in res['atoms'])<=.05,'raw backbone/reference mismatch');mp[c,key]=j
        need(len(mp)==n,'unmapped graph nodes');can=segments(ref,h,ag,set(mp));
        for x in can:x['node_index']=mp[x['ref_chain'],(str(x['ref_resseq']),x['ref_icode'])]
        mapfile=mpdir/f'{sid}.json';write(mapfile,dict(canonical=can,raw_pt=str(f),raw_sha256=sha(f),reference_sha256=sha(ar['reference_pdb']),tokens=tokens.tolist(),offset=off,design_mask=mask.tolist(),raw_ag_bb=xyz[roles==2].tolist(),ag_indices=np.flatnonzero(roles==2).tolist()));mh=sha(mapfile)
        for r in g.to_dict('records'):
            p=Path(r['paired_pt']);ph=sha(p)
            for arm in ('ON','OFF'):rows.append(dict(track='E5',uid=r['seq_uid'],sample_id=sid,pdb_id=r['pdb_id'],candidate_index=r['seq_uid'],candidate_seq=r['candidate_seq'],arm=arm,source=r['source'],source_path=str(p),source_sha256=ph,map_path=str(mapfile),map_sha256=mh,smoke=int(sid in smoke)))
        if i%100==0:print('[E5 MAP]',i,flush=True)
    f=root/'E5_manifest.csv';frozen(f,rows);write(root/'E5_prepare_PASS.json',dict(rows=len(rows),targets=893,clusters=493,manifest_sha256=sha(f),smoke_targets=smoke));print('[PASS] E5 manifest',len(rows))

def e5_structure(r):
    import torch
    need(sha(r['source_path'])==r['source_sha256'] and sha(r['map_path'])==r['map_sha256'],'E5 changed source');z=load(r['map_path']);need(sha(z['raw_pt'])==z['raw_sha256'],'raw graph changed');p=torch.load(r['source_path'],map_location='cpu',weights_only=False);need(p['seq_uid']==r['uid'] and p['sample_id']==r['sample_id'] and p['candidate_seq']==r['candidate_seq'],'E5 PT identity mismatch');mask=np.asarray(p['design_mask']).astype(bool);tok=np.asarray(p['tokens_on']);toff=np.asarray(p['tokens_off']);base=np.asarray(z['tokens']);offset=z['offset'];need(np.array_equal(mask,z['design_mask']) and tok.shape==base.shape==toff.shape==mask.shape,'E5 shape/mask mismatch');need(np.array_equal(tok[~mask],base[~mask]) and np.array_equal(toff[~mask],base[~mask]) and np.all(toff[mask]==int(p['mask_token_id'])),'E5 non-design/mask mismatch');need(np.all((tok-offset>=0)&(tok-offset<20)) and ''.join(AA[int(x)-offset] for x in tok[mask])==r['candidate_seq'],'E5 token mismatch'); xyz=np.asarray(p['bb_coords_pred_'+r['arm'].lower()]).reshape(-1,4,3);need(xyz.shape==(len(base),4,3) and np.isfinite(xyz).all(),'E5 coordinates invalid');need(np.max(np.abs(xyz[z['ag_indices']]-np.asarray(z['raw_ag_bb'])))<=.001,'E5 antigen backbone moved');return [(x,dict(name=AA3[AA[int(tok[x['node_index']])-offset]],atoms=dict(zip(BB,xyz[x['node_index']])))) for x in z['canonical']]

def canonical_pdb(res,path):
    lines=[];serial=1;prev=None;ab=[];ag=[];breaks=0;missing=0
    for x,r in res:
        c=x['chain'];n=x['resseq'];atoms=r['atoms'];need(CORE<=set(atoms),'missing N/CA/C');need(r['name'] in b.SC,'noncanonical residue');
        if prev is not None:
            if prev[0]!=c:lines.append('TER')
            elif np.linalg.norm(prev[1]['C']-atoms['N'])>2:breaks+=1
        prev=(c,atoms); cs=ab if x['role']=='ab' else ag
        if c not in cs:cs.append(c)
        for an in BB:
            if an not in atoms:missing+=1;continue
            v=atoms[an];need(np.isfinite(v).all() and all(-999.999<=a<=9999.999 for a in v),'PDB coordinate overflow'); lines.append(f'ATOM  {serial:5d}  {an:<3s} {r["name"]:3s} {c}{n:4d}    {v[0]:8.3f}{v[1]:8.3f}{v[2]:8.3f}{1.:6.2f}{0.:6.2f}          {an[0]:>2s}');serial+=1
    need(serial<100000 and ab and ag and not set(ab)&set(ag),'invalid canonical PDB');Path(path).write_text('\n'.join(lines+['TER','END'])+'\n');return ''.join(ab)+'_'+''.join(ag),breaks,missing

def xml(interface):
    return f'''<ROSETTASCRIPTS><SCOREFXNS><ScoreFunction name="sf" weights="ref2015"/></SCOREFXNS><TASKOPERATIONS><InitializeFromCommandline name="init"/><RestrictToRepacking name="only"/></TASKOPERATIONS><MOVERS><PackRotamersMover name="pack" scorefxn="sf" task_operations="init,only"/><InterfaceAnalyzerMover name="sep" scorefxn="sf" interface="{interface}" pack_input="false" pack_separated="true" packstat="true" interface_sc="true" scorefile_reporting_prefix="sep"/><InterfaceAnalyzerMover name="rigid" scorefxn="sf" interface="{interface}" pack_input="false" pack_separated="false" packstat="false" interface_sc="false" scorefile_reporting_prefix="rigid"/></MOVERS><PROTOCOLS><Add mover="pack"/><Add mover="sep"/><Add mover="rigid"/></PROTOCOLS><OUTPUT scorefxn="sf"/></ROSETTASCRIPTS>'''

def parse_score(path):
    head=None;records=[]
    for line in Path(path).read_text().splitlines():
        if not line.startswith('SCORE:'):continue
        a=line.split()[1:]
        if 'description' in a and 'total_score' in a:head=a;continue
        need(head is not None and len(a)==len(head),'invalid scorefile');records.append(dict(zip(head,a)))
    need(len(records)==1,'expected one Rosetta score');return records[0]

def audit_output(src,packed,interface):
    p=b.readpdb(src);q=b.readpdb(packed);need(list(p)==list(q),'chain order changed');mx=0.;missing=0
    for c in p:
        need(list(p[c])==list(q[c]) and b.seq(p[c])==b.seq(q[c]),'sequence or coverage changed');
        for k,r in p[c].items():
            s=q[c][k];need(set(BB)|set(b.SC[r['name']].split())<=set(s['atoms']),'incomplete packed heavy atoms');mx=max(mx,max(float(np.linalg.norm(v-s['atoms'][an])) for an,v in r['atoms'].items()));missing+=int('O' not in r['atoms'])
    need(mx<=.002,f'observed backbone changed {mx} A');h,ag=map(list,interface.split('_'));ss=[x for x in Path(packed).read_text().splitlines() if x.startswith('SSBOND')];need(not any(len(x)>29 and ((x[15] in h and x[29] in ag) or (x[15] in ag and x[29] in h)) for x in ss),'cross-interface SSBOND: not a noncovalent binding-energy protocol');ak=b.make_keys(q,h);gk=b.make_keys(q,ag);pairs,n=b.contacts(q,ak,gk,5.);_,clash=b.contacts(q,ak,gk,2.);return dict(backbone_max_delta_A=mx,n_residues=sum(map(len,q.values())),n_built_O=missing,heavy5_contacts=len(pairs),clash_atom_pairs_lt2A=clash,heavy5_atom_pairs=n,n_ssbond_records=sum(x.startswith('SSBOND') for x in Path(packed).read_text().splitlines()))

def one(job):
    r,root,exe,db,protocol=job;key=hashlib.sha256((r['track']+'|'+r['uid']+'|'+r['arm']).encode()).hexdigest();folder=root/'jobs'/key[:2]/key;folder.mkdir(parents=True,exist_ok=True);f=folder/'result.json';sig=hashlib.sha256(json.dumps([r,protocol],sort_keys=True).encode()).hexdigest();basic={k:r[k] for k in ['track','uid','sample_id','pdb_id','candidate_index','arm']};basic['source']=r.get('source','')
    try:
        if f.exists():
            z=load(f);need(z['signature']==sig and z['packed_sha256']==sha(folder/'packed.pdb') and sha(r['source_path'])==r['source_sha256'] and sha(r['map_path'])==r['map_sha256'],'stale cache');return z['row']
        res=b_structure(r) if r['track']=='B' else e5_structure(r);src=folder/'input.pdb';interface,breaks,missing=canonical_pdb(res,src);(folder/'protocol.xml').write_text(xml(interface));
        # Shared seed for all candidates of same target/occurrence, including ON/OFF.
        seed=SEED+int(hashlib.sha256((r['sample_id']+'|'+r['candidate_index']).encode()).hexdigest()[:7],16)
        for p in [folder/'scores.sc',folder/'input_0001.pdb']:
            if p.exists():p.unlink()
        cmd=[exe,'-s','input.pdb','-parser:protocol','protocol.xml','-out:file:scorefile','scores.sc','-nstruct','1','-overwrite','-constant_seed','-jran',str(seed),'-packing:use_input_sc','false','-packing:pack_missing_sidechains','false','-in:file:fullatom','-ignore_unrecognized_res','false','-out:pdb','-out:level','200']
        if db:cmd+=['-database',db]
        with (folder/'rosetta.log').open('w') as log:
            start=time.monotonic();subprocess.run(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=protocol['timeout']);elapsed=time.monotonic()-start
        score=parse_score(folder/'scores.sc');packed=folder/'input_0001.pdb';need(packed.is_file(),'Rosetta did not export packed PDB');qc=audit_output(src,packed,interface); vals={}
        for name in ['sep_dG_separated','sep_dSASA_int','sep_sc_value','sep_packstat','sep_delta_unsatHbonds','sep_hbonds_int','rigid_dG_separated','total_score','fa_rep']:
            if name in score:
                v=float(score[name]);vals[name]=v if np.isfinite(v) else None
        need({'sep_dG_separated','sep_dSASA_int','rigid_dG_separated','total_score'}<=set(vals),'missing required Rosetta score columns: '+str(list(score)))
        need(vals['total_score'] is not None,'nonfinite total score')
        need(vals['sep_dSASA_int'] is not None,'nonfinite BSA')
        has=qc['heavy5_contacts']>0 and vals['sep_dSASA_int']>0
        if has:need(all(vals.get(k) is not None for k in ['sep_dG_separated','rigid_dG_separated','sep_sc_value','sep_packstat']),'missing/nonfinite required interface scores')
        row=dict(**basic,status='ok',error='',interface=interface,interface_present=int(has),predicted_peptide_breaks=breaks,seed=seed,seconds=elapsed,**qc,**vals); row['dg_per_100A2']=100*vals['sep_dG_separated']/vals['sep_dSASA_int'] if has else None
        packed.replace(folder/'packed.pdb');write(f,dict(signature=sig,packed_sha256=sha(folder/'packed.pdb'),row=row,command=cmd));return row
    except Exception as e:return dict(**basic,status='error',error=f'{type(e).__name__}: {e}',job_dir=str(folder))

def score(a):
    root=Path(a.out);mf=root/f'{a.track}_manifest.csv';need(sha(mf)==load(root/f'{a.track}_prepare_PASS.json')['manifest_sha256'],'changed manifest');d=read(mf)
    if a.track=='B':
        dy=load(root/'DYMEAN_PASS.json');need(dy['B_manifest_sha256']==sha(root/'B_manifest.csv') and dy['check_sha256']==sha(root/'dymean_export_check.csv') and dy['exporter_sha256']==sha(dy['exporter_source']),'dyMEAN evidence changed')
    if a.stage=='smoke':d=d[d.smoke.eq('1')]
    else:
        sm=root/f'{a.track}_smoke'/'PASS.json';need(sm.is_file() and load(sm)['manifest_sha256']==sha(mf) and load(sm)['score_sha256']==sha(sm.parent/'candidate_results.csv'),'verified smoke PASS required')
    need(len(d)==({'B':300,'E5':200} if a.stage=='smoke' else {'B':28500,'E5':17860})[a.track],'unexpected score budget')
    a.database=str(Path(a.database).resolve()) if a.database else '';need(not a.database or Path(a.database).is_dir(),'Rosetta database directory missing');exe=str(Path(a.rosetta).resolve());need(Path(exe).is_file() and os.access(exe,os.X_OK),'invalid Rosetta executable');out=root/f'{a.track}_{a.stage}';out.mkdir(exist_ok=True);proto=dict(exe=exe,exe_sha256=sha(exe),database=a.database,script_sha256=sha(__file__),seed=SEED,timeout=a.timeout,manifest_sha256=sha(mf),protocol='ref2015 fixed backbone repack; automatic Rosetta disulfide detection; split by native C-N > 2 A; pack_separated true and false');
    if a.stage=='full':need(load(root/f'{a.track}_smoke'/'PASS.json')['protocol']==proto,'smoke/full protocol mismatch')
    if (out/'protocol.json').exists():need(load(out/'protocol.json')==proto,'changed protocol: use new directory')
    else:write(out/'protocol.json',proto)
    rows=[];jobs=[(r,root/f'{a.track}_scores',exe,a.database,proto) for r in d.to_dict('records')];print('[RUN]',a.track,a.stage,len(jobs),flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,r in enumerate(pool.map(one,jobs),1):
            rows.append(r)
            if i%25==0 or r['status']!='ok':print('[SCORE]',i,'/',len(jobs),r['status'],r.get('error',''),flush=True)
    t=pd.DataFrame(rows);b.csvwrite(out/'candidate_results.csv',t);b.csvwrite(out/'failures.csv',t[t.status.ne('ok')]);need(len(t)==len(d) and t.status.eq('ok').all(),'scoring failures; see failures.csv; cached successes retained');report(t,out,a.track);qc_summary(t,out);
    if a.track=='E5':
        for src,g in t.groupby('source'):
            report(g,out/('source_'+src),a.track,k=5)
    write(out/'PASS.json',dict(rows=len(t),targets=t.sample_id.nunique(),manifest_sha256=sha(mf),protocol=proto,score_sha256=sha(out/'candidate_results.csv')));print('[PASS]',out)

def report(t,out,track,k=10):
    # No-interface is an outcome, not zero energy success. Energy comparisons conditional on interface.
    metrics={'interface_present':'up','heavy5_contacts':None,'clash_atom_pairs_lt2A':'down','sep_dG_separated':'down','rigid_dG_separated':'down','dg_per_100A2':'down','sep_sc_value':'up','sep_dSASA_int':None,'sep_packstat':'up','sep_delta_unsatHbonds':'down','sep_hbonds_int':None,'fa_rep':None,'total_score':None}; arms=['AbWeave','DiffAb','dyMEAN'] if track=='B' else ['ON','OFF'];need(t.groupby(['sample_id','arm']).size().eq(k).all(),'invalid target budget');need(t.groupby('sample_id').arm.nunique().eq(len(arms)).all(),'incomplete arm cohort');rows=[];targets=[]
    for m,dir in metrics.items():
        if m not in t:continue
        x=t.copy();x[m]=pd.to_numeric(x[m],errors='raise'); conditional=m in ['sep_dG_separated','rigid_dG_separated','dg_per_100A2','sep_sc_value','sep_packstat','sep_delta_unsatHbonds','sep_hbonds_int']
        if conditional:
            x.loc[x.interface_present.ne(1),m]=np.nan
            if track=='E5':
                # Same candidate UID must have interfaces in both arms.
                elig=x.groupby('uid')[m].count();x.loc[~x.uid.isin(elig[elig.eq(2)].index),m]=np.nan
        g=x.groupby(['sample_id','pdb_id','arm'])[m].agg(['mean','count']).reset_index();g['metric']=m;targets.append(g);w=g.pivot(index=['sample_id','pdb_id'],columns='arm',values='mean');
        for label,v in [(s,w[s]) for s in arms]+[(arms[0]+'_minus_'+s,w[arms[0]]-w[s]) for s in arms[1:]]:
            v=v.dropna(); n=len(v);cl=v.groupby(level='pdb_id');s=cl.sum().to_numpy();nn=cl.size().to_numpy();rng=np.random.default_rng(SEED)
            if n:
                draw=rng.integers(0,len(s),(5000,len(s)));vs=s[draw].sum(1)/nn[draw].sum(1);lo,hi=np.quantile(vs,[.025,.975]);mean=v.mean();frac=(v>0).mean() if dir=='up' else (v<0).mean() if dir=='down' else np.nan
            else:mean=lo=hi=frac=np.nan
            rows.append(dict(metric=m,contrast=label,mean=mean,ci95_low=lo,ci95_high=hi,n_targets=n,n_pdb_clusters=len(s),conditional_on_interface=conditional,eligible_candidates_first=int(x.loc[x.arm.eq(arms[0] if '_minus_' in label else label),m].notna().sum()),eligible_candidates_second=int(x.loc[x.arm.eq(label.split('_minus_',1)[1]),m].notna().sum()) if '_minus_' in label else np.nan,fraction_first_better=frac if '_minus_' in label else np.nan))
    b.csvwrite(out/'target_means.csv',pd.concat(targets));b.csvwrite(out/'paired_statistics.csv',rows);print(pd.DataFrame(rows).to_string(index=False))

def qc_summary(t,out):
    rows=[]
    for arm,g in t.groupby('arm'):
        for m in ['interface_present','backbone_max_delta_A','n_residues','n_built_O','predicted_peptide_breaks','n_ssbond_records','heavy5_contacts','clash_atom_pairs_lt2A','sep_dG_separated','sep_dSASA_int','sep_sc_value','sep_packstat','total_score','seconds']:
            if m not in g:continue
            v=pd.to_numeric(g[m],errors='raise');
            if m in ['sep_dG_separated','sep_sc_value','sep_packstat']:v=v[g.interface_present.eq(1)]
            v=v.dropna();rows.append(dict(arm=arm,metric=m,n_rows=len(g),n_valid=len(v),n_interface=int(g.interface_present.sum()),minimum=v.min(),median=v.median(),p95=v.quantile(.95),maximum=v.max()))
    b.csvwrite(out/'qc_summary.csv',rows)
    print(pd.DataFrame(rows).to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('prepare-b');q.add_argument('--manifest',required=True);q.add_argument('--v2',required=True);q.add_argument('--v3',required=True);q.add_argument('--out',required=True);q.set_defaults(fn=build_b)
    q=s.add_parser('diagnose-dymean');q.add_argument('--out',required=True);q.set_defaults(fn=geom)
    q=s.add_parser('verify-dymean');q.add_argument('--out',required=True);q.add_argument('--evidence',required=True);q.add_argument('--exporter-source',required=True);q.set_defaults(fn=verify_dy)
    q=s.add_parser('prepare-e5');q.add_argument('--out',required=True);q.add_argument('--e5',required=True);q.add_argument('--ptmap',required=True);q.set_defaults(fn=e5prep)
    q=s.add_parser('score');q.add_argument('--out',required=True);q.add_argument('--track',choices=['B','E5'],required=True);q.add_argument('--stage',choices=['smoke','full'],required=True);q.add_argument('--rosetta',required=True);q.add_argument('--database',default='');q.add_argument('--workers',type=int,default=4);q.add_argument('--timeout',type=int,default=1800);q.set_defaults(fn=score)
    a=p.parse_args();a.fn(a)
if __name__=='__main__':main()
