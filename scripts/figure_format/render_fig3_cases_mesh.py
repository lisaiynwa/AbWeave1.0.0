#!/usr/bin/env python3
"""AbWeave Fig3: frozen common950 case visualization. Never edits source PDBs.
Uses hash-verified Benchmark B v3 mapping code; no model prediction or bootstrap.
"""
import argparse, hashlib, importlib, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ['AbWeave','DiffAb','dyMEAN']
CASES = {'A_typical':'pdb_00008vra_E_D','B_challenging':'pdb_00005v6l_H_L'}
COLORS = {'AbWeave':'#0072B2','DiffAb':'#B55C89','dyMEAN':'#8062A8'}
METRICS=['fullref_ca8_fnat','fullref_ca8_contact_f1','irmsd_bb_A']
KEY=['sample_id','model','candidate_id']
BB=('N','CA','C','O')

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def jsonwrite(p,z):Path(p).write_text(json.dumps(z,indent=2,ensure_ascii=False)+'\n')
def read(p,strings=False):
    return pd.read_csv(p,dtype=str if strings else {'sample_id':str,'pdb_id':str,'candidate_id':str,'model':str},keep_default_na=not strings,low_memory=False)
def locate(root,name,digest,explicit=None):
    need(bool(digest),f'No frozen SHA256 for {name}')
    paths=[Path(explicit)] if explicit else sorted((root/'scripts').rglob(name))
    hits=[p for p in paths if p.is_file() and sha(p)==digest]
    need(hits,f'Cannot find hash-verified {name}; candidates: {paths}. Restore exact original file, do not bypass verification.')
    return hits[0].resolve()
def import_benchmark(root,passinfo,override):
    path=locate(root,'benchmarkB_verified_mapping_v3.py',passinfo.get('v3_runner_sha256'),override)
    proto=passinfo['protocol']
    # v3 imports these exact historical dependencies by module name.
    deps=[('benchmark_b.py','dependency_sha256'),('benchmarkB_verified_mapping_v2.py','runner_sha256')]
    for name,k in deps:
        p=path.parent/name
        need(p.is_file() and sha(p)==proto[k],f'Wrong/missing frozen dependency: {p}')
    sys.path.insert(0,str(path.parent))
    v=importlib.import_module('benchmarkB_verified_mapping_v3')
    need(Path(v.__file__).resolve()==path,'Imported wrong v3 module')
    return v,path

def keymap(rows):
    def k(r,p):return (str(r[p+'chain']), (str(r[p+'resseq']).strip(),str(r[p+'icode']).strip()))
    m={k(r,'pred_'):k(r,'reference_') for r in rows}
    need(len(m)==len(rows)==len(set(m.values())),'Mapping not bijective')
    return m

def ca(p,k):return np.asarray(p[k[0]][k[1]]['atoms']['CA'],float)
def atom(p,k,a):return np.asarray(p[k[0]][k[1]]['atoms'][a],float)
def rms(a,z):return float(np.sqrt(np.mean(np.sum((a-z)**2,axis=1))))
def write_bb(path,p,keys,m,R,T):
    # Write display-only mapped N/CA/C/O coordinates, including TER chain boundaries.
    # Preserve reference residue IDs and original sequence identities, no atom rebuilding.
    by={m[k]:k for k in keys}; serial=1; prev=None
    with path.open('w') as f:
        for e,j in sorted(by,key=lambda v:(v[0],int(v[1][0]),v[1][1])):
            c,k=by[e,j]; r=p[c][k]; name=r['name']; need(len(e)==1 and len(j[1])<=1 and len(name)==3,'Unsupported PDB chain, residue name or insertion code')
            if prev is not None and prev!=e:f.write('TER\n')
            prev=e
            for a in BB:
                if a not in r['atoms']:continue
                x,y,z=np.asarray(r['atoms'][a])@R+T
                need(np.isfinite([x,y,z]).all() and all(-999.999 <= v <= 9999.999 for v in (x,y,z)),'Bad PDB coordinate')
                f.write(f'ATOM  {serial:5d} {a:^4s} {name:>3s} {e}{int(j[0]):4d}{j[1]:1s}   {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {a[0]:>2s}\n');serial+=1
        f.write('TER\nEND\n')
    need(serial>1,f'Empty backbone file {path}')

def prepare(a):
    root=a.root.resolve(); base=root/'outputs/bioinformatics_revision/benchmarkB_three_models'
    cases=a.cases or root/'outputs/bioinformatics_revision/representative_cases_v1'
    sel=read(cases/'selected_candidate_records.csv'); summ=read(cases/'selected_case_metrics.csv'); selection=json.loads((cases/'selection_manifest.json').read_text())
    scores=base/'structural_evaluation_v3/native/candidate_results.csv'; raw=base/'rosetta_interface_v1/rawqc_v1/full/target_means.csv'
    passinfo=json.loads((scores.parent/'PASS.json').read_text())
    need(sha(scores)==selection['scores_sha256']==passinfo['table_sha256'],'Frozen score SHA mismatch')
    need(sha(raw)==selection['rawqc_sha256'],'RawQC SHA mismatch')
    need(len(sel)==60 and not sel.duplicated(KEY).any() and sel.status.eq('ok').all(),'Expected 60 unique OK records')
    need(set(sel.case)==set(CASES) and set(sel.model)==set(MODELS),'Wrong cases/models')
    for tag,sid in CASES.items():
        q=sel[sel.case.eq(tag)];need(set(q.sample_id)=={sid} and q.groupby('model').size().eq(10).all() and q.model.nunique()==3,'Wrong frozen case '+tag)
    frozen=read(scores); f=frozen.merge(sel[KEY],on=KEY,validate='one_to_one').set_index(KEY).sort_index(); s=sel.set_index(KEY).sort_index()
    need(len(f)==60,'Selected records not in frozen scores')
    for c in ['native_pdb','reference_pdb','status','pdb_id']:
        need(f[c].equals(s[c]),f'Selected {c} differs from frozen scores')
    for c in METRICS+['ab_bb_rmsd_ag_aligned_A']:
        need(np.allclose(f[c],s[c],rtol=0,atol=1e-10),'Selected metric differs '+c)
    need(len(summ)==6 and not summ.duplicated(['case','model']).any(),'Wrong case metrics')
    for (tag,model),q in sel.groupby(['case','model']):
        row=summ[(summ.case==tag)&(summ.model==model)];need(len(row)==1,'Missing summary')
        for c in METRICS:
            for stat, val in [('mean',q[c].mean()),('std',q[c].std(ddof=1))]:
                need(np.isclose(row.iloc[0][c+'_'+stat],val,atol=1e-10,rtol=0),f'Summary mismatch {tag}/{model}/{c}')
    rawd=read(raw); rawd=rawd[(rawd.subset=='all')&(rawd.metric=='bb_clash_cross')]
    for r in summ.itertuples():
        q=rawd[(rawd.sample_id==r.sample_id)&(rawd.arm==r.model)]
        need(len(q)==1 and q.iloc[0]['count']==10 and np.isclose(q.iloc[0]['mean'],r.raw_backbone_clashes_mean,rtol=0,atol=1e-10),'Raw clash mismatch')
    print('[PASS] Frozen candidate and figure metrics verified (60 rows / 6 panels)')
    v,vpath=import_benchmark(root,passinfo,a.runner); b=v.b
    manifest=a.manifest or base/'manifests/benchmarkB_native_structures_3models.csv'
    expected=passinfo['protocol']['manifest_sha256']
    if a.manifest is None and (not manifest.is_file() or sha(manifest)!=expected):
        hits=[p for p in sorted((base/'manifests').rglob('*.csv')) if sha(p)==expected]
        if hits: manifest=hits[0]
    need(manifest.is_file() and sha(manifest)==expected,f'Original manifest missing or SHA differs: {manifest}. Supply --manifest with original exact file.')
    d=b.validate_manifest(str(manifest),950); need(not d.duplicated(KEY).any(),'Duplicate manifest keys')
    d=d.merge(sel[KEY],on=KEY,validate='one_to_one');need(len(d)==60,'Manifest coverage mismatch')
    opts=dict(passinfo['protocol']['opts']);opts['score']=False
    audit=[];specs=[];hashes={str(p):sha(p) for p in [scores,raw,manifest,vpath,cases/'selected_candidate_records.csv',cases/'selected_case_metrics.csv',cases/'selection_manifest.json']}
    for tag,sid in CASES.items():
        q=d[d.sample_id.eq(sid)].sort_values(['model','candidate_id']); rows=q.to_dict('records'); sr=sel[sel.case.eq(tag)].set_index(['model','candidate_id'])
        for r in rows:
            rr=sr.loc[(r['model'],r['candidate_id'])];need(r['native_pdb']==rr.native_pdb and r['reference_pdb']==rr.reference_pdb,'Manifest PDB paths differ')
            for k in ('native_pdb','reference_pdb','antigen_mapping_csv'):
                if r.get(k): hashes[r[k]]=sha(r[k])
            if r['model']=='DiffAb':p=v.bridge_path(r);hashes[str(p)]=sha(p)
        # Same mapping functions used by final scoring, but no metric recomputation in worker.
        result=v.worker((sid,rows,opts));need(len(result['rows'])==30 and all(r['status']=='ok' for r in result['rows']),f"Mapping failed for {sid}: {result['rows'][0].get('error','')}")
        anchor=next(r for r in rows if r['model']=='AbWeave');ref=b.readpdb(anchor['reference_pdb']); ah,ag=b.roles(anchor,'reference')
        abkeys=set(b.make_keys(ref,ah));agkeys=set(b.make_keys(ref,ag));allkeys=abkeys|agkeys
        native_contacts,_=b.contacts(v.observed_bb(ref,allkeys),list(abkeys),list(agkeys),8.,{'CA'});epitope={y for x,y in native_contacts};need(epitope and epitope<=agkeys,'Native epitope mapping failed')
        common=set(allkeys);drop=set(); records=[]
        for r in rows:
            p=b.readpdb(r['native_pdb']); ph,pa=b.roles(r,'pred');m=keymap(result['mapping'][r['model']]); pk=set(b.make_keys(p,ph+pa));pag=set(b.make_keys(p,pa));pab=pk-pag
            need(set(m)==pk and {m[k] for k in pag}==agkeys and {m[k] for k in pab}<=abkeys,'Mapped chain roles mismatch')
            need(all(p[k[0]][k[1]]['name']==ref[m[k][0]][m[k][1]]['name'] for k in pag),'Antigen residue names differ')
            common &= set(m.values());drop.update(m[k] for k in pk if 'O' not in p[k[0]][k[1]]['atoms']);records.append((r,p,m,pab,pag))
        drop.update(k for k in allkeys if 'O' not in ref[k[0]][k[1]]['atoms'])
        need(agkeys<=common,'Antigen coverage differs')
        # Match all observed backbone atoms common across all models; exact benchmark fit.
        # v3 worker also checks missing O in each model's run reference; incorporate its coverage.
        cov=result['coverage']; expected_o=int(cov.get('n_common_O_excluded',0));
        if expected_o:
            excluded=set(str(cov.get('excluded_O_reference_residues','')).split(';'))
            drop.update(k for k in common if f'{k[0]}:{k[1][0]}{k[1][1]}' in excluded)
        need(len(drop&common)==expected_o,'Common O mask differs from original mapping result')
        outcase=a.out/'aligned'/tag; panels={m:[] for m in MODELS}
        if not a.check_only:
            outcase.mkdir(parents=True,exist_ok=True)
            ident={k:k for k in allkeys};write_bb(outcase/'reference.pdb',ref,allkeys,ident,np.eye(3),np.zeros(3))
            jsonwrite(outcase/'verified_mapping.json',result['mapping'])
        for r,p,m,pab,pag in records:
            keys=sorted(pag); pair=[(k,n) for k in keys for n in BB if not(n=='O' and m[k] in drop)]
            x=np.array([atom(p,k,n) for k,n in pair]);z=np.array([atom(ref,m[k],n) for k,n in pair]); R,T=b.fit(x,z)
            need(np.isfinite(R).all() and np.isclose(np.linalg.det(R),1.,atol=1e-6),'Invalid rotation')
            bbpair=[(k,n) for k in sorted(pab) if m[k] in common for n in BB if not(n=='O' and m[k] in drop)]
            xb=np.array([atom(p,k,n) for k,n in bbpair]);zb=np.array([atom(ref,m[k],n) for k,n in bbpair]); value=rms(xb@R+T,zb)
            old=float(sr.loc[(r['model'],r['candidate_id']),'ab_bb_rmsd_ag_aligned_A']);need(abs(value-old)<1e-5,f"Antigen-aligned Ab RMSD differs from frozen score {r['candidate_id']}: {value} vs {old}")
            file=outcase/f"{r['model']}_{int(r['candidate_index']):02d}.pdb"
            if not a.check_only:write_bb(file,p,pab|pag,m,R,T)
            panels[r['model']].append(str(file));audit.append(dict(case=tag,model=r['model'],candidate_id=r['candidate_id'],antigen_fit_atoms=len(pair),antigen_fit_rmsd_A=rms(x@R+T,z),recomputed_Ab_RMSD_A=value,frozen_Ab_RMSD_A=old,abs_difference_A=abs(value-old),rotation=R.tolist(),translation=T.tolist(),aligned_pdb=str(file)))
        specs.append(dict(case=tag,sample_id=sid,ref=str(outcase/'reference.pdb'),ab_chains=ah,ag_chains=ag,epitope=[(k[0],k[1][0]+k[1][1]) for k in sorted(epitope)],panels=panels))
        print(f'[PASS] {sid}: 30 mappings, antigen fit and frozen Ab RMSD match; antigen residues={len(agkeys)}, epitope={len(epitope)}')
    if not a.check_only:
        pd.DataFrame(audit).to_csv(a.out/'alignment_qc.csv',index=False);summ.to_csv(a.out/'Fig3_source_data.csv',index=False);jsonwrite(a.out/'render_manifest.json',dict(inputs_sha256=hashes,fit='common observed antigen N/CA/C/O; entire complex transformed; no outlier rejection',cases=specs,antigen_representation=a.antigen,dpi=a.dpi))
    return specs,summ

def render(a,specs):
    import pymol2
    from PIL import Image
    paneldir=a.out/'panels';paneldir.mkdir(exist_ok=True)
    # Figure layout: 178 mm x 142 mm, 54 mm x 49 mm per render; true pixels.
    w=round(54/25.4*a.dpi); h=round(49/25.4*a.dpi)
    images={}; views={}; versions={}
    for spec in specs:
        with pymol2.PyMOL() as pm:
            c=pm.cmd;versions['pymol']=list(c.get_version());c.bg_color('white');c.set('orthoscopic',1);c.set('ray_opaque_background',1);c.set('ray_shadows',0);c.set('antialias',2);c.set('specular',0.15);c.set('max_threads',a.threads);c.set('cartoon_fancy_helices',1)
            c.set_color('native_gray',[.16,.16,.16]);c.set_color('ag_gray',[.72,.74,.76]);c.set_color('epitope_gold',[1.,.40,.04])
            c.load(spec['ref'],'ref'); ab=' or '.join(f'chain {x}' for x in spec['ab_chains']); ag=' or '.join(f'chain {x}' for x in spec['ag_chains']);
            c.create('native_ab',f'ref and ({ab})');c.create('native_ag',f'ref and ({ag})');c.delete('ref');c.hide('everything','all');c.show('cartoon','native_ab');c.color('native_gray','native_ab');c.set('cartoon_transparency',.12,'native_ab');c.color('ag_gray','native_ag')
            if a.antigen=='surface': c.show('surface','native_ag');c.set('surface_quality',1)
            elif a.antigen=='mesh':
                c.show('mesh','native_ag')
                c.set('mesh_width',1.0,'native_ag')
                c.set('mesh_radius',.045,'native_ag')
                c.set('mesh_color','ag_gray','native_ag')
                c.set('surface_solvent',0)
                c.set('surface_quality',1)
            else:c.show('cartoon','native_ag')
            epi=' or '.join(f'(chain {ch} and resi {resi})' for ch,resi in spec['epitope']);c.color('epitope_gold',f'native_ag and ({epi})')
            ep_sel=f'native_ag and ({epi})'
            need(c.count_atoms(ep_sel)>0,'Empty epitope selection')
            if a.antigen=='mesh':
                c.show('surface',ep_sel)
                c.set('surface_color','epitope_gold','native_ag')
                c.set('transparency',0.,'native_ag')
            elif a.antigen=='cartoon':c.show('spheres',f'native_ag and name CA and ({epi})');c.set('sphere_scale',.36,'native_ag')
            names={};allnames=[]
            for model,files in spec['panels'].items():
                name='aw' if model=='AbWeave' else 'da' if model=='DiffAb' else 'dm'; rgb=[int(COLORS[model][i:i+2],16)/255 for i in (1,3,5)];c.set_color(name+'_color',rgb);names[model]=[]
                for i,p in enumerate(files):
                    ob=f'{name}_{i:02d}';c.load(p,ob);c.remove(f'{ob} and not ({ab})');c.hide('everything',ob);c.show('cartoon',ob);c.color(name+'_color',ob);c.set('cartoon_transparency',.58,ob);names[model].append(ob);allnames.append(ob)
            # Use a single camera fitted to the union of ALL candidates, no per-model zoom.
            c.viewport(w,h)
            c.orient(f'native_ab or ({ep_sel})')
            if spec['case']=='A_typical':
                c.turn('y',18)
                c.turn('x',-10)
            else:
                c.turn('y',28)
                c.turn('x',-15)
                c.turn('z',5)
            c.zoom('all',buffer=5,complete=1)
            view=c.get_view()
            views[spec['case']]=list(view)
            for model in MODELS:
                for ob in allnames:c.disable(ob)
                for ob in names[model]:c.enable(ob)
                c.set_view(view);c.rebuild();p=paneldir/f"{spec['case']}_{model}.png";c.png(str(p),width=w,height=h,dpi=a.dpi,ray=1,quiet=1)
                with Image.open(p) as im:need(im.size==(w,h),f'Unexpected ray output dimensions {p}')
                images[(spec['case'],model)]=p
                if a.sessions:c.save(str(paneldir/f"{spec['case']}_{model}.pse"))
                print('[RAY]',p,flush=True)
    jsonwrite(a.out/'camera_views.json',views);jsonwrite(a.out/'software_versions.json',dict(versions,python=sys.version,numpy=np.__version__,pandas=pd.__version__));return images

def assemble(a,images,summ):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
    fw,fh=178,142;fig=plt.figure(figsize=(fw/25.4,fh/25.4),facecolor='white')
    for j,model in enumerate(MODELS):fig.text((7+54/2+j*57)/fw,1-4/fh,model,ha='center',va='center',weight='bold',fontsize=10,color=COLORS[model])
    for i,(tag,sid) in enumerate(CASES.items()):
        ytop=9+i*64;fig.text(2/fw,1-ytop/fh,f'{"AB"[i]}  {sid.split("_")[1][-4:].upper()}  |  {"Typical case" if i==0 else "Challenging case"}',weight='bold',fontsize=9,va='top')
        for j,m in enumerate(MODELS):
            x=7+57*j;y=ytop+5;ax=fig.add_axes([x/fw,1-(y+49)/fh,54/fw,49/fh]);
            with Image.open(images[(tag,m)]) as im:ax.imshow(np.asarray(im.convert('RGB')),interpolation='none')
            ax.axis('off');r=summ[(summ.case==tag)&(summ.model==m)].iloc[0]
            text=(f"Fnat {r.fullref_ca8_fnat_mean:.3f} ± {r.fullref_ca8_fnat_std:.3f}   F1 {r.fullref_ca8_contact_f1_mean:.3f} ± {r.fullref_ca8_contact_f1_std:.3f}\n"
                  f"iRMSD {r.irmsd_bb_A_mean:.2f} ± {r.irmsd_bb_A_std:.2f} Å   Clashes {r.raw_backbone_clashes_mean:.1f}")
            fig.text((x+27)/fw,1-(y+49.1)/fh,text,ha='center',va='top',fontsize=6.5,linespacing=1.25)
    handles=[Line2D([0],[0],color='#b8bdc2',lw=2,label='Reference antigen (backbone)'),Line2D([0],[0],color='#ff660a',lw=5,label='Native epitope'),Line2D([0],[0],color='#292929',lw=3,label='Native antibody')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.006),ncol=3,frameon=False,fontsize=7)
    fig.savefig(a.out/'Fig3.pdf',dpi=a.dpi);fig.savefig(a.out/'Fig3_preview.png',dpi=300)
    # PIL LZW; do not enlarge a lower-resolution ray image to claim more detail.
    fig.savefig(a.out/'Fig3_full.png',dpi=a.dpi);plt.close(fig)
    with Image.open(a.out/'Fig3_full.png') as im: im.convert('RGB').save(a.out/'Fig3.tif',compression='tiff_lzw',dpi=(a.dpi,a.dpi))
    (a.out/'Fig3_full.png').unlink()
    with Image.open(a.out/'Fig3.tif') as im:
        need(im.mode=='RGB' and all(abs(x-a.dpi)<.1 for x in im.info['dpi']),'TIFF metadata mismatch'); need(abs(im.width/a.dpi*25.4-fw)<=25.4/a.dpi+1e-6 and abs(im.height/a.dpi*25.4-fh)<=25.4/a.dpi+1e-6,'TIFF size mismatch'); jsonwrite(a.out/'Fig3_format.json',dict(pixels=list(im.size),dpi=list(map(float,im.info['dpi'])),mode=im.mode,compression=im.info.get('compression'),width_mm=im.width/a.dpi*25.4,height_mm=im.height/a.dpi*25.4))
    print('[PASS] Fig3 TIFF dimensions and DPI verified')
    note={
        'mesh':'backbone-atom mesh with an opaque surface highlighting native-contact residues (not a full-atom molecular surface)',
        'surface':'backbone-atom surface (not a full-atom molecular surface)',
        'cartoon':'backbone cartoon with native epitope Cα markers'
    }[a.antigen]
    (a.out/'caption.txt').write_text(f'Figure 3. Representative structural redesign cases from the common950 benchmark. A, typical case (8VRA, chains E/D); B, challenging case (5V6L, chains H/L). All ten predicted antibody backbones for each method are superposed after rigid alignment of the corresponding antigen backbone atoms to the same experimental reference. Gray denotes the native antibody and reference antigen; orange denotes antigen residues with native antibody Cα contacts within 8 Å. The reference antigen is displayed as a {note}. Values are within-target means ± sample SD (n=10), except raw cross-interface backbone clashes, which are means. iRMSD retains the original benchmark definition; it is not the antigen-fit RMSD.\nAlt text: Six panels compare all ten predicted antibody backbones for three methods in a typical and challenging target against a common reference antigen and native antibody. Each panel lists native contact recovery, contact F1, interface RMSD and backbone clashes.\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/data/lis/xabgen_v2'));p.add_argument('--cases',type=Path);p.add_argument('--out',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--runner',type=Path);p.add_argument('--check-only',action='store_true');p.add_argument('--dpi',type=int,default=1200);p.add_argument('--threads',type=int,default=4);p.add_argument('--antigen',choices=['cartoon','surface','mesh'],default='mesh');p.add_argument('--sessions',action='store_true');a=p.parse_args();need(a.dpi in (350,600,1200),'Choose DPI 350, 600 or 1200');need(a.threads>0,'Invalid threads');a.out=(a.out or a.root/'outputs/bioinformatics_revision/representative_cases_v1/Fig3_render').resolve()
    if not a.check_only:need(not a.out.exists() or not any(a.out.iterdir()),f'Output already exists: {a.out}; use --out NEW_DIRECTORY');a.out.mkdir(parents=True,exist_ok=True)
    specs,summ=prepare(a)
    if a.check_only:print('[PASS] 60/60 verified; no output written');return
    images=render(a,specs);assemble(a,images,summ);print('[DONE]',a.out)
if __name__=='__main__':main()
