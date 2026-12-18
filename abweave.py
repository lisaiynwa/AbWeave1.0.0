#!/usr/bin/env python3
"""Portable single-template AbWeave workflow. Existing scientific engines are unchanged."""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
REPO=Path(__file__).resolve().parent
BUNDLE=REPO/'scripts/custom_pdb'

def need(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def run(py,script,args,denied=(),extra_env=None):
    env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTHONNOUSERSITE']='1';env.update(extra_env or {});env['PATH']=str(Path(py).parent)+os.pathsep+env.get('PATH','')
    cmd=[str(py),'-u','-I',str(REPO/'portable_exec.py'),str(script),json.dumps([str(x) for x in denied]),*map(str,args)]
    print('[RUN]',Path(script).name,flush=True);subprocess.run(cmd,check=True,cwd=REPO,env=env)
def exe(p):return Path(p).resolve(strict=True)
def deny_args(a):return sum((['--deny-root',str(p)] for p in a.deny_root),[])
def checked(p,deny):
    p=Path(p).resolve();need(not any(p.is_relative_to(Path(x).resolve()) for x in deny),'Denied source path: '+str(p));return p

def prepare(a,out):
    import importlib.util
    from Bio.PDB import PDBParser, MMCIFParser, PDBIO, Select
    from Bio.PDB.Polypeptide import is_aa
    import torch
    import pandas as pd
    import numpy as np
    src=checked(a.pdb,a.deny_root);need(src.is_file(),'Input missing')
    sid=a.sample_id;need(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',sid) is not None,'Unsafe sample ID')
    ag=a.antigen.replace(';',',').split(',');chains=[a.heavy,a.light,*ag]
    need(all(re.fullmatch(r'[A-Za-z0-9]',c) for c in chains) and len(set(chains))==len(chains),'Distinct single-character author chain IDs required')
    need(not out.exists(),'New prepare output required');out.mkdir(parents=True)
    dest=out/'input.pdb'
    spec=importlib.util.spec_from_file_location('template_converter',REPO/'prepare_allatom_example.py');conv=importlib.util.module_from_spec(spec);spec.loader.exec_module(conv)
    if src.suffix.lower() in ('.cif','.mmcif'):
        conversion=conv.convert_mmcif(src,dest,chains)
    else:
        need(src.suffix.lower() in ('.pdb','.ent'),'Only PDB/mmCIF supported')
        st=PDBParser(QUIET=True,PERMISSIVE=False).get_structure('input',str(src));models=list(st.get_models());need(len(models)==1,'Exactly one model required');need(set(chains)<=set(c.id for c in models[0]),'Requested chain absent')
        class Selected(Select):
            def accept_chain(self,c):return int(c.id in chains)
        io=PDBIO();io.set_structure(st);io.save(str(dest),select=Selected());conversion={'source_format':'PDB','selected_chains':chains}
    st=PDBParser(QUIET=True,PERMISSIVE=False).get_structure('selected',str(dest));model=next(st.get_models());need(all(any(is_aa(r) and 'CA' in r for r in model[c]) for c in chains),'Missing protein chain')
    # Canonicalize chain IDs for the legacy OAS scorer and custom preprocessing.
    # Preserve author-to-local mapping; no residue numbering changes.
    alphabet=[c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789' if c not in ('H','L')]
    need(len(ag)<=len(alphabet),'Too many protein chains for PDB')
    author_map=dict(zip(chains,['H','L',*alphabet[:len(ag)]]))
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Model import Model
    from Bio.PDB.Structure import Structure
    normalized=Structure('normalized');nm=Model(0);normalized.add(nm)
    for old,new in author_map.items():
        c=model[old].copy();c.detach_parent();c.id=new;nm.add(c)
    io=PDBIO();io.set_structure(normalized);io.save(str(dest))
    chk=PDBParser(QUIET=True,PERMISSIVE=False).get_structure('check',str(dest));cm=next(chk.get_models())
    for old,new in author_map.items():
        def records(c):
            return {(r.id,r.resname,a.name,a.altloc):np.asarray(a.coord,float) for r in c.get_unpacked_list() for a in r.get_unpacked_list()}
        before,after=records(model[old]),records(cm[new]);need(before.keys()==after.keys() and max(np.linalg.norm(before[k]-after[k]) for k in before)<=0.002,'Chain normalization altered atoms: '+old)
    with (out/'chain_mapping.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['author_chain','normalized_chain']);w.writerows(author_map.items())
    cfg=out/'sample_config.csv' 
    with cfg.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['index','sample_id','pdb_path','rep_heavy_chain','rep_light_chain','antigen_chains','pdb_id','heavy_seq','light_seq']);w.writerow([0,sid,str(dest),'H','L',';'.join(author_map[x] for x in ag),sid,'',''])
    cache=checked(a.esm_cache,a.deny_root);cache.mkdir(parents=True,exist_ok=True)
    hub=checked(a.torch_home,a.deny_root);hub.mkdir(parents=True,exist_ok=True)
    env={'TORCH_HOME':str(hub),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    py=exe(a.prep_python or sys.executable)
    M=out/'00_manifest/custom_pdb_manifest.csv';N=out/'01_numbered';G=out/'02_graph';P=out/'03_pt_base';E=out/'04_pt_esm2';F=out/'05_pt_final';M.parent.mkdir()
    steps=[('prepare_custom_pdb_manifest_v1.py',['--input_csv',cfg,'--out_csv',M]),('build_sabdab2_numbering_and_regions_inference.py',['--input_csv',M,'--out_dir',N,'--scheme','imgt','--split_col','split','--sample_id_col','sample_id','--heavy_seq_col','heavy_seq','--light_seq_col','light_seq','--inference_only','--overwrite']),('build_graph_metadata_precomputed_v3_inference.py',['--input_csv',N/'sabdab_numbered_regions_with_split.csv','--out_dir',G,'--split_col','split','--sample_id_col','sample_id','--spatial_cutoff','10.0','--interface_cutoff','10.0','--min_chain_identity','0.95','--min_annotation_coverage','0.95','--annotation_span_policy','anarci','--min_cdr_full_bb_fraction','1.0','--min_cdr_antigen_contacts','1','--failure_policy','strict','--inference_only','--overwrite']),('build_pt_dataset_v3_inference.py',['--input_jsonl',G/'graph_metadata.jsonl','--out_dir',P,'--inference_only','--overwrite']),('add_esm2_features_v3.py',['--input_dir',P,'--output_dir',E,'--cache_dir',cache,'--model_name','esm2_t33_650M_UR50D','--device',a.esm_device,'--max_tokens_per_batch','4096','--storage_dtype','float16','--overwrite']),('add_epitope_features_v3.py',['--input_dir',E,'--output_dir',F,'--cutoff','5.0','--distance_clip','20.0','--epitope_source','all_antibody','--overwrite']),('audit_graph_dataset_v3_inference.py',['--dataset_root',F,'--graph_jsonl',G/'graph_metadata.jsonl','--require_esm2','--require_epitope','--allowed_sources','custom','--inference_only'])]
    for name,args in steps:run(py,BUNDLE/name,args,a.deny_root,env)
    pt=F/'test'/f'{sid}.pt';need(pt.is_file() and len(list((F/'test').glob('*.pt')))==1,'Expected exactly one test graph')
    d=torch.load(pt,map_location='cpu',weights_only=False);mask=d['node_mask_design'].bool();roles=d['chain_role_ids'];feat=d['node_epitope_feat'];ep=d['epitope_mask'].bool()
    need(str(d['sample_id'])==sid and mask.any() and ep.any(),'Graph identity/design/epitope check');need((roles[ep]==2).all() and (roles[mask]<=1).all(),'Role violation');need(feat.shape==(len(mask),4) and torch.isfinite(feat).all() and not feat[mask].any(),'Epitope features invalid')
    # Optional explicit author residue list; preserve fixed-framework contact feature and native supervision fields.
    if a.epitope:
        epfile=checked(a.epitope,a.deny_root);q=pd.read_csv(epfile,dtype=str,keep_default_na=False);need(set(['chain','resseq','icode'])<=set(q),'Epitope CSV requires chain,resseq,icode');wanted=[(author_map[r.chain.strip()],str(int(r.resseq)),r.icode.strip()) for r in q.itertuples()];need(wanted and len(wanted)==len(set(wanted)),'Empty/duplicate epitope')
        def ic(v):
            v=str(v.item() if hasattr(v,'item') else v).strip();return '' if v in ('0','','32') else chr(int(v)) if v.isdigit() else v
        keys=[(str(c).strip(),str(int(r)),ic(i)) for c,r,i in zip(d['node_chain_id_str'],d['node_resseq'],d['node_icode'])];need(len(set(keys))==len(keys),'Graph residue keys not unique');by={k:i for i,k in enumerate(keys)};need(set(wanted)<=set(by),'Requested epitope not in graph: '+str(set(wanted)-set(by)));ids=[by[k] for k in wanted];need((roles[ids]==2).all(),'Epitope must contain antigen residues only')
        ep=torch.zeros_like(ep);ep[ids]=True;pos=d['node_pos'].float();need(torch.isfinite(pos).all(),'Nonfinite original node coordinates');dist=torch.cdist(pos,pos[ids]).min(dim=1).values
        f=feat.clone();f[:,0]=ep.float();f[:,2]=dist.clamp(0,20)/20;f[mask]=0
        d['epitope_mask']=ep;d['node_epitope_feat']=f;d['node_epitope_feat_masked']=f.clone();d['node_epitope_distance']=dist[:,None];d.setdefault('meta',{}).update(epitope_source='user_explicit_author_residue_list',epitope_input_design_rows_zero=True);torch.save(d,pt)
        # Repeat original audit against the modified graph; no silent fallback to native epitope.
        run(py,BUNDLE/steps[-1][0],steps[-1][1],a.deny_root,env)
    run(sys.executable,REPO/'prepare_allatom_example.py',['--graph',pt,'--template',dest,'--out',out/'allatom'],a.deny_root)
    dump(out/'prepare_qc.json',{'status':'PASS_PREPARE_CHECKS','sample_id':sid,'graph_sha256':sha(pt),'source_sha256':sha(src),'conversion':conversion,'author_to_normalized_chain':author_map,'n_nodes':len(mask),'n_design':int(mask.sum()),'n_epitope':int(ep.sum()),'epitope_source':'user_explicit' if a.epitope else 'template_all_antibody_5A','source_scripts':{n:sha(BUNDLE/n) for n,_ in steps}})
    print('[PASS] prepare',pt,flush=True);return F,out/'allatom/template_map.csv'

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='task',required=True)
    for name in ('prepare','pipeline'):
        q=sub.add_parser(name);q.add_argument('--pdb',required=True,type=Path);q.add_argument('--sample-id',default='custom01');q.add_argument('--heavy',required=True);q.add_argument('--light',required=True);q.add_argument('--antigen',required=True,help='Comma-separated author chain IDs');q.add_argument('--epitope',type=Path,help='Experimental explicit author chain,resseq,icode CSV; default template contact epitope');q.add_argument('--out',required=True,type=Path);q.add_argument('--prep-python',type=Path);q.add_argument('--esm-cache',required=True,type=Path);q.add_argument('--torch-home',required=True,type=Path);q.add_argument('--esm-device',default='cuda',choices=['cpu','cuda']);q.add_argument('--deny-root',type=Path,action='append',default=[])
        if name=='pipeline':
            q.add_argument('--archive',required=True,type=Path);q.add_argument('--atom-python',required=True,type=Path);q.add_argument('--atom-lib',type=Path);q.add_argument('--device',default='cuda',choices=['cpu','cuda']);q.add_argument('--draws',type=int,default=100);q.add_argument('--mc-passes',type=int,default=20);q.add_argument('--workers',type=int,default=4);q.add_argument('--refine-platform',default='CPU',choices=['CPU','CUDA','Reference']);q.add_argument('--stage1-iters',type=int,default=20);q.add_argument('--stage2-iters',type=int,default=40);q.add_argument('--ph',type=float,default=7.)
    for name in ('generate','refine','reproduce','audit-dev4'):
        q=sub.add_parser(name,add_help=False);q.add_argument('args',nargs=argparse.REMAINDER)
    # Forward existing interfaces untouched, including --help.
    if len(sys.argv)>1 and sys.argv[1] in ('generate','refine','reproduce','audit-dev4'):
        name=sys.argv[1];target={'generate':'run.py','refine':'run_allatom.py','reproduce':'reproduce_results.py','audit-dev4':'audit_dev4.py'}[name];extra=['generate'] if name=='generate' else [];subprocess.run([sys.executable,'-I',str(REPO/target),*extra,*sys.argv[2:]],check=True);return
    a=p.parse_args();out=checked(a.out,a.deny_root)
    if a.task=='prepare':prepare(a,out);return
    need(a.draws>=a.mc_passes>0 and a.draws%a.mc_passes==0,'Draw count must be divisible by MC passes');need(not out.exists(),'New pipeline directory required');out.mkdir(parents=True);ds,mp=prepare(a,out/'prepare')
    run(sys.executable,REPO/'run.py',['generate','--archive',a.archive.resolve(),'--dataset-root',ds,'--sample-ids',a.sample_id,'--out',out/'generate','--device',a.device,'--protocol','fair100','--stage','all','--mc-passes',a.mc_passes,'--raw-draws',a.draws,*deny_args(a)],a.deny_root)
    env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    if a.atom_lib:env['LD_LIBRARY_PATH']=str(a.atom_lib.resolve())
    if a.refine_platform=='CPU':env['CUDA_VISIBLE_DEVICES']=''
    run(exe(a.atom_python),REPO/'run_allatom.py',['--candidate-csv',out/'generate/sample_level_designs_with_structure.csv','--dataset-root',ds,'--template-map',mp,'--out',out/'refine','--platform',a.refine_platform,'--workers',a.workers,'--stage1-iters',a.stage1_iters,'--stage2-iters',a.stage2_iters,'--ph',a.ph,*deny_args(a)],a.deny_root,env)
    import pandas as pd
    st=pd.read_csv(out/'generate/sample_level_designs_with_structure.csv');raw=pd.read_csv(out/'generate/sample_level_designs.csv');r=pd.read_csv(out/'refine/structure_pipeline_summary.csv');need(len(raw)==a.draws and len(st)==len(r)>0 and set(st.backbone_key)==set(r.backbone_key) and r.openmm_status.eq('success').all(),'Pipeline candidate identity/count failure');dump(out/'pipeline_qc.json',{'status':'PASS_PIPELINE','raw_draws':len(raw),'unique_structures':len(r),'scope':'single custom template; not experimental validation'});print('[PASS] pipeline')
if __name__=='__main__':main()
