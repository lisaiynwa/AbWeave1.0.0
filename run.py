#!/usr/bin/env python3
"""Portable AbWeave entry point for preprocessed graph tensors."""
import argparse, csv, hashlib, json, os, runpy, sys
from pathlib import Path

REPO=Path(__file__).resolve().parent
EXAMPLE_ID='pdb_000010op_M_N'
FULL_SHA='b2f6f87078e551518a21ab5bee37254dcccf5291d48f51bb196102397d8c54a0'

def check(x,msg):
    if not x:raise RuntimeError(msg)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def csvrows(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['example','generate','engine-help'])
    p.add_argument('--archive',type=Path,help='Extracted archive directory containing weights/, dataset/, outputs/')
    p.add_argument('--dataset-root',type=Path,help='Preprocessed dataset containing test/, train/ or val/')
    p.add_argument('--checkpoint',type=Path,help='Trusted local model checkpoint; default archive/weights/full.pt')
    p.add_argument('--prior',type=Path,help='Training-only OAS prior JSON; default archive prior')
    p.add_argument('--out',type=Path,help='New output directory')
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--sample-ids',help='Comma-separated sample IDs or an ID list file')
    p.add_argument('--split',default='test',choices=['train','val','test'])
    p.add_argument('--protocol',default='fair100',choices=['fair100','mc50000_top100'])
    p.add_argument('--stage',default='all',choices=['sample','structure','all'])
    p.add_argument('--selected-csv',type=Path,help='Existing selected table for structure-only inference')
    p.add_argument('--max-inputs',type=int,default=0)
    p.add_argument('--mc-passes',type=int,default=20)
    p.add_argument('--raw-draws',type=int,default=None)
    p.add_argument('--temperature',type=float,default=2.0)
    p.add_argument('--sample-seed',type=int,default=2026)
    p.add_argument('--deny-root',type=Path,action='append',default=[],help='Internal test: fail on attempted Python file access into an original research tree')
    a=p.parse_args()
    # Ignore caller PYTHONPATH; use python -I for an isolated interpreter as documented.
    sys.path[:0]=[str(REPO/'scripts'),str(REPO/'scripts/inference'),str(REPO)]
    os.chdir(REPO)
    forbidden=[x.resolve() for x in a.deny_root]
    def guard(event,args):
        if event not in ('open','os.listdir','os.scandir','os.chdir'):return
        if not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        try:q=Path(os.fsdecode(args[0])).resolve()
        except (OSError,ValueError):return
        if any(q.is_relative_to(x) for x in forbidden):raise PermissionError('Original research path access denied: '+str(q))
    if forbidden:sys.addaudithook(guard)
    engine=REPO/'scripts/inference/infer_xabgen_v35_mc_protocols.py'
    check(engine.is_file(),'Missing frozen inference entry point')
    if a.task=='engine-help':
        sys.argv=[str(engine),'--help'];runpy.run_path(str(engine),run_name='__main__');return
    check(a.archive is not None and a.out is not None,'--archive and --out required')
    arc=a.archive.resolve();out=a.out.resolve();check(not out.exists(),'Output directory exists')
    ck=(a.checkpoint or arc/'weights/full.pt').resolve();prior=(a.prior or arc/'dataset/processed/oas_prior_strict_train/oas_chain_prior_train.json').resolve()
    check(ck.is_file() and prior.is_file(),'Checkpoint/prior missing')
    if a.checkpoint is None:check(digest(ck)==FULL_SHA,'Frozen full.pt hash mismatch')
    if a.task=='example':
        check(a.checkpoint is None and a.prior is None and a.dataset_root is None and a.selected_csv is None,'Example uses only frozen inputs')
        ds=REPO/'examples/input';sid=EXAMPLE_ID;split='test';protocol='fair100';stage='all';mc=20;draws=100;temp=2.0;seed=2026;maximum=1
    else:
        check(a.dataset_root is not None,'--dataset-root required for generate')
        ds=a.dataset_root.resolve();sid=a.sample_ids;split=a.split;protocol=a.protocol;stage=a.stage;mc=a.mc_passes;draws=a.raw_draws if a.raw_draws is not None else (100 if protocol=='fair100' else 50000);temp=a.temperature;seed=a.sample_seed;maximum=a.max_inputs
    check((ds/split).is_dir(),'Missing graph split: '+str(ds/split))
    check(mc>0 and draws>0 and temp>0,'Invalid sampling configuration')
    import torch
    if a.device=='cuda':check(torch.cuda.is_available(),'CUDA not available; install compatible GPU build or use --device cpu')
    original=torch.nn.Module.load_state_dict;loads=[]
    allowed={f'{head}.{layer}.{param}' for head in ('dev4_head','thera_dev4_head') for layer in (0,3) for param in ('weight','bias')}
    def audited(self,*args,**kwargs):
        r=original(self,*args,**kwargs)
        if self.__class__.__name__=='JointSeqStructTransformerV35':
            missing=list(r.missing_keys);unexpected=list(r.unexpected_keys);loads.append(dict(missing=missing,unexpected=unexpected))
            check(not missing and set(unexpected)<=allowed,'Core model weight mismatch: '+repr(loads[-1]))
        return r
    torch.nn.Module.load_state_dict=audited
    argv=[str(engine),'--protocol',protocol,'--stage',stage,'--split',split,'--dataset_root',str(ds),'--checkpoint',str(ck),'--oas_prior_json',str(prior),'--output_dir',str(out),'--device',a.device,'--mc_passes',str(mc),'--raw_draws',str(draws),'--temperature',str(temp),'--top_k','0','--top_p','1.0','--sample_seed',str(seed)]
    if sid:argv+=['--sample_ids',sid]
    if maximum:argv+=['--max_inputs',str(maximum)]
    if a.selected_csv:argv+=['--selected_csv',str(a.selected_csv.resolve())]
    sys.argv=argv
    try:runpy.run_path(str(engine),run_name='__main__')
    finally:torch.nn.Module.load_state_dict=original
    # Verify that actual loaded model modules came from this repository.
    check(bool(loads),'No core model state-loading record captured')
    for name,m in list(sys.modules.items()):
        if name.split('.')[0] in {'models','utils','developability'}:
            f=getattr(m,'__file__',None)
            if f:check(Path(f).resolve().is_relative_to(REPO),'Nonportable module import: '+name)
    qc={'task':a.task,'checkpoint_sha256':digest(ck),'model_loading':loads,'python':sys.version.split()[0],'torch':torch.__version__,'device':a.device,'cuda_runtime':torch.version.cuda,'denied_research_roots_count':len(forbidden)}
    if a.task=='example':
        raw=csvrows(out/'sample_level_designs.csv');check(len(raw)==100,'Expected 100 raw draws')
        st=csvrows(out/'sample_level_designs_with_structure.csv');man=csvrows(out/'backbone_shard_manifest.csv');check(len(st)>0 and len(man)==len(st),'Missing structure records')
        keys={r['backbone_key'] for r in man};check(len(keys)==len(man),'Nonunique backbone keys')
        seen=set();n_tensors=0
        for f in sorted((out/'backbone_shards').glob('*.pt')):
            # Locally generated shard from the trusted engine; do not unpickle untrusted files.
            shard=torch.load(f,map_location='cpu',weights_only=False)
            check(isinstance(shard,dict),'Unexpected shard schema')
            for k,item in shard.items():
                check(k not in seen and isinstance(item,dict),'Duplicate/malformed backbone item');seen.add(k)
                for field in ('bb_coords_coarse','bb_coords_pred','node_pos_coarse','node_pos_pred'):
                    v=item[field];check(torch.is_tensor(v) and v.numel()>0 and torch.isfinite(v).all().item(),'Invalid coordinate tensor: '+field);n_tensors+=1
        check(keys==seen,'Manifest and shard identities disagree')
        qc.update(raw_draws=len(raw),structure_candidates=len(st),finite_coordinate_tensors=n_tensors,status='PASS_CORE_SMOKE')
        print('[PASS] 100 raw draws; verified structure IDs, finite coordinates and state loading')
    else:qc['status']='RUN_COMPLETED_CHECK_OUTPUTS'
    (out/'portable_run_qc.json').write_text(json.dumps(qc,indent=2)+'\n')
if __name__=='__main__':main()
