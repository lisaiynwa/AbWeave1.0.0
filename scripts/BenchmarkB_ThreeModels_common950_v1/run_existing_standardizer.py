#!/usr/bin/env python3
"""Reuse frozen 06 script. All outputs in a new directory; never edit originals."""
import argparse, subprocess, sys, json
from pathlib import Path
import pandas as pd
from benchmark_b import validate_manifest,need,KEY,MODELS,sha,csvwrite,atomwrite
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--manifest',required=True);p.add_argument('--standardizer',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--max-per-model',type=int,default=0);p.add_argument('--path-column',default='standardized_allatom_pdb');p.add_argument('--expected-targets',type=int,default=950)
a=p.parse_args();d=validate_manifest(a.manifest,a.expected_targets);ids=sorted(d.sample_id.unique())
if a.max_per_model:
    need(a.max_per_model%10==0 and 0<a.max_per_model<=len(ids)*10,'must select complete matched targets');ids=ids[:a.max_per_model//10]
d=d[d.sample_id.isin(ids)].sort_values(KEY);dst=Path(a.out).resolve();dst.mkdir(parents=True,exist_ok=True);src=Path(a.standardizer).resolve();need(src.is_file(),f'missing standardizer {src}');need(not (dst/'PASS.json').exists(),'output already validated')
protocol={'manifest_sha256':sha(a.manifest),'standardizer_sha256':sha(src),'sample':a.max_per_model,'path_column':a.path_column,'workers':a.workers,'backbone_tol_A':.001}
pp=dst/'protocol.json'
if pp.exists():need(json.loads(pp.read_text())==protocol,'existing standardizer protocol changed; use new output')
else:atomwrite(pp,protocol)
allrows=[]
for model in MODELS:
    q=d[d.model==model].copy();inp=dst/f'{model}_native.csv';out=dst/f'{model}_allatom.csv'
    if inp.exists():need(pd.read_csv(inp,dtype=str,keep_default_na=False).equals(q.reset_index(drop=True)),'existing split manifest differs')
    else:csvwrite(inp,q)
    cmd=[sys.executable,'-B','-u',str(src),'--manifest',str(inp),'--out-root',str(dst/'pdb'/model),'--out-manifest',str(out),'--workers',str(a.workers),'--backbone-tol-A','0.001','--resume','--stop-on-error']
    print('[RUN]',model,flush=True);subprocess.run(cmd,check=True);need(sha(src)==protocol['standardizer_sha256'],'standardizer changed midrun');x=pd.read_csv(out,dtype=str,keep_default_na=False)
    if 'model' not in x:x['model']=model
    need(set(KEY+['candidate_id',a.path_column])<=set(x),f'unknown standardizer output schema: {list(x)}; set --path-column explicitly after inspection');need(x.candidate_index.str.fullmatch(r'\d+').all(),'invalid candidate index');x['candidate_index']=x.candidate_index.astype(int).astype(str);need(not x.duplicated(KEY).any() and len(x)==len(q),'incomplete standardizer results');merged=q[KEY+['candidate_id']].merge(x[KEY+['candidate_id',a.path_column]],on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('_frozen','_completed'));need(merged._merge.eq('both').all() and merged.candidate_id_frozen.eq(merged.candidate_id_completed).all(),'standardizer changed identities');need(merged[a.path_column].map(lambda v:bool(v) and Path(v).is_file()).all(),'missing completed PDB');z=merged[KEY+[a.path_column]].rename(columns={a.path_column:'standardized_allatom_pdb'});allrows.append(z)
result=pd.concat(allrows,ignore_index=True);csvwrite(dst/'allatom_manifest.csv',result);atomwrite(dst/'PASS.json',dict(protocol=protocol,rows=len(result),targets=len(ids),manifest_sha256=sha(dst/'allatom_manifest.csv')));print('[PASS] standardizer manifest',dst/'allatom_manifest.csv',flush=True)
