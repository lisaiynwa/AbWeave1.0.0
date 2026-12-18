#!/usr/bin/env python3
"""Compare stored/native/masked ESM representations on frozen test graph nodes. No sequence design."""
import argparse,json,sys,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from audit import sha,jwrite

def main():
 p=argparse.ArgumentParser();p.add_argument('--graph-root',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True,help='exact graph_metadata.jsonl used for these PT files');p.add_argument('--esm-checkpoint',type=Path,required=True,help='local fair-esm esm2_t33_650M_UR50D.pt');p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=20);p.add_argument('--device',default='cuda:0');p.add_argument('--trusted-pt',action='store_true');a=p.parse_args();
 if not a.trusted_pt:p.error('only run on your trusted PT and ESM files; --trusted-pt required')
 import torch,esm
 a.out.mkdir(parents=True,exist_ok=False);torch.set_grad_enabled(False);files=sorted((a.graph_root/'test').glob('*.pt'));assert files and a.n>0;rng=np.random.default_rng(2026);chosen=[files[i] for i in sorted(rng.choice(len(files),min(len(files),a.n),replace=False))];samples=[];hashes={str(a.metadata):sha(a.metadata),str(a.esm_checkpoint):sha(a.esm_checkpoint)}
 for f in chosen:
  d=torch.load(f,map_location='cpu',weights_only=False);samples.append((f,d,str(d.get('sample_id',f.stem))));hashes[str(f)]=sha(f)
 want={s for _,_,s in samples};meta={}
 with a.metadata.open() as fp:
  for l in fp:
   g=json.loads(l);sid=str(g['sample_id']);
   if sid in want:
    if sid in meta:raise ValueError('duplicate metadata ID '+sid)
    meta[sid]=g
 # local weights only; fair-esm may require accompanying contact-regression file depending on model loader.
 model,alphabet=esm.pretrained.load_model_and_alphabet_local(str(a.esm_checkpoint));model=model.eval().to(a.device);convert=alphabet.get_batch_converter();layer=model.num_layers;rows=[]
 def emb(t,n):return model(t.to(a.device),repr_layers=[layer],return_contacts=False)['representations'][layer][0,1:n+1].detach().float().cpu()
 for f,d,sid in samples:
  try:
   nodes=meta[sid]['nodes'];mask=(d['node_mask_design'].bool()|d['cdr_mask'].bool());stored=d['node_plm_emb'].float();assert len(nodes)==len(mask)==len(stored);assert [str(n['chain_id']) for n in nodes]==list(map(str,d['node_chain_id_str']));assert [str(n.get('aa','X')) for n in nodes]==list(map(str,d['node_aa_str']))
   groups=defaultdict(list)
   for i,n in enumerate(nodes):groups[str(n['chain_id'])].append(i)
   for ch,ix in groups.items():
    m=mask[ix];fw=~m
    if not m.any() or not fw.any():continue
    seq=''.join(str(nodes[i].get('aa','X')) for i in ix);_,_,t=convert([(ch,seq)]);assert t.shape[1]==len(ix)+2
    tm=t.clone();tm[0,1:len(ix)+1][m]=alphabet.mask_idx
    native=emb(t,len(ix));masked=emb(tm,len(ix));old=stored[ix];
    def rmse(x,y):return float((x-y).square().mean().sqrt())
    rows.append(dict(sample_id=sid,chain_id=ch,n_mask=int(m.sum()),n_retained=int(fw.sum()),stored_native_rmse=rmse(old[fw],native[fw]),stored_masked_rmse=rmse(old[fw],masked[fw]),native_masked_rmse=rmse(native[fw],masked[fw]),native_masked_cosine=float(torch.nn.functional.cosine_similarity(native[fw],masked[fw],dim=-1).mean()),error=''))
  except Exception as e:rows.append(dict(sample_id=sid,error=repr(e)))
 d=pd.DataFrame(rows);d.to_csv(a.out/'esm_context_comparison.csv',index=False);jwrite(a.out/'input_sha256.json',hashes);print(d.to_string(index=False));print('REVIEW: stored≈native and native differs from masked is evidence of retained native-CDR contextual information. Not a measurement of AAR inflation; requires separate matched evaluation with masked embeddings and consistent training.')
if __name__=='__main__':main()
