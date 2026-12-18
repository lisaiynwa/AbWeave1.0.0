#!/usr/bin/env python3
"""Strict full-state loading audit of a trusted AbWeave checkpoint; no model edits."""
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); repo=Path(__file__).resolve().parent
    import torch
    from torch import nn
    engine=repo/'scripts/inference/infer_xabgen_v35_mc_protocols.py'
    spec=importlib.util.spec_from_file_location('abweave_frozen_engine',engine)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    ck=torch.load(a.checkpoint,map_location='cpu')
    state=ck.get('model_state_dict',ck)
    model,cfg,steps=m.build_model_from_checkpoint(str(a.checkpoint),torch.device('cpu'),None,True)
    before=set(model.state_dict()); missing=before-set(state); extra=set(state)-before
    allowed={f'{head}.{layer}.{param}' for head in ('dev4_head','thera_dev4_head') for layer in (0,3) for param in ('weight','bias')}
    if missing or extra!=allowed:
        raise RuntimeError(f'Expected original eight auxiliary keys only; missing={missing}, extra={extra}')
    d=model.aa_emb.embedding_dim
    with torch.random.fork_rng(devices=[]):
        for name in ('dev4_head','thera_dev4_head'):
            setattr(model,name,nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(0.1),nn.Linear(d,4)))
    model.load_state_dict(state,strict=True);model.eval()
    loaded=model.state_dict()
    for k,v in state.items():
        if not torch.is_tensor(v) or loaded[k].shape!=v.shape or loaded[k].dtype!=v.dtype or not torch.equal(loaded[k],v):
            raise RuntimeError('Parameter not restored exactly: '+k)
    report={'status':'PASS_FULL_STATE_LOAD','checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),'original_unexpected_keys':sorted(extra),'missing':[],'unexpected':[],'parameter_tensors_verified':len(state),'auxiliary_tensor_shapes':{k:list(state[k].shape) for k in sorted(allowed)},'scope':'State loading only; no prediction calibration or generation equivalence claim.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
