#!/usr/bin/env python3
"""Independent official dyMEAN re-export of EXISTING final X/S, not a new sample.
Requires the original repository/version and a provenance index for saved tensors.
Run in original dyMEAN Python environment. No coordinate fitting or docking.
"""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',required=True);p.add_argument('--pilot',required=True);p.add_argument('--xs-index',required=True,help='sample_id,candidate_index,xs_pt,input_template,heavy_chain,light_chain,antigen_chains (JSON list),origin');p.add_argument('--out',required=True);a=p.parse_args()
    sys.path.insert(0,str(Path(a.repo).resolve()));from generate import to_cplx;from data.pdb_utils import AgAbComplex
    def read(f):
        with open(f,newline='') as h:return list(csv.DictReader(h))
    def sha(f):
        h=hashlib.sha256()
        with open(f,'rb') as inp:
            for chunk in iter(lambda:inp.read(1<<20),b''):h.update(chunk)
        return h.hexdigest()
    pilot={(r['sample_id'],r['candidate_index']):r for r in read(a.pilot)};idx=read(a.xs_index);lookup={(r['sample_id'],r['candidate_index']):r for r in idx};assert len(lookup)==len(idx) and len(pilot)==100 and set(pilot)<=set(lookup),'need exact 100 pilot XS records'
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);rows=[]
    for key,r in sorted(pilot.items()):
        t=lookup[key];f=Path(t['xs_pt']);z=torch.load(f,map_location='cpu',weights_only=False)
        assert z['sample_id']==key[0] and str(z['candidate_index'])==key[1],'saved X/S occurrence identity differs'
        assert t['origin'] in ['saved_final_XS_official_export','exact_replay_final_XS_official_export'],'must be actual final model.sample X/S'
        x=torch.as_tensor(z['X']);s=torch.as_tensor(z['S']);assert x.ndim==3 and x.shape[0]==s.numel() and x.shape[2]==3 and s.ndim==1 and torch.isfinite(x).all(),'invalid final X/S shape'
        template=t['input_template'];ref=AgAbComplex.from_pdb(template,t['heavy_chain'],t['light_chain'],json.loads(t['antigen_chains']),numbering='imgt',skip_epitope_cal=True)
        c=to_cplx(ref,x.tolist(),s.tolist());assert c.get_heavy_chain().get_seq()==r['heavy_seq'] and c.get_light_chain().get_seq()==r['light_seq'],'official output sequence differs from frozen occurrence'
        dest=out/(key[0]+'__'+key[1]+'.pdb');assert dest.resolve()!=Path(r['native_pdb']).resolve();c.to_pdb(str(dest));rows.append(dict(sample_id=key[0],candidate_index=key[1],official_pdb=str(dest),origin=t['origin'],xs_pt=str(f),xs_sha256=sha(f),input_template=template,input_template_sha256=sha(template)))
    with (out/'dymean_evidence.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('[PASS] independent official export; verify against existing PDBs:',out/'dymean_evidence.csv')
if __name__=='__main__':main()
