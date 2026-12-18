#!/usr/bin/env python3
"""Pure-Python integration checks; fake CLI is NOT Rosetta validation."""
import tempfile, os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import workflow as w
from collections import OrderedDict

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);p=root/'p.pdb';q=root/'q.pdb'
        res=[({'chain':c,'resseq':n,'role':role},{'name':'GLY','atoms':{an:np.array([n*3.8+i,y,0.]) for i,an in enumerate(w.BB)}}) for c,role,y in [('A','ab',0.),('B','ab',2.),('C','ag',4.)] for n in [1,2,3]]
        interface,nb,missing=w.canonical_pdb(res,p);assert interface=='AB_C' and not missing and not nb
        assert w.audit_output(p,p,interface)['backbone_max_delta_A']==0
        # deliberately altered backbone must fail
        text=p.read_text();first=text.splitlines()[0];q.write_text(text.replace(first,first[:30]+f'{4.000:8.3f}'+first[38:],1))
        try:w.audit_output(p,q,interface);raise AssertionError('drift accepted')
        except ValueError as e:assert 'backbone changed' in str(e)
        # packing output schema, mock CLI results, cached score, and target stats
        mp=root/'map.json';can=[dict(ref_chain=x['chain'],ref_resseq=str(x['resseq']),ref_icode='',**x) for x,r in res];maps=[dict(pred_chain=x['chain'],pred_resseq=str(x['resseq']),pred_icode='',reference_chain=x['chain'],reference_resseq=str(x['resseq']),reference_icode='') for x,r in res];w.write(mp,dict(canonical=can,mapping={m:maps for m in w.b.MODELS}));exe=root/'fake_rosetta';exe.write_text('#!/bin/sh\ncp input.pdb input_0001.pdb\nprintf "SCORE: total_score sep_dG_separated sep_dSASA_int sep_sc_value sep_packstat rigid_dG_separated description\\nSCORE: -10 -3 100 0.8 0.7 -4 input_0001\\n" > scores.sc\n');exe.chmod(0o755)
        base=dict(track='B',uid='candidate_0',sample_id='pdb_0000abcd_H_L',pdb_id='0000abcd',candidate_index='0',arm='AbWeave',source_path=str(p),source_sha256=w.sha(p),map_path=str(mp),map_sha256=w.sha(mp));proto=dict(timeout=10);job=(base,root/'scored',str(exe),'',proto);r=w.one(job);assert r['status']=='ok',r;assert r['interface_present']==1 and r['sep_dG_separated']==-3;assert w.one(job)==r
        t=pd.DataFrame([dict(r,arm=m,uid=f'{m}_{i}',candidate_index=str(i),interface_present=int(i!=9),sep_dG_separated=-3 if i!=9 else 0) for m in w.b.MODELS for i in range(10)]);w.report(t,root/'report','B');w.qc_summary(t,root/'report');z=pd.read_csv(root/'report/paired_statistics.csv');assert z.query("metric=='sep_dG_separated' and contrast=='AbWeave'").iloc[0]['mean']==-3;assert z.query("metric=='interface_present' and contrast=='AbWeave'").iloc[0]['mean']==.9
        # select unique PDB clusters deterministically
        ids=[f'pdb_{i:08d}_H_L' for i in range(20)]+[f'pdb_{i:08d}_A_B' for i in range(20)];sel=w.select(ids,10);assert len({x.split('_')[1] for x in sel})==10 and sel==w.select(ids,10)
        # E5 mask and same-sequence check with tiny mock tensors
        import torch
        raw=root/'raw.pt';torch.save({'example':True},raw);emap=root/'emap.json';ep=root/'pair.pt';token=[0,0,0];em=[True,False,False];coords=np.array([[[float(j*10+i),0,0] for i in range(4)] for j in range(3)],dtype=np.float32);w.write(emap,dict(raw_pt=str(raw),raw_sha256=w.sha(raw),tokens=token,offset=0,design_mask=em,ag_indices=[2],raw_ag_bb=coords[2:].tolist(),canonical=[dict(chain=c,resseq=1,role=role,node_index=j) for j,(c,role) in enumerate([('A','ab'),('B','ab'),('C','ag')])]))
        torch.save(dict(seq_uid='u',sample_id='s',candidate_seq='C',design_mask=torch.tensor(em),tokens_on=torch.tensor([1,0,0]),tokens_off=torch.tensor([99,0,0]),mask_token_id=99,bb_coords_pred_on=torch.tensor(coords),bb_coords_pred_off=torch.tensor(coords)),ep)
        er=dict(uid='u',sample_id='s',candidate_seq='C',arm='ON',source_path=str(ep),source_sha256=w.sha(ep),map_path=str(emap),map_sha256=w.sha(emap));on=w.e5_structure(er);off=w.e5_structure(dict(er,arm='OFF'));assert [z['name'] for x,z in on]==[z['name'] for x,z in off]==['CYS','ALA','ALA'];assert all(np.array_equal(a[1]['atoms']['CA'],b[1]['atoms']['CA']) for a,b in zip(on,off))
        print('[PASS] canonical PDB, backbone drift rejection, fake CLI/cache, conditional statistics, cluster pilot, E5 same-sequence export')
if __name__=='__main__':main()
