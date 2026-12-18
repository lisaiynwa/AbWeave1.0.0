#!/usr/bin/env python3
"""Test mixed eligible/ineligible arms, source pairing, and target-weighted cluster statistics. No real model."""
from types import SimpleNamespace
import torch, numpy as np, pandas as pd
from e2_strict893 import chain_audit, raw_info, predict, validate_rows, cluster_ci

def raw(n,k):
    role=torch.tensor([0,1]+[2]*n); epi=torch.tensor([False,False]+[True]*k+[False]*(n-k)); pos=torch.zeros((n+2,3)); pos[:,0]=torch.arange(n+2)
    feat=torch.zeros((n+2,4)); feat[:,0]=epi.float()
    return dict(sample_id='s',node_pos=pos,chain_role_ids=role,epitope_mask=epi,node_epitope_feat=feat,node_mask_design=role==0,node_chain_id_str=['H','L']+['A']*n)

class Mock:
    AAS='ACDEFGHIKLMNPQRSTVWY'
    @staticmethod
    def seed_for(s,base,offset): return base+offset
    @staticmethod
    def choose_decoy(r,rng,overlap,sep): return np.array([7,8]),None,[]
    @staticmethod
    def construct_condition(r,v,c): return dict(r,condition=c)
    @staticmethod
    def forward_batch(model,b,prepare,device,seq_ids=None,k=16): return {'aa_logits':torch.zeros((len(b['node_pos']),20)), 'node_pos_pred':b['node_pos']},b
    @staticmethod
    def sampling_indices(z,k,temp,seed): return np.arange(k)[:,None]
    @staticmethod
    def coord_metrics(coord,r,true,condition,threshold): return dict(native_epi_recall_ca=.5,intended_epi_recall_ca=.25 if len(condition) else float('nan'))
    @staticmethod
    def js_divergence(a,b): return 0.

for n,k,eligible in [(10,2,1),(5,4,0)]:
    r=raw(n,k); ag,epi=raw_info(r,'s'); c=chain_audit(r,ag,epi,'s','p')[0]
    assert c['old_count_pass']==bool(eligible)
    assert c['count_feasible_10pct']==bool(eligible)
    row=SimpleNamespace(sample_id='s',pdb_id='p',eligible=eligible,chosen_epi_residue_indices='7;8' if eligible else '')
    d,js=predict(Mock,None,None,r,row,torch.device('cpu'))
    assert len(d)==20+eligible*10
    assert (js['JS_true_decoy'] is not None)==bool(eligible)
    try: validate_rows(d.iloc[:-1],row)
    except RuntimeError: pass
    else: raise AssertionError('missing candidate accepted')
    print('[PASS] synthetic eligible' if eligible else '[PASS] synthetic ineligible retains true/none',len(d),'rows')
r=raw(19,10); ag,epi=raw_info(r,'s'); c=chain_audit(r,ag,epi,'s','p')[0]
assert not c['old_count_pass'] and c['count_feasible_10pct']
print('[PASS] exact necessary count bound distinguished from original conservative rule')
# 400 duplicated-cluster targets + 493 original clusters = 893.
pdb=[f'p{i:03}' for i in range(493)]+['p000']*400
x=pd.DataFrame({'sample_id':[str(i) for i in range(893)],'pdb_id':pdb,'value':[0.]*493+[1.]*400})
st=cluster_ci(x,'value'); assert st['n_targets']==893 and st['n_pdb_clusters']==493 and abs(st['mean']-400/893)<1e-12
print('[PASS] 893 targets / 493 clusters, target-equal mean under unequal cluster sizes')
