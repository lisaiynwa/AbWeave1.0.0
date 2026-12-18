#!/usr/bin/env python3
"""Full-cohort native/no-cue; original matched-decoy only where eligible. Read-only original runtime."""
import argparse, hashlib, importlib.util, json, os, sys, tempfile
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch
SEED=2026; N=893; C=493; K=5; OVERLAP=.10; SEP=8.; CONTACT=8.; TEMP=1.; EDGE=16
CKHASH='b2f6f87078e551518a21ab5bee37254dcccf5291d48f51bb196102397d8c54a0'
MODES=('generated','fixed_sequence')
METRIC='native_epi_recall_ca'

def need(b,msg):
    if not b: raise RuntimeError('STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def json_write(p,v):
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def import_original(root):
    src=root/'scripts/AbWeave_Three_Experiments_v1/exp2_epitope_perturbation.py'
    sys.path.insert(0,str(src.parent)); sys.dont_write_bytecode=True
    spec=importlib.util.spec_from_file_location('original_e2_readonly',src)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m,src

def paths(root):
    return (root/'boltz_full4/native_interface_v2_20261113/frozen_strict893_v32/frozen_targets.csv',
            root/'outputs/benchmark_B/manifests/common950/abweave_common950_pt_mapping.csv',
            root/'outputs/abweave_nmi_ablation_v1/full/seed_42/05_thera_dev4/epoch_checkpoints/epoch_082.pt')

def raw_info(raw,sid):
    need(str(raw.get('sample_id',sid))==sid, 'PT identity '+sid)
    pos=raw['node_pos']; roles=raw['chain_role_ids'].long(); mask=raw['epitope_mask'].bool(); feat=raw['node_epitope_feat']
    need(pos.ndim==2 and pos.shape[1]==3 and len(roles)==len(mask)==len(pos), 'shape '+sid)
    need(torch.isfinite(pos).all().item(), 'nonfinite coordinates '+sid)
    need(tuple(feat.shape)==(len(pos),4), 'epitope schema '+sid)
    ag=roles==2
    need(torch.equal(feat[ag,0]>0.5,mask[ag]), 'epitope channel mismatch '+sid)
    need(mask.any().item() and not (mask&~ag).any().item(), 'invalid true epitope '+sid)
    need(raw['node_mask_design'].bool().any().item(), 'empty design mask '+sid)
    return ag.cpu().numpy(),mask.cpu().numpy()

def chain_audit(raw,ag,epi,sid,pdb):
    ch=raw.get('node_chain_id_str')
    if ch is None: return []
    ch=np.asarray(list(ch),dtype=str); need(len(ch)==len(ag),'chain size '+sid)
    out=[]
    for c in sorted(set(ch[epi])):
        n=int((ag&(ch==c)).sum()); k=int((epi&(ch==c)).sum()); minimum=max(0,2*k-n)
        out.append(dict(sample_id=sid,pdb_id=pdb,chain=c,n_antigen_nodes=n,n_native_epi=k,n_non_epi=n-k,
                        min_overlap_fraction=minimum/k,old_count_pass=n>=2*k,
                        count_feasible_10pct=minimum*10<=k))
    return out

def context(root):
    m,src=import_original(root); strict,ptmap,ck=paths(root)
    ids=m.get_strict(strict,N,C)
    need(len(ids)==N and len(set(ids.values()))==C,'strict cohort')
    mp=pd.read_csv(ptmap,dtype=str); need(mp.sample_id.is_unique,'duplicate PT map')
    mapping=dict(zip(mp.sample_id,mp.pt_path)); need(set(ids)<=set(mapping),'PT map missing target')
    need(sha(ck)==CKHASH,'full checkpoint hash mismatch')
    protected={str(p):sha(p) for p in (strict,ptmap,ck,src,src.parent/'common.py')}
    # Protect runtime sources used by original E2 as well.
    for rel in ('utils/structure_inputs_v35.py','inference/infer_xabgen_v35_mc_protocols.py','models/joint_seq_struct_transformer.py','models/joint_seq_struct_transformer_v3_5.py'):
        p=root/'scripts'/rel
        if p.is_file(): protected[str(p)]=sha(p)
    return m,ids,mapping,ck,protected

def audit(root,out):
    m,ids,mapping,ck,protected=context(root)
    dst=out/'audit'; need(not dst.exists(),'audit already exists; use new output or verify it')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; chains=[]
    for j,(sid,pdb) in enumerate(sorted(ids.items()),1):
        p=Path(mapping[sid]); need(p.is_file(),'missing PT '+sid)
        raw=m.load_pt(p); ag,epi=raw_info(raw,sid)
        cr=chain_audit(raw,ag,epi,sid,pdb); chains.extend(cr)
        decoy,reason,rep=m.choose_decoy(raw,np.random.default_rng(m.seed_for(sid,SEED,4)),OVERLAP,SEP)
        if reason:
            need(decoy is None,'invalid decoy status '+sid)
        else:
            decoy=np.asarray(decoy,dtype=int); native=np.flatnonzero(epi)
            need(len(decoy)==len(native) and len(set(decoy))==len(decoy) and ag[decoy].all(),'invalid decoy '+sid)
            need(len(set(decoy)&set(native))/len(native)<=OVERLAP,'overlap '+sid)
        rows.append(dict(sample_id=sid,pdb_id=pdb,pt_path=str(p),pt_sha256=sha(p),n_antigen_nodes=int(ag.sum()),n_native_epi=int(epi.sum()),
                         eligible=int(reason is None),reason=reason or 'ELIGIBLE',
                         chosen_epi_residue_indices=';'.join(map(str,decoy)) if reason is None else '',
                         decoy_chain_report=json.dumps(rep,ensure_ascii=False) if reason is None else '',
                         count_possible_all_chains=int(bool(cr) and all(x['count_feasible_10pct'] for x in cr))))
        if j%50==0: print('[AUDIT]',j,N,flush=True)
    d=pd.DataFrame(rows); need(len(d)==N and d.sample_id.is_unique,'audit size')
    for p,h in protected.items(): need(sha(p)==h,'source changed '+p)
    tmp=Path(tempfile.mkdtemp(prefix='.audit_',dir=out)); d.to_csv(tmp/'eligibility.csv',index=False); pd.DataFrame(chains).to_csv(tmp/'chain_counts.csv',index=False)
    json_write(tmp/'manifest.json',dict(protected=protected,settings=dict(seed=SEED,n_candidates=K,max_overlap=OVERLAP,min_centroid_separation=SEP,contact_cutoff=CONTACT,temperature=TEMP,edge_knn=EDGE),eligibility_sha256=sha(tmp/'eligibility.csv'),chain_sha256=sha(tmp/'chain_counts.csv')))
    tmp.rename(dst)
    print(d.reason.value_counts().to_string()); print('[PASS] CPU audit',len(d),'targets',d.pdb_id.nunique(),'clusters; strict-decoy eligible',int(d.eligible.sum()),flush=True)

def load_audit(out,protected=None):
    p=out/'audit'; info=json.loads((p/'manifest.json').read_text());
    need(sha(p/'eligibility.csv')==info['eligibility_sha256'],'audit CSV changed')
    need(sha(p/'chain_counts.csv')==info['chain_sha256'],'chain CSV changed')
    for f,h in info['protected'].items(): need(sha(f)==h,'protected file changed '+f)
    if protected is not None: need(protected==info['protected'],'source provenance mismatch')
    d=pd.read_csv(p/'eligibility.csv',dtype={'sample_id':str,'pdb_id':str,'pt_path':str,'pt_sha256':str},keep_default_na=False)
    need(len(d)==N and d.sample_id.is_unique and d.pdb_id.nunique()==C and set(d.eligible)<= {0,1},'audit size/schema')
    return d,info

def model_load(root,ck,device):
    sys.path.insert(0,str(root/'scripts'))
    try:
        from inference.infer_xabgen_v35_mc_protocols import build_model_from_checkpoint
        model,cfg,_=build_model_from_checkpoint(str(ck),device=device,diffusion_steps_override=None,require_structure_heads=True)
    except (ImportError,ModuleNotFoundError):
        from models.joint_seq_struct_transformer import JointSeqStructTransformerV35
        obj=torch.load(ck,map_location='cpu',weights_only=False); cfg=dict(obj['config']); sd=obj['model_state_dict']
        kwargs={k:cfg[k] for k in ('d_model','pair_dim','global_dim','n_heads','n_layers','edge_dim','scalar_dim','plm_dim','epitope_dim','dropout','recycle_steps','diffusion_steps','edge_chunk_size','diffusion_max_step') if k in cfg}
        model=JointSeqStructTransformerV35(**kwargs)
        for key in ('oas_pos_emb','oas_chain_emb','oas_cdr_tag_emb'):
            if key+'.weight' in sd:
                sh=sd[key+'.weight'].shape; setattr(model,key,torch.nn.Embedding(sh[0],sh[1]))
        model.load_state_dict(sd,strict=True); model.to(device)
    sd=torch.load(ck,map_location='cpu',weights_only=False)['model_state_dict']
    for name,param in model.named_parameters(): need(name in sd and torch.equal(param.detach().cpu(),sd[name].detach().cpu()),'checkpoint parameter mismatch '+name)
    need(int(cfg.get('recycle_steps',-1))==3,'wrong recycle count')
    model.eval(); return model

def validate_rows(d,r):
    conditions={'true','none','decoy'} if int(r.eligible) else {'true','none'}
    need(len(d)==len(conditions)*len(MODES)*K,'candidate row count '+r.sample_id)
    need(set(d.sample_id)=={r.sample_id} and set(d.pdb_id)=={r.pdb_id},'candidate identity '+r.sample_id)
    need(set(d.condition)==conditions and set(d['mode'])==set(MODES),'arms '+r.sample_id)
    need(not d.duplicated(['mode','condition','candidate_index']).any(),'duplicate candidate '+r.sample_id)
    need(all(set(g.candidate_index)==set(range(K)) for _,g in d.groupby(['mode','condition'])),'candidate index '+r.sample_id)
    need(np.isfinite(d[METRIC]).all() and d[METRIC].between(0,1).all(),'metric '+r.sample_id)
    need(d.design_seq.map(lambda s:bool(s) and set(s)<=set('ACDEFGHIKLMNPQRSTVWY')).all(),'sequence '+r.sample_id)
    fixed=d[d['mode']=='fixed_sequence'].pivot(index='candidate_index',columns='condition',values='design_seq')
    need(fixed.nunique(axis=1).eq(1).all(),'fixed sequence mismatch '+r.sample_id)
    true=d[d.condition=='true'].pivot(index='candidate_index',columns='mode',values='design_seq')
    need(true.nunique(axis=1).eq(1).all(),'true sequence mismatch '+r.sample_id)
    if int(r.eligible):
        a=d[d.condition=='decoy'].intended_epi_recall_ca
        need(np.isfinite(a).all() and a.between(0,1).all(),'decoy recall '+r.sample_id)

def predict(m,model,prepare,raw,r,device):
    ag,epi=raw_info(raw,r.sample_id); native=np.flatnonzero(epi)
    condi={'true':native}
    if int(r.eligible):
        decoy=np.array([int(x) for x in r.chosen_epi_residue_indices.split(';')],dtype=int)
        # Repeat original decoy selection and compare to frozen audit.
        q,reason,_=m.choose_decoy(raw,np.random.default_rng(m.seed_for(r.sample_id,SEED,4)),OVERLAP,SEP)
        need(reason is None and np.array_equal(decoy,q),'decoy replay '+r.sample_id); condi['decoy']=decoy
    condi['none']=np.array([],dtype=int)
    prepared={k:m.construct_condition(raw,v,k) for k,v in condi.items()}
    dm=raw['node_mask_design'].bool().cpu().numpy(); base={}
    for c,b in prepared.items():
        output,_=m.forward_batch(model,b,prepare,device,k=EDGE); base[c]=output['aa_logits'].detach().cpu()[dm]
        need(torch.isfinite(base[c]).all().item(),'nonfinite logits '+r.sample_id)
    seed=m.seed_for(r.sample_id,SEED,10); idx={k:m.sampling_indices(z,K,TEMP,seed) for k,z in base.items()}
    rows=[]
    for mode in MODES:
        for c,b in prepared.items():
            for i in range(K):
                seq=idx[c][i] if mode=='generated' else idx['true'][i]
                output,_=m.forward_batch(model,b,prepare,device,seq_ids=seq,k=EDGE)
                need(torch.isfinite(output['node_pos_pred']).all().item(),'nonfinite structure '+r.sample_id)
                geom=m.coord_metrics(output['node_pos_pred'],raw,native,condi[c],CONTACT)
                rows.append(dict(sample_id=r.sample_id,pdb_id=r.pdb_id,condition=c,mode=mode,candidate_index=i,design_seq=''.join(m.AAS[int(j)] for j in seq),**geom))
    d=pd.DataFrame(rows); validate_rows(d,r)
    js=dict(sample_id=r.sample_id,pdb_id=r.pdb_id,JS_true_none=m.js_divergence(base['true'],base['none']),JS_true_decoy=m.js_divergence(base['true'],base['decoy']) if int(r.eligible) else None)
    return d,js

def run(root,out,device,smoke=False):
    m,ids,mapping,ck,protected=context(root); d,info=load_audit(out,protected)
    need(set(d.sample_id)==set(ids) and all(ids[r.sample_id]==r.pdb_id for r in d.itertuples()),'audit strict membership')
    torch.manual_seed(SEED); torch.use_deterministic_algorithms(True,warn_only=False); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.set_float32_matmul_precision('highest')
    if device.startswith('cuda'): torch.cuda.manual_seed_all(SEED)
    device=torch.device(device)
    from importlib import import_module
    sys.path.insert(0,str(root/'scripts')); prepare=import_module('utils.structure_inputs_v35').prepare_graph_inputs
    model=model_load(root,ck,device)
    base=out/('smoke' if smoke else 'targets'); base.mkdir(exist_ok=True)
    protocol=dict(audit_sha256=info['eligibility_sha256'],runner_sha256=sha(Path(__file__)),torch_version=str(torch.__version__),cuda_version=torch.version.cuda,device=str(device),deterministic=True,settings=info['settings'])
    protocol_path=base/'protocol.json'
    if protocol_path.exists(): need(json.loads(protocol_path.read_text())==protocol,'protocol changed; use fresh output')
    else: json_write(protocol_path,protocol)
    e=d[d.eligible==1]; u=d[d.eligible==0]; need(len(e)>=2 and len(u)>=1,'smoke needs both eligibility types')
    smoke_rows=pd.concat([e.head(2),u.head(1)])
    if smoke:
        d=smoke_rows
    else:
        sp=out/'smoke'
        need((sp/'protocol.json').is_file() and json.loads((sp/'protocol.json').read_text())==protocol,'run requires validated smoke under same protocol')
        for r in smoke_rows.itertuples(): read_target(sp/r.sample_id,r,protocol)
        print('[PASS] validated smoke before full run',flush=True)
    for j,r in enumerate(d.itertuples(),1):
        need('/' not in r.sample_id and '\\' not in r.sample_id,'unsafe ID')
        folder=base/r.sample_id
        p=Path(r.pt_path); need(sha(p)==r.pt_sha256,'PT changed '+r.sample_id)
        if folder.exists():
            read_target(folder,r,protocol); print('[SKIP VALIDATED]',r.sample_id,flush=True); continue
        raw=m.load_pt(p); detail,js=predict(m,model,prepare,raw,r,device)
        tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=base)); detail.to_csv(tmp/'candidates.csv',index=False); json_write(tmp/'logits.json',js)
        json_write(tmp/'PASS.json',dict(sample_id=r.sample_id,rows=len(detail),candidate_sha256=sha(tmp/'candidates.csv'),logits_sha256=sha(tmp/'logits.json'),protocol=protocol))
        tmp.rename(folder); print('[PASS]',j,len(d),r.sample_id,'rows',len(detail),'decoy',r.eligible,flush=True)
    for p,h in protected.items(): need(sha(p)==h,'source changed '+p)
    print('[PASS] smoke' if smoke else '[PASS] all targets',len(d),flush=True)

def read_target(folder,r,protocol):
    marker=json.loads((folder/'PASS.json').read_text()); need(marker['sample_id']==r.sample_id and marker['protocol']==protocol,'marker mismatch '+r.sample_id)
    p=folder/'candidates.csv'; q=folder/'logits.json'; need(sha(p)==marker['candidate_sha256'] and sha(q)==marker['logits_sha256'],'output changed '+r.sample_id)
    d=pd.read_csv(p,dtype={'sample_id':str,'pdb_id':str,'design_seq':str}); validate_rows(d,r); need(marker['rows']==len(d),'marker row count'); return d,json.loads(q.read_text())

def cluster_ci(t,metric,boot=5000):
    need(t.sample_id.is_unique and np.isfinite(t[metric]).all(),'invalid target effect')
    g=t.groupby('pdb_id')[metric].agg(['sum','count']).sort_index(); sums=g['sum'].to_numpy(); counts=g['count'].to_numpy()
    rng=np.random.default_rng(SEED); draws=rng.integers(0,len(g),size=(boot,len(g))); b=sums[draws].sum(1)/counts[draws].sum(1)
    lo,hi=np.quantile(b,[.025,.975]); return dict(mean=float(t[metric].mean()),ci95_low=float(lo),ci95_high=float(hi),n_targets=len(t),n_pdb_clusters=len(g))

def report(out):
    a,info=load_audit(out); base=out/'targets'; protocol=json.loads((base/'protocol.json').read_text()); need(protocol['audit_sha256']==info['eligibility_sha256'] and protocol['runner_sha256']==sha(Path(__file__)),'protocol audit or runner mismatch')
    detail=[]; logs=[]
    for r in a.itertuples():
        d,j=read_target(base/r.sample_id,r,protocol); detail.append(d); logs.append(j)
    d=pd.concat(detail,ignore_index=True); eligible=set(a.loc[a.eligible==1,'sample_id']); ne=len(eligible)
    need(len(d)==20*N+10*ne,'wrong total rows'); need(d.sample_id.nunique()==N and d.pdb_id.nunique()==C,'cohort mismatch')
    tv=d.groupby(['sample_id','pdb_id','mode','condition'],as_index=False)[[METRIC,'intended_epi_recall_ca','any_design_antigen_contact','native_epi_precision_ca','min_design_to_native_epi_A']].mean()
    stats=[]; effects=[]
    for mode in MODES:
        z=tv[tv['mode']==mode]; w=z.pivot(index=['sample_id','pdb_id'],columns='condition',values=METRIC).reset_index(); need(len(w)==N,'missing target')
        for scope,ww,conds,contrasts in [('strict893',w,('true','none'),('none',)),('strict_decoy_eligible',w[w.sample_id.isin(eligible)],('true','decoy','none'),('decoy','none'))]:
            if ww.empty: continue
            for c in conds:
                stats.append(dict(scope=scope,mode=mode,type='absolute',contrast=c,metric=METRIC,**cluster_ci(ww,c)))
            for c in contrasts:
                q=ww[['sample_id','pdb_id']].copy(); q['value']=ww['true']-ww[c]; q['scope']=scope; q['mode']=mode; q['contrast']='true_minus_'+c; effects.append(q)
                stats.append(dict(scope=scope,mode=mode,type='paired',contrast='true_minus_'+c,metric=METRIC,**cluster_ci(q,'value')))
        dec=z[z.condition=='decoy'];
        if len(dec): stats.append(dict(scope='strict_decoy_eligible',mode=mode,type='absolute',contrast='decoy',metric='intended_epi_recall_ca',**cluster_ci(dec,'intended_epi_recall_ca')))
    # Historical old100 is not pooled into fresh deterministic results.
    dst=out/'report'; need(not dst.exists(),'report exists; archive it before rerun'); tmp=Path(tempfile.mkdtemp(prefix='.report_',dir=out))
    d.to_csv(tmp/'Table_E2_candidate_epitope_intervention.csv',index=False); tv.to_csv(tmp/'Table_E2_target_condition_means.csv',index=False)
    pd.DataFrame(logs).to_csv(tmp/'Table_E2_logit_sensitivity.csv',index=False); pd.DataFrame(stats).to_csv(tmp/'Table_E2_PDBcluster_statistics.csv',index=False)
    pd.concat(effects,ignore_index=True).to_csv(tmp/'Table_E2_per_target_paired_deltas.csv',index=False)
    a[a.eligible==1].to_csv(tmp/'Table_E2_selected_decoy_patches.csv',index=False); a[a.eligible==0].to_csv(tmp/'Table_E2_excluded_or_ineligible_targets.csv',index=False)
    json_write(tmp/'PASS.json',dict(n_targets=N,n_pdb_clusters=C,decoy_eligible_targets=ne,decoy_eligible_clusters=int(a.loc[a.eligible==1,'pdb_id'].nunique()),candidate_rows=len(d),protocol=protocol))
    tmp.rename(dst); print(pd.DataFrame(stats).to_string(index=False)); print('[PASS] strict893 native/no-cue; strict decoy eligible',ne,'rows',len(d))

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['audit','smoke','run','report']); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cuda'); a=p.parse_args()
    if a.stage=='audit': audit(a.root,a.out)
    elif a.stage=='report': report(a.out)
    else: run(a.root,a.out,a.device,smoke=a.stage=='smoke')
if __name__=='__main__': main()
