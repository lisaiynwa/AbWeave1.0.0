#!/usr/bin/env python3
"""Plan and audit extensions using the original E2/E4 CLI, without editing it.
Only use trusted local research files. Strict failures are not bypassed.
"""
import argparse, hashlib, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd


def need(ok, msg):
    if not ok: raise SystemExit('STOP: '+msg)

def read(p):
    need(p.is_file(), f'missing {p}')
    return pd.read_csv(p, dtype=str, keep_default_na=False, low_memory=False)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def col(d, names):
    for c in names:
        if c in d:return c
    raise SystemExit(f'STOP: expected {names}; got {list(d.columns)}')

def norm(s):
    x=re.sub(r'[^a-z0-9]+','_',str(s).lower()).strip('_')
    return {'node_plus_pair':'node_pair','nodeonly':'node_only','recycle_1':'recycle1','single_round':'recycle1'}.get(x,x)

def groupcol(d,names,values):
    for c in names:
        if c in d and set(d[c].map(norm))==set(values):return c
    raise SystemExit(f'STOP: cannot identify group {values}; fields={list(d.columns)}')

VARIANTS=['full','node_pair','node_only','recycle1']
SOURCES=['full','node_only']
UID=['seq_uid','sequence_uid','fixed_seq_uid']
SEQ=['candidate_seq','design_seq','cdr_seq','fixed_sequence','sequence','fixed_seq','design_cdr_seq','candidate_sequence','sampled_seq','pred_seq_sampled']
SRC=['sequence_source','source_variant','seq_source','source_model','candidate_source','source','variant','sequence_source_variant','source_seq_variant','seq_source_variant','candidate_variant','sequence_origin','source_checkpoint']
MOD=['structural_variant','structure_variant','struct_variant','checkpoint_variant','model_variant','variant','model','structure_model','struct_model','structural_model','checkpoint','structural_checkpoint','structure_checkpoint','struct_checkpoint']
E2RAW='Table_E2_candidate_epitope_intervention.csv'
E4SEL='Table_E4_fixed_sequence_selection.csv'
E4RAW='Table_E4_candidate_CA_scores.csv'

class Paths:
    def __init__(self,root,out):
        self.root=root.resolve(); self.out=out.resolve()
        need(self.out.is_relative_to(self.root/'outputs') and not self.out.is_relative_to(self.root/'outputs/abweave_nmi_ablation_v1'), 'use a new output folder outside old ablation results')
        self.abl=self.root/'outputs/abweave_nmi_ablation_v1'; self.old=self.abl/'_manuscript_mechanisms_v1'
        self.old2=self.old/'E2_epitope'; self.old4=self.old/'E4_fixed_sequence_sanitized'
        self.strict=self.root/'boltz_full4/native_interface_v2_20261113/frozen_strict893_v32/frozen_targets.csv'
        self.cand=self.abl/'_dev_joint_strict893_v50/Table_candidate_893_7x10.csv'
        self.ptmap=self.root/'outputs/benchmark_B/manifests/common950/abweave_common950_pt_mapping.csv'
        self.dataset=self.root/'dataset/processed/sabdab_graph_v4_train'
        self.e2=self.root/'scripts/AbWeave_Three_Experiments_v1/exp2_epitope_perturbation.py'
        self.e4=self.root/'scripts/AbWeave_E4_FixedSequence_v1/e4_fixed_sequence.py'
        self.full=self.abl/'full/seed_42/05_thera_dev4/epoch_checkpoints/epoch_082.pt'
        self.base=self.root/'scripts/inference/infer_xabgen_v35_mc_protocols.py'
        self.t=read(self.strict); self.sid=col(self.t,['sample_id','target_id']); self.pdb=col(self.t,['pdb_id','pdb_cluster','pdb_entry','pdb_code','cluster_id','pdb_accession'])
        need(len(self.t)==893 and self.t[self.sid].is_unique and self.t[self.sid].ne('').all(), 'not 893 unique strict targets')
        need(self.t[self.pdb].ne('').all() and self.t[self.pdb].nunique()==493,'not 493 PDB clusters; check PDB column')
        self.ids=set(self.t[self.sid]); self.mapping=dict(zip(self.t[self.sid],self.t[self.pdb]))
    def protected(self):
        paths=[self.strict,self.cand,self.ptmap,self.e2,self.e4,self.full,self.base,self.old2/E2RAW,self.old2/'Table_E2_selected_decoy_patches.csv',self.old2/'audit_E2.json',self.old4/E4SEL,self.old4/E4RAW,self.old4/'checkpoint_provenance.json',self.old4/'audit_E4.json']
        paths += list(self.e2.parent.glob('*.py'))+list(self.e4.parent.glob('*.py'))
        for v in VARIANTS:
            for rel in ['final_selected_checkpoint.txt','05_thera_dev4/epoch_selection/selected_checkpoint.txt']:
                f=self.abl/v/'seed_42'/rel
                if f.is_file():
                    paths.append(f); ck=Path(f.read_text().splitlines()[0].strip())
                    if ck.is_file():paths.append(ck)
        for x in [self.root/'utils/structure_inputs_v35.py',self.root/'models/joint_seq_struct_transformer.py',self.root/'scripts/abweave_ablation_suite_v1/ablation_runtime.py']:
            if x.is_file(): paths.append(x)
        return sorted(set(paths))

def check_e2(p,ids):
    d=read(p/E2RAW)
    need({'sample_id','pdb_id','mode','condition','candidate_index','native_epi_recall_ca','intended_epi_recall_ca'}<=set(d),'E2 schema mismatch')
    need(set(d.sample_id)==ids and len(d)==len(ids)*30,'E2 missing or unexpected targets/rows')
    need(set(d['mode'])=={'generated','fixed_sequence'} and set(d.condition)=={'true','decoy','none'},'E2 mode/condition mismatch')
    key=['sample_id','mode','condition','candidate_index']
    need(not d.duplicated(key).any() and d.groupby(key[:3]).size().eq(5).all() and d.groupby('sample_id').size().eq(30).all(),'E2 candidate budget mismatch')
    for mask,c in [(np.ones(len(d),bool),'native_epi_recall_ca'),(d.condition.eq('decoy'),'intended_epi_recall_ca')]:
        x=pd.to_numeric(d.loc[mask,c],errors='coerce'); need(np.isfinite(x).all() and x.between(0,1).all(),f'E2 invalid {c}')
    s=read(p/'Table_E2_selected_decoy_patches.csv'); sid=col(s,['sample_id','target_id']); need(len(s)==len(ids) and set(s[sid])==ids,'E2 selected decoy cohort mismatch')
    # If sequence field is present, verify fixed-mode sequence identity.
    sc=next((c for c in SEQ if c in d),None)
    if sc:
        z=d[d['mode'].eq('fixed_sequence')]; need(z.groupby(['sample_id','candidate_index'])[sc].nunique().eq(1).all(),'E2 fixed sequences differ by condition')
        a=d[(d['mode']=='generated') & (d.condition=='true')].set_index(['sample_id','candidate_index'])[sc].sort_index()
        b=d[(d['mode']=='fixed_sequence') & (d.condition=='true')].set_index(['sample_id','candidate_index'])[sc].sort_index()
        need(a.equals(b),'E2 fixed true sequences differ from generated true')
    else:print('[REVIEW] E2 candidate sequence column not recognized; verify fixed-sequence identity from actual source before publication')
    return d,s

def check_e4(p,ids):
    s=read(p/E4SEL); u=col(s,UID); sid=col(s,['sample_id','target_id']); seq=col(s,SEQ); src=groupcol(s,SRC,SOURCES)
    need(len(s)==10*len(ids) and set(s[sid])==ids and s[u].is_unique and s[u].ne('').all(),'E4 selection mismatch')
    need(s[seq].str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all(),'invalid fixed sequence')
    z=s.assign(_source=s[src].map(norm)); need(z.groupby([sid,'_source']).size().eq(5).all() and z.groupby(sid).size().eq(10).all(),'E4 5+5 budget mismatch')
    d=read(p/E4RAW); du=col(d,UID); mv=groupcol(d,MOD,VARIANTS); ds=col(d,['sample_id','target_id']);
    need(len(d)==40*len(ids) and set(d[ds])==ids and set(d[du])==set(s[u]),'E4 score cohort mismatch')
    d=d.assign(_model=d[mv].map(norm)); need(not d.duplicated([du,'_model']).any() and d.groupby(du).size().eq(4).all(),'E4 checkpoint budget mismatch')
    sm=s.set_index(u); need(d[du].map(sm[sid]).eq(d[ds]).all(),'E4 UID target mismatch')
    dseq=next((c for c in SEQ if c in d),None)
    if dseq: need(d[du].map(sm[seq]).eq(d[dseq]).all(),'E4 UID sequence mismatch')
    for c in ['cdr_ca_fnat','cdr_ca_contact_f1']:
        x=pd.to_numeric(d[c],errors='coerce'); need(np.isfinite(x).all() and x.between(0,1).all(),f'E4 invalid {c}')
    d['_sid']=d[ds]; d['_uid']=d[du]; d['_source']=d[du].map(sm[src]).map(norm)
    return d,s

def balanced_batches(todo, sid, pdb, min_size=20, max_size=30):
    need(len(todo)>0 and todo[sid].is_unique and todo[pdb].ne('').all(), 'invalid pending cohort')
    counts=todo.groupby(pdb).size()
    n=len(todo)
    k=max((n+max_size-1)//max_size,int(counts.max()))
    need(k<=n//min_size, f'cannot partition {n} targets into {min_size}-{max_size} distinct-PDB batches; max multiplicity={counts.max()}; source adaptation required')
    # Assign each cluster to distinct least-loaded batches, largest first.
    # A cluster adds at most one row per batch, keeping loads within one.
    bins=[[] for _ in range(k)]
    for cluster in sorted(counts.index,key=lambda c:(-counts[c],str(c))):
        group=todo[todo[pdb]==cluster].sort_values(sid)
        targets=sorted(range(k),key=lambda i:(len(bins[i]),i))[:len(group)]
        for i,idx in zip(targets,group.index): bins[i].append(idx)
    waves=[todo.loc[ix].sort_values([pdb,sid]).copy() for ix in bins]
    # Use smallest complete batch as smoke test; never use fewer than 20.
    waves.sort(key=lambda b:(len(b),str(b[sid].iloc[0])))
    need(all(min_size<=len(b)<=max_size and b[pdb].is_unique for b in waves),'invalid batch size or PDB duplication')
    combined=pd.concat(waves,ignore_index=True)
    need(len(combined)==n and combined[sid].is_unique and set(combined[sid])==set(todo[sid]),'pending target loss/duplication')
    return waves

def plan(P):
    need(not P.out.exists(), f'{P.out} already exists; choose new output for prepare')
    P.out.mkdir(parents=True); (P.out/'inputs').mkdir(); (P.out/'batches').mkdir()
    hashes={str(p):sha(p) for p in P.protected()}; (P.out/'inputs/protected_sha256.json').write_text(json.dumps(hashes,indent=2))
    need(sha(P.full)=='b2f6f87078e551518a21ab5bee37254dcccf5291d48f51bb196102397d8c54a0','Full checkpoint SHA mismatch')
    need(sha(P.base)=='8d106bc53cf304ad5999c0d7f8aa854ba8c2c209568b15ba2c9bc372d42529d7','production base SHA mismatch')
    need(sha(P.full) in (P.old4/'checkpoint_provenance.json').read_text(),'Full checkpoint missing from original E4 provenance')
    m=read(P.ptmap); need(m.sample_id.is_unique and P.ids<=set(m.sample_id),'PT mapping incomplete')
    for x in m[m.sample_id.isin(P.ids)].pt_path:
        p=Path(x).resolve(); need(p.is_file() and p.is_relative_to(P.dataset.resolve()),f'invalid PT path: {p}')
    c=read(P.cand); need(len(c)==62510 and set(c.sample_id)==P.ids and set(c.variant)=={'full','node_only','node_pair','recycle1','no_oas','no_interface','no_pairdist'} and c.groupby(['sample_id','variant']).size().eq(10).all(),'candidate table not strict893 x 7 x 10')
    o2=read(P.old2/E2RAW); o4=read(P.old4/E4SEL)
    ids2=set(o2.sample_id); ids4=set(o4[col(o4,['sample_id','target_id'])]); need(len(ids2)==len(ids4)==100 and ids2<=P.ids and ids4<=P.ids,'old 100 cohort mismatch')
    check_e2(P.old2,ids2); check_e4(P.old4,ids4)
    need(ids2==ids4,'old E2/E4 100 target lists differ; inspect before extension')
    # Retain canonical columns exactly; selected E4 target file supplies explicit IDs only.
    d=P.t.copy(); d['already_E2']=d[P.sid].isin(ids2); d['already_E4']=d[P.sid].isin(ids4); d.to_csv(P.out/'inputs/cohort_status.csv',index=False)
    todo=d[~d.already_E2].drop(columns=['already_E2','already_E4']).copy()
    # The deployed E2 CLI requires at least 20 targets per run. Balance
    # batches across PDB clusters, with no repeated cluster within a batch.
    waves=balanced_batches(todo,P.sid,P.pdb)
    rows=[]
    for i,b in enumerate(waves):
        tag=f'{i:03d}'; b.to_csv(P.out/'batches'/f'{tag}_strict.csv',index=False)
        pd.DataFrame({'sample_id':b[P.sid],'pdb_id':b[P.pdb]}).to_csv(P.out/'batches'/f'{tag}_selected.csv',index=False)
        for sid,pdb in zip(b[P.sid],b[P.pdb]): rows.append({'batch':tag,'sample_id':sid,'pdb_id':pdb})
    a=pd.DataFrame(rows); need(len(a)==793 and a.sample_id.is_unique and set(a.sample_id)==P.ids-ids2,'batch partition failure'); a.to_csv(P.out/'inputs/batch_plan.csv',index=False)
    # For inspection: exact deployed code, not guesses about loader/selector interfaces.
    report=[]
    for f in sorted(set(list(P.e2.parent.glob('*.py'))+list(P.e4.parent.glob('*.py')))):
        if f.name.startswith('test'):continue
        report.append(f'\n===== {f} =====\n'+ '\n'.join(f'{i:5d} {l}' for i,l in enumerate(f.read_text().splitlines(),1)))
    (P.out/'inputs/source_interface.txt').write_text('\n'.join(report))
    print('[PASS] strict893 / 493 PDB clusters / 62510 input candidates / old 100 exact results / 793 pending targets')
    print(a.groupby('batch').size().to_string()); print('[PLAN]',P.out/'inputs/batch_plan.csv')

def verify(P):
    h=json.loads((P.out/'inputs/protected_sha256.json').read_text())
    for p,v in h.items(): need(sha(Path(p))==v,f'original input modified: {p}')

def build_batch_command(P,kind,tag,f,out,n,n_clusters):
    need(n==n_clusters and 20<=n<=30,'batch must have 20-30 distinct PDBs')
    if kind=='e2':
        # E2 supports configurable loader expectations. Keep the gate active
        # using the exact, already-validated batch dimensions.
        cmd=[sys.executable,'-B',str(P.e2),'--strict-targets',str(f),'--expected-targets',str(n),'--expected-clusters',str(n_clusters),'--dataset-root',str(P.dataset),'--pt-manifest',str(P.ptmap),'--scripts-root',str(P.root/'scripts'),'--checkpoint',str(P.full),'--output-dir',str(out),'--device','cuda','--n-targets',str(n),'--n-candidates','5','--temperature','1.0','--contact-cutoff','8.0','--max-overlap','0.10','--min-centroid-separation','8.0','--bootstrap','5000','--seed','2026','--formats','png,pdf,svg','--dpi','600']
    else:
        stage='preflight' if kind=='e4-preflight' else 'run'
        cmd=[sys.executable,'-B',str(P.e4),stage,'--strict-targets',str(P.strict),'--candidates',str(P.cand),'--selected-targets',str(P.out/'batches'/f'{tag}_selected.csv'),'--dataset-root',str(P.dataset),'--pt-manifest',str(P.ptmap),'--checkpoint-root',str(P.abl),'--n-targets',str(n),'--n-per-source','5','--seed','2026']
        if stage=='run': cmd+=['--scripts-root',str(P.root/'scripts'),'--output-dir',str(out),'--device','cuda','--input-policy','sanitized','--ca-contact-cutoff','8','--export-pdb','--export-pt','--bootstrap','5000','--formats','png,pdf,svg','--dpi','600']
    return cmd

def batchrun(P,kind,tag):
    verify(P); f=P.out/'batches'/f'{tag}_strict.csv'; batch=read(f); ids=set(batch[P.sid]); n=len(ids)
    need(20<=n<=30 and len(batch)==n and batch[P.pdb].is_unique and batch[P.pdb].ne('').all(), f'invalid batch {tag}: expected 20-30 distinct PDBs')
    plan_df=read(P.out/'inputs/batch_plan.csv'); expected=plan_df[plan_df.batch.eq(tag)]
    need(len(expected)==n and set(zip(expected.sample_id,expected.pdb_id))==set(zip(batch[P.sid],batch[P.pdb])) and all(P.mapping.get(t)==c for t,c in zip(batch[P.sid],batch[P.pdb])), 'batch differs from frozen plan or strict893')
    selected=read(P.out/'batches'/f'{tag}_selected.csv')
    need(len(selected)==n and set(zip(selected.sample_id,selected.pdb_id))==set(zip(batch[P.sid],batch[P.pdb])), 'E4 selected targets differ from batch')
    out=P.out/kind/tag; need(not out.exists(),f'{out} exists; do not overwrite failed/finished run')
    out.mkdir(parents=True)
    cmd=build_batch_command(P,kind,tag,f,out,n,batch[P.pdb].nunique())
    (out/'command.json').write_text(json.dumps(cmd,indent=2)); print('[RUN]',kind,tag,n,flush=True)
    with (out/'run.log').open('w') as log:
        result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=out,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES','0')})
    verify(P); need(result.returncode==0,f'original CLI returned {result.returncode}; inspect {out}/run.log; never bypass original gate')
    if kind=='e2':check_e2(out,ids)
    elif kind=='e4':
        check_e4(out,ids)
        # All four original checkpoint identities must be retained; if provenance differs, stop for review.
        old=json.loads((P.old4/'checkpoint_provenance.json').read_text()); new=json.loads((out/'checkpoint_provenance.json').read_text());
        hashes=lambda obj:set(re.findall(r'\b[a-fA-F0-9]{64}\b',json.dumps(obj)))
        need(len(hashes(old))>=4 and hashes(old)<=hashes(new),'E4 checkpoint provenance differs; inspect manually')
    (out/'PASS.json').write_text(json.dumps({'batch':tag,'n_targets':n,'stage':kind},indent=2)); print('[PASS]',kind,tag,n,flush=True)

def collect(P,kind):
    verify(P); dest=P.out/f'{kind}_complete'; need(not dest.exists(),f'{dest} exists')
    batches=read(P.out/'inputs/batch_plan.csv'); old=P.old2 if kind=='e2' else P.old4
    oldids=P.ids-set(batches.sample_id); tables=[]; selections=[]
    for path,ids in [(old,oldids)]+[(P.out/kind/tag,set(g.sample_id)) for tag,g in batches.groupby('batch',sort=True)]:
        if path!=old:need((path/'PASS.json').is_file(),f'missing validated batch {path}')
        d,s=(check_e2 if kind=='e2' else check_e4)(path,ids); tables.append(d); selections.append(s)
    need(all(list(t.columns)==list(tables[0].columns) for t in tables),'batch result schema/order mismatch')
    need(all(list(s.columns)==list(selections[0].columns) for s in selections),'batch selection schema/order mismatch')
    d=pd.concat(tables,ignore_index=True); s=pd.concat(selections,ignore_index=True)
    # Full target-equal, PDB-cluster bootstrap, not equal means of batch means.
    if kind=='e2':
        need(len(d)==26790 and set(d.sample_id)==P.ids,'E2 incomplete'); metrics=[]
        check=d[['sample_id','pdb_id']].drop_duplicates(); check['canonical']=check.sample_id.map(P.mapping)
        need(len(check)==893 and check.groupby('pdb_id').canonical.nunique().eq(1).all() and check.groupby('canonical').pdb_id.nunique().eq(1).all(),'E2 PDB grouping mismatch with strict893')
        d['native_epi_recall_ca']=pd.to_numeric(d.native_epi_recall_ca); d['intended_epi_recall_ca']=pd.to_numeric(d.intended_epi_recall_ca,errors='coerce')
        for mode,g in d.groupby('mode'):
            w=g.groupby(['sample_id','condition']).native_epi_recall_ca.mean().unstack();
            for k in ['true','decoy','none']:metrics.append((mode,'absolute',k,'native_epi_recall_ca',w[k]))
            for k in ['decoy','none']:metrics.append((mode,'paired','true_minus_'+k,'native_epi_recall_ca',w.true-w[k]))
            metrics.append((mode,'absolute','decoy','intended_epi_recall_ca',g[g.condition.eq('decoy')].groupby('sample_id').intended_epi_recall_ca.mean()))
    else:
        need(len(d)==35720 and set(d._sid)==P.ids and s[col(s,UID)].is_unique,'E4 incomplete or UID collision'); metrics=[]
        for c in ['cdr_ca_fnat','cdr_ca_contact_f1']:
            d[c]=pd.to_numeric(d[c]); w=d.groupby(['_sid','_source','_model'])[c].mean().unstack();
            for a,b in [('node_pair','node_only'),('full','node_pair'),('full','recycle1')]:
                x=w[a]-w[b];
                for src in SOURCES:metrics.append((src,'paired',a+'_minus_'+b,c,x.xs(src,level='_source')))
                metrics.append(('pooled','paired',a+'_minus_'+b,c,x.groupby(level='_sid').mean()))
    stats=[]; targetrows=[]; groups=sorted(set(P.mapping.values())); rng=np.random.default_rng(2026); draws=rng.integers(0,len(groups),size=(5000,len(groups)))
    for mode,typ,contrast,metric,x in metrics:
        need(len(x)==893 and set(x.index)==P.ids and np.isfinite(x).all(),'incomplete endpoint')
        y=pd.DataFrame({'x':x,'cluster':[P.mapping[i] for i in x.index]}); g=y.groupby('cluster').x.agg(['sum','count']).reindex(groups); values=g['sum'].to_numpy()[draws].sum(1)/g['count'].to_numpy()[draws].sum(1)
        lo,hi=np.quantile(values,[.025,.975]); stats.append(dict(mode=mode,type=typ,contrast=contrast,metric=metric,mean=x.mean(),ci95_low=lo,ci95_high=hi,n_targets=893,n_pdb_clusters=493))
        targetrows.extend(dict(sample_id=i,pdb_id=P.mapping[i],mode=mode,type=typ,contrast=contrast,metric=metric,value=v) for i,v in x.items())
    dest.mkdir(); d.to_csv(dest/(E2RAW if kind=='e2' else E4RAW),index=False); s.to_csv(dest/('Table_E2_selected_decoy_patches.csv' if kind=='e2' else E4SEL),index=False); pd.DataFrame(stats).to_csv(dest/'strict893_PDBcluster_statistics.csv',index=False); pd.DataFrame(targetrows).to_csv(dest/'strict893_target_values.csv',index=False)
    print('[PASS]',kind,'893 targets / 493 clusters',len(d),'rows'); print(pd.DataFrame(stats).to_string(index=False))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['prepare','verify','e2','e4-preflight','e4','collect-e2','collect-e4']); ap.add_argument('--root',type=Path,default=Path('/data/lis/xabgen_v2')); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--batch',default='000'); a=ap.parse_args(); P=Paths(a.root,a.out)
    if a.stage=='prepare':plan(P)
    elif a.stage=='verify':verify(P); print('[PASS] protected sources unchanged')
    elif a.stage.startswith('collect-'):collect(P,a.stage[8:])
    else:batchrun(P,a.stage,a.batch)
if __name__=='__main__':main()
