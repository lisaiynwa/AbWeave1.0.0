#!/usr/bin/env python3
"""Read-only evidence audit; no training, candidate generation, or original-file writes."""
import argparse, ast, csv, gzip, hashlib, json, math, os, re, sys, traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
DEV=['FvNetCharge','FvCSP','FvChargeAsymmetry','HISum']
ROOT=Path('/data/lis/xabgen_v2')
PAT={
 'features':r'node_scalar|node_plm_emb|build_chain_sequences|epitope_feat|edge_scalar|prepare_graph_inputs|seq_tokens_masked',
 'training':r'dev4|smooth_l1|cross_entropy|binary_cross_entropy|loss\b|loss_|lambda_|weight_decay|optimizer\.step|clip_grad|selection_score|detach\(',
 'bootstrap':r'bootstrap|resample|quantile|percentile|default_rng|cluster_id|pdb_cluster|groupby\(.{0,60}pdb',
 'metrics':r'fnat|contact_f1|contact_precision|native_epi_recall|hamming|unique_rate|iRMSD|no_interface|eligible_candidates|zero_division|nanmean|dropna',
 'skempi':r'skempi|pred_ddg|spearman|pearson|rmse|group.*split|binding_improvement_score'
}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def jwrite(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False)+'\n')
def clean(x):
 if isinstance(x,(np.integer,)):return int(x)
 if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 return x
class Audit:
 def __init__(self,a): self.a=a;self.root=a.root.resolve();self.out=a.out.resolve();self.rows=[];self.inputs={}
 def record(self,section,check,status,detail):
  self.rows.append(dict(section=section,check=check,status=status,detail=str(detail)));print(f'[{status}] {section}/{check}: {detail}',flush=True)
 def input(self,p):
  p=Path(p).resolve();self.inputs[str(p)]=sha(p);return p
 def read(self,p):return pd.read_csv(self.input(p),low_memory=False,dtype={'sample_id':str,'pdb_id':str,'_sid':str,'_uid':str})
 def finish(self):
  pd.DataFrame(self.rows).to_csv(self.out/'status.csv',index=False);jwrite(self.out/'input_sha256.json',self.inputs)
  jwrite(self.out/'AUDIT_COMPLETE.json',{'status_counts':pd.Series([x['status'] for x in self.rows]).value_counts().to_dict(),'note':'Completion is not certification; review all REVIEW/BLOCKED/FAIL rows.'})
 def guarded(self,name,fn):
  try:fn()
  except Exception as e:self.record(name,'execution','BLOCKED',repr(e));(self.out/(name+'_error.txt')).write_text(traceback.format_exc())
 def sources(self):
  # Do not traverse raw PDB/weight trees. Source snapshots are evidence, not historical execution proof.
  roots=[self.root/'scripts',self.root/'models',self.root/'utils',self.root/'data/code',self.root.parent/'XAbGen-D/data/code',self.root.parent/'XAbGen-D/scripts',self.root.parent/'XAbGen-D/models']+self.a.source_root
  found=set();index=[];handles={k:(self.out/(k+'_source_hits.txt')).open('w') for k in PAT}; blocks=(self.out/'training_loss_functions.txt').open('w')
  try:
   for base in roots:
    if not base.is_dir():continue
    for p in base.rglob('*'):
     if p.suffix not in {'.py','.sh'} or not p.is_file() or p.stat().st_size>4_000_000:continue
     p=p.resolve()
     if p in found or self.out in p.parents or any(x in p.parts for x in ('.git','__pycache__','site-packages')):continue
     found.add(p);s=p.read_text(errors='replace');lines=s.splitlines();counts={}
     for k,pat in PAT.items():
      ids=[i for i,l in enumerate(lines) if re.search(pat,l,re.I)]
      if not ids:continue
      counts[k]=len(ids);f=handles[k];f.write(f'\n### {p} ({len(ids)} hits)\n')
      keep=sorted({j for i in ids for j in range(max(0,i-2),min(len(lines),i+3))});f.write('\n'.join(f'{j+1}: {lines[j]}' for j in keep)+'\n')
     if counts:
      index.append(dict(path=str(p),sha256=self.inputs.setdefault(str(p),sha(p)),**counts))
     if p.suffix=='.py' and ('train' in p.name.lower() or 'loss' in p.name.lower()):
      try:
       tree=ast.parse(s)
       for n in ast.walk(tree):
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and (re.search(r'loss|train_epoch|train_one|weighted_design_ce|normalize|checkpoint|select_best',n.name,re.I) or (n.name in ('main','parse_args') and 'dev4' in p.name)):
         blocks.write(f'\n### {p}:{n.lineno}-{n.end_lineno} {n.name}\n'+ '\n'.join(f'{i+1}: {lines[i]}' for i in range(n.lineno-1,n.end_lineno))+'\n')
      except SyntaxError:pass
  finally:
   for f in handles.values():f.close()
   blocks.close()
  pd.DataFrame(index).to_csv(self.out/'source_index.csv',index=False)
  self.record('source','inventory','REVIEW',f'{len(index)} matching source files; inspect actual entrypoints, not merely keyword hits')
  runroots=[self.root/'outputs/abweave_nmi_ablation_v1/full/seed_42',self.root/'outputs/xabgen_v35_sabdab2_dev4_retrain_20260728']+self.a.run_root
  manifest=[];f=(self.out/'run_config_evidence.txt').open('w')
  for base in runroots:
   if not base.is_dir():continue
   for p in sorted(base.rglob('*')):
    if not p.is_file() or p.suffix not in {'.json','.yaml','.yml','.txt','.log','.sh'}:continue
    if not re.search(r'config|args|identity|select|train|command|launch|audit|norm|manifest|log',p.name,re.I):continue
    if p.stat().st_size>20_000_000:continue
    self.input(p);manifest.append(str(p));lines=p.read_text(errors='replace').splitlines();f.write(f'\n### {p}\n')
    if p.suffix in {'.json','.yaml','.yml','.sh'} and len(lines)<=3000:f.write('\n'.join(lines)+'\n')
    else:f.write('\n'.join(f'{i+1}: {l}' for i,l in enumerate(lines) if re.search(r'dev4|loss|lambda|weight|seed|checkpoint|norm|lr|epoch|train_script|python|bootstrap',l,re.I))+'\n')
  f.close();arg_rows=[]
  for path in sorted(found):
   if path.suffix!='.sh' or not re.search(r'train|ablat|stage',path.name,re.I):continue
   for i,line in enumerate(path.read_text(errors='replace').splitlines(),1):
    for m in re.finditer(r'--((?:lambda_[\w]+)|(?:[\w]*dev4[\w]*norm[\w]*)|(?:lr)|(?:weight_decay))\s+([^\s\\]+)',line):
     arg_rows.append(dict(path=str(path),line=i,argument=m.group(1),value=m.group(2)))
  pd.DataFrame(arg_rows,columns=['path','line','argument','value']).to_csv(self.out/'launcher_argument_evidence.csv',index=False)
  self.record('training','historical_run_provenance','REVIEW' if manifest else 'BLOCKED',f'{len(manifest)} run metadata/log files; compare recorded effective arguments with trainer and checkpoint')
 def norms(self):
  base=self.root/'dataset/processed/developability/v35_new_split_20260728'; rows=[];scalers={}
  for b,n in [('graph',3467),('oas',80000),('thera',966)]:
   p=base/b/f'{b}_dev4.csv';q=base/b/f'{b}_dev4_train_norm.json'
   if not p.exists() or not q.exists():self.record('dev4',b,'BLOCKED',f'missing {p} or {q}');continue
   d=self.read(p);j=json.loads(self.input(q).read_text());scalers[b]=j['normalization'];t=d.loc[d['split'].astype(str).str.lower().eq('train'),DEV].apply(pd.to_numeric,errors='coerce');ok=len(t)==n and np.isfinite(t.to_numpy()).all() and j.get('fit_split')=='train' and j.get('ddof')==1 and j.get('n_fit')==n
   for k in DEV:
    mu=float(t[k].mean());sd=float(t[k].std(ddof=1));m=float(j['normalization'][k]['mean']);s=float(j['normalization'][k]['std']);same=np.isclose(mu,m,rtol=0,atol=1e-8) and np.isclose(sd,s,rtol=0,atol=1e-8) and s>0;ok=ok and same
    rows.append(dict(branch=b,descriptor=k,n_train=len(t),mean_recomputed=mu,std_recomputed=sd,mean_saved=m,std_saved=s,match=same))
   self.record('dev4',b+'_fit','PASS' if ok else 'FAIL',f'train-only ddof=1; {len(t)} rows; stored scaler compared')
  pd.DataFrame(rows).to_csv(self.out/'dev4_norm_recomputed.csv',index=False)
  if 'graph' in scalers and 'oas' in scalers:self.record('dev4','effective_oas_scaler','REVIEW','Graph and OAS standalone files differ='+str(scalers['graph']!=scalers['oas'])+'; actual OAS loss call must use Graph scaler to support manuscript. See training_source_hits and run_config_evidence.')
 def checkpoint(self):
  import torch
  p=self.a.checkpoint or self.root/'outputs/abweave_nmi_ablation_v1/full/seed_42/05_thera_dev4/epoch_checkpoints/epoch_082.pt'
  if not p.is_file():self.record('checkpoint','file','BLOCKED',str(p));return
  self.input(p)
  try:d=torch.load(p,map_location='cpu',weights_only=True)
  except Exception:
   if not self.a.trusted_pt:raise RuntimeError('Safe checkpoint load failed; use --trusted-pt ONLY for your own trusted files')
   d=torch.load(p,map_location='cpu',weights_only=False)
  def meta(v,depth=0):
   if torch.is_tensor(v):return {'shape':list(v.shape),'dtype':str(v.dtype),'values':v.tolist() if v.numel()<=32 else None}
   if isinstance(v,dict):return {str(k):meta(x,depth+1) for k,x in v.items() if not re.search(r'optimizer_state|scheduler_state',str(k))} if depth<6 else {'keys':list(map(str,v))[:100]}
   if isinstance(v,(list,tuple)):return [meta(x,depth+1) for x in v[:100]] if depth<6 else str(type(v))
   return v if isinstance(v,(str,int,bool,float,type(None))) else str(type(v))
  jwrite(self.out/'checkpoint_metadata.json',clean(meta(d)))
  cfg=d.get('config',{}) if isinstance(d,dict) else {};jwrite(self.out/'checkpoint_config.json',clean(meta(cfg)))
  self.record('checkpoint','metadata','REVIEW','Checkpoint configuration and tensor inventory extracted; no model execution or historical certification')
 def tables(self):
  # Find result headers without assuming similarly named files are final.
  roots=[self.root/'outputs/benchmark_A',self.root/'outputs/bioinformatics_revision/benchmarkB_three_models',self.root/'outputs/ablation_strict893',self.root/'outputs/abweave_nmi_ablation_v1']+self.a.result_root
  rows=[]
  for b in roots:
   if not b.is_dir():continue
   for p in b.rglob('*.csv'):
    if not re.search(r'cluster_statistics|target_(means|values)|candidate_results|candidate_CA_scores|epitope_intervention|common944|summary|statistics|eligibility',p.name,re.I):continue
    try:
     with p.open(encoding='utf-8-sig',errors='replace',newline='') as f:cols=next(csv.reader(f))
     rows.append({'path':str(p),'size':p.stat().st_size,'columns':'|'.join(cols)})
    except Exception:continue
  pd.DataFrame(rows).drop_duplicates('path').to_csv(self.out/'result_inventory.csv',index=False) if rows else pd.DataFrame(columns=['path','size','columns']).to_csv(self.out/'result_inventory.csv',index=False)
  self.record('results','inventory','REVIEW',f'{len(rows)} result tables; select frozen analysis paths, not newest mtime')
 def graph(self):
  import torch,importlib.util
  root=self.a.graph_root or self.root/'dataset/processed/sabdab_graph_v4_train'; files=sorted((root/'test').glob('*.pt'))
  if not files:raise ValueError('no test PTs')
  if not self.a.trusted_pt:raise ValueError('graph audit imports your preprocessing source and reads PT; explicitly pass --trusted-pt for your own files')
  p=self.a.mask_source
  if not p:
   candidates=[self.root/'utils/structure_inputs_v35.py',self.root/'scripts/utils/structure_inputs_v35.py'];p=next((x for x in candidates if x.is_file()),None)
  if p is None or not p.is_file():raise ValueError('specify --mask-source exact structure_inputs_v35.py')
  self.input(p);spec=importlib.util.spec_from_file_location('audit_mask_module',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  rng=np.random.default_rng(2026);files=files if self.a.n_graph==0 else [files[i] for i in sorted(rng.choice(len(files),min(len(files),self.a.n_graph),replace=False))];rows=[]
  for f in files:
   try:
    self.input(f);d=torch.load(f,map_location='cpu',weights_only=False);m=d['node_mask_design'].bool()|d['cdr_mask'].bool();role=d['chain_role_ids'];expected=torch.stack([(role==0),(role==1),(role==2),d['cdr_mask'].bool(),d['framework_mask'].bool(),d['node_mask_design'].bool(),d['node_mask_fixed'].bool()],1).float()
    x=mod.prepare_graph_inputs(d,mask_plm=True,mask_scalar_dims=None,mask_structure=True,structure_noise_std=0.,mask_epitope=True,edge_sanitize_mode='rebuild',edge_rebuild_knn=16)
    def zero(k):return bool(torch.all(x[k][m]==0)) if k in x and x[k] is not None else None
    plm=x.get('node_plm_emb_masked');original=d.get('node_plm_emb');fw=(~m)&(role<=1);src,dst=x['edge_index'];t=m[src]|m[dst]
    rows.append(dict(file=str(f),sample_id=str(d.get('sample_id',f.stem)),n_nodes=len(m),n_masked=int(m.sum()),scalar_matches_7_flags=bool(torch.equal(d['node_scalar'].float(),expected)),scalar_retained=bool(torch.equal(d['node_scalar'],x['node_scalar_masked'])),tokens_masked=bool(torch.all(x['seq_tokens_masked'][m]==getattr(mod,'MASK_TOKEN_ID',21))),plm_masked_zero=zero('node_plm_emb_masked'),epitope_features_masked_zero=zero('node_epitope_feat_masked'),framework_plm_unchanged=bool(torch.equal(plm[fw],original[fw])) if plm is not None and original is not None else None,framework_plm_nonzero=int(torch.count_nonzero(plm[fw])) if plm is not None else None,unmasked_coords_unchanged=bool(torch.equal(x['node_pos_input'][~m],d['node_pos'][~m])),masked_coords_max_shift=float(torch.norm(x['node_pos_input'][m]-d['node_pos'][m],dim=-1).max()) if m.any() else None,incident_edges=int(t.sum()),incident_edge_nonseq_attributes_zero=bool(torch.all(x['edge_scalar'][t,1:]==0)),error=''))
   except Exception as e:rows.append(dict(file=str(f),error=repr(e)))
  df=pd.DataFrame(rows);df.to_csv(self.out/'graph_mask_audit.csv',index=False)
  for k in ['scalar_matches_7_flags','scalar_retained','tokens_masked','plm_masked_zero','epitope_features_masked_zero','unmasked_coords_unchanged','incident_edge_nonseq_attributes_zero']:
   v=df.get(k,pd.Series(dtype=bool));status='FAIL' if v.eq(False).any() else ('PASS' if len(v)==len(files) and v.eq(True).all() else 'BLOCKED');self.record('graph',k,status,f'{v.eq(True).sum()}/{len(files)} true; {v.eq(False).sum()} false; missing={v.isna().sum()}')
  self.record('graph','contextual_plm','REVIEW','Framework embeddings retained after masking; use esm_probe.py to compare native-chain and masked-chain representations. Masking at CDR nodes alone cannot prove absence of contextual leakage.')
 def edgecases(self):
  # Compare explicit counts where available. Reference conventions do not override production conventions.
  rows=[]
  for a,b,i in [(5,5,5),(5,5,0),(5,0,0),(0,5,0),(0,0,0),(5,3,2)]:
   rows.append({'n_native':a,'n_pred':b,'n_overlap':i,'fnat_if_defined':i/a if a else None,'precision_if_defined':i/b if b else None,'f1_set_formula_if_defined':2*i/(a+b) if a+b else None})
  pd.DataFrame(rows).to_csv(self.out/'contact_reference_edgecases.csv',index=False)
  self.record('metrics','reference_edgecases','REVIEW','Reference counts generated; verify actual scorer using --metric-table or boundary_probe.py adapter. Undefined recall/precision are not silently changed to zero.')
  for p in self.a.metric_table:
   d=self.read(p);cols=['n_native','n_pred','n_overlap','fnat','precision','f1'];
   if not set(cols)<=set(d):self.record('metrics',str(p),'BLOCKED','requires normalized columns '+str(cols));continue
   for k in cols:d[k]=pd.to_numeric(d[k],errors='coerce')
   a,b,i=d.n_native,d.n_pred,d.n_overlap;bad=(~np.isfinite(d[cols[:3]]).all(axis=1))|(a<0)|(b<0)|(i<0)|(i>np.minimum(a,b))|((d[cols[:3]]%1)!=0).any(axis=1);d['invalid_counts']=bad
   for k,den,num in [('fnat',a,i),('precision',b,i),('f1',a+b,2*i)]:
    valid=den.gt(0)&~bad;d[k+'_expected']=num/den.replace(0,np.nan);d[k+'_mismatch_defined']=valid&~np.isclose(d[k],d[k+'_expected'],atol=1e-6,rtol=0,equal_nan=False)
   d.to_csv(self.out/('metric_counts_'+hashlib.sha256(str(p).encode()).hexdigest()[:8]+'.csv'),index=False);fail=bad.any() or d.filter(like='_mismatch_defined').any().any();self.record('metrics',str(p),'FAIL' if fail else 'REVIEW','Defined denominators checked; inspect undefined-denominator rows and production source')
 def skempi(self):
  if not self.a.skempi_table:
   rows=[]
   for root in [self.root/'outputs',self.root/'dataset',self.root.parent/'XAbGen-D/outputs',self.root.parent/'XAbGen-D/data/processed']+self.a.result_root:
    if not root.is_dir():continue
    for path in root.rglob('*.csv'):
     if 'skempi' not in str(path).lower() or not re.search(r'pred|test|split|eval|metric|rank|design|manifest',path.name,re.I):continue
     try:
      with path.open(encoding='utf-8-sig',errors='replace') as f: cols=next(csv.reader(f))
      rows.append({'path':str(path),'columns':'|'.join(cols)})
     except Exception:continue
   pd.DataFrame(rows,columns=['path','columns']).to_csv(self.out/'skempi_inventory.csv',index=False);self.record('skempi','heldout_predictions','BLOCKED',f'{len(rows)} possible CSVs inventoried; supply --skempi-table normalized CSV: split,pdb_id,mutation_id,y_true,y_pred; optional group_id, wt_sequence,mut_sequence');return
  d=self.read(self.a.skempi_table);required={'split','pdb_id','mutation_id','y_true','y_pred'}
  if not required<=set(d):raise ValueError('SKEMPI missing '+str(required-set(d)))
  d['split']=d.split.astype(str).str.lower();d['pdb_id']=d.pdb_id.astype(str).str.lower();over=[]
  for key in ['pdb_id','mutation_id','group_id','wt_sequence','mut_sequence']:
   if key not in d:continue
   for s,t in [('train','val'),('train','test'),('val','test')]:
    n=len(set(d.loc[d.split.eq(s),key].dropna())&set(d.loc[d.split.eq(t),key].dropna()));over.append(dict(key=key,first=s,second=t,overlap=n))
  pd.DataFrame(over).to_csv(self.out/'skempi_overlap.csv',index=False)
  test=d[d.split.eq('test')].copy();x=pd.to_numeric(test.y_true,errors='coerce');y=pd.to_numeric(test.y_pred,errors='coerce');valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid]
  if len(x)<2:raise ValueError('need at least 2 finite held-out predictions')
  metrics={'n_test':len(test),'n_valid':len(x),'n_pdb':test.loc[valid,'pdb_id'].nunique(),'mae':float(abs(x-y).mean()),'rmse':float(np.sqrt(((x-y)**2).mean())),'pearson':x.corr(y),'spearman':x.rank().corr(y.rank()),'duplicate_test_mutation_ids':int(test.mutation_id.duplicated().sum())}
  jwrite(self.out/'skempi_test_metrics.json',clean(metrics));self.record('skempi','heldout_metrics','REVIEW',metrics);self.record('skempi','split_overlap','REVIEW','See skempi_overlap.csv; interpret mutation IDs in their complex context; verify homolog/component split and sign/unit. No experimental candidate ranking is established by proxy metrics.')
  if not self.a.ranking_table:self.record('skempi','ranking','BLOCKED','No frozen candidate ranking table supplied')
  if self.a.ranking_table:
   d=self.read(self.a.ranking_table);req={'sample_id','candidate_id','selected','pred_ddg'}
   if not req<=set(d):raise ValueError('ranking CSV requires '+str(req))
   if d.duplicated(['sample_id','candidate_id']).any() or not d.selected.isin([0,1]).all():raise ValueError('duplicate candidates or invalid selected flag')
   d['pred_ddg']=pd.to_numeric(d.pred_ddg,errors='coerce');r=d.groupby(['sample_id','selected']).pred_ddg.agg(['mean','count']).reset_index();r.to_csv(self.out/'skempi_ranking_proxy.csv',index=False);self.record('skempi','ranking','REVIEW','Selected vs nonselected predicted ddG by target; selection bias expected; not experimental validation')

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path,required=True);p.add_argument('--sections',default='source,dev4,checkpoint,results,graph,metrics,skempi');p.add_argument('--source-root',type=Path,action='append',default=[]);p.add_argument('--run-root',type=Path,action='append',default=[]);p.add_argument('--result-root',type=Path,action='append',default=[]);p.add_argument('--graph-root',type=Path);p.add_argument('--mask-source',type=Path);p.add_argument('--checkpoint',type=Path);p.add_argument('--trusted-pt',action='store_true');p.add_argument('--n-graph',type=int,default=20,help='0 = all test graphs');p.add_argument('--metric-table',type=Path,action='append',default=[]);p.add_argument('--skempi-table',type=Path);p.add_argument('--ranking-table',type=Path);a=p.parse_args()
 if a.n_graph<0: p.error('n-graph must be nonnegative')
 if not a.root.is_dir():p.error('root does not exist')
 a.out.mkdir(parents=True,exist_ok=False);A=Audit(a); funcs={'source':A.sources,'dev4':A.norms,'checkpoint':A.checkpoint,'results':A.tables,'graph':A.graph,'metrics':A.edgecases,'skempi':A.skempi}
 for k in a.sections.split(','):
  if k not in funcs:p.error('unknown section '+k)
  A.guarded(k,funcs[k])
 A.finish();return 2 if any(r['status']=='FAIL' for r in A.rows) else 0
if __name__=='__main__':sys.exit(main())
