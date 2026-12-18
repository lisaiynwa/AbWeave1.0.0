#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AbWeave: reuse original Benchmark A / common950 developability and SKEMPI
proxy scores; pair EXACT candidate identities against strict893 native-full B scores.

No inference, training, binding free energy or OpenMM runs. Python >=3.10,
requirements pandas numpy matplotlib. Fail closed on candidate mismatches and NaNs.
"""
from __future__ import annotations
import argparse, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

V = ['full','node_only','node_pair','recycle1','no_interface','no_oas','no_pairdist']
EXPECTED_TARGETS=893
EXPECTED_DRAWS=10
ALIAS={
 'developability_penalty':['developability_penalty','dev_penalty'],
 'thera_dev4_penalty':['thera_dev4_penalty','therapeutic_dev4_penalty'],
 'skempi_pred_ddg_kcal_mol':['skempi_pred_ddg_kcal_mol','skempi_pred_ddg','skempi_ddg_pred'],
 'FvNetCharge':['FvNetCharge','fv_net_charge'],
 'FvCSP':['FvCSP','fv_csp'],
 'FvChargeAsymmetry':['FvChargeAsymmetry','fv_charge_asymmetry'],
 'HISum':['HISum','hi_sum'],
 'CDRHydrophobicityMean':['CDRHydrophobicityMean'],
 'CDRHydrophobicFraction':['CDRHydrophobicFraction'],
 'CDRPositiveChargeCount':['CDRPositiveChargeCount'],
 'CDRNegativeChargeCount':['CDRNegativeChargeCount'],
 'N_Glycosylation_NXS_T_Count':['N_Glycosylation_NXS_T_Count','N_Glycosylation_NXS_T_Flag'],
 'Deamidation_NG_NS_NT_Count':['Deamidation_NG_NS_NT_Count'],
 'Deamidation_NQ_Count':['Deamidation_NQ_Count'],
 'Isomerization_DG_DS_Count':['Isomerization_DG_DS_Count'],
 'UnpairedCys_Fv':['UnpairedCys_Fv'],
 'UnpairedCys_CDR':['UnpairedCys_CDR'],
 'SequenceLiabilityCount':['SequenceLiabilityCount'],
 'HighHydrophobicCDR_Flag':['HighHydrophobicCDR_Flag'],
 'HighAbsFvCharge_Flag':['HighAbsFvCharge_Flag'],
}
REQUIRED=['developability_penalty','thera_dev4_penalty','skempi_pred_ddg_kcal_mol','FvNetCharge','HISum']
STRUCT={
 'contact_f1':['B_nativefull_contact_f1','B_contact_f1'],
 'fnat':['B_nativefull_fnat','B_fnat'],
 'native_epitope_f1':['B_nativefull_native_epitope_f1','B_native_epitope_f1'],
 'contact_precision':['B_nativefull_contact_precision','B_contact_precision'],
}
FROZEN_ID=['target_id','sample_id']
CAND_ID=['design_id','candidate_id','raw_draw_id','draw_id','occurrence_id','raw_id']
SEQ_ID=['candidate_seq','design_seq','designed_seq']


def die(msg): raise SystemExit('[STOP] '+str(msg))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for ch in iter(lambda:f.read(1<<20),b''):h.update(ch)
 return h.hexdigest()
def choose(columns,opts,optional=False):
 found=[c for c in opts if c in columns]
 if not found and not optional: die(f'No column among {opts}; available={list(columns)[:70]}')
 return found[0] if found else None

def read_csv(path,cols=None):
 p=Path(path)
 if not p.is_file():die(f'File missing: {p}')
 # IDs must preserve leading zeroes and mixed alphanumeric design IDs.
 d=pd.read_csv(p,low_memory=False,dtype={k:'string' for k in ['sample_id','target_id','variant','design_id','candidate_id','draw_id','raw_draw_id','occurrence_id','raw_id','pdb_id'] if k in pd.read_csv(p,nrows=0).columns})
 if cols is not None: return d[[k for k in cols if k in d.columns]]
 return d

def normids(s):
 return s.astype('string').str.strip().str.replace(r'\.0$', '',regex=True).astype(str)

def frozen(path):
 d=read_csv(path);c=choose(d.columns,FROZEN_ID)
 t=set(normids(d[c]));t.discard('');t.discard('<NA>')
 if len(t)!=EXPECTED_TARGETS:die(f'Frozen unique target IDs {len(t)} != {EXPECTED_TARGETS}')
 if 'pdb_id' in d:
  m=d[[c,'pdb_id']].drop_duplicates();m[c]=normids(m[c]);m['pdb_id']=normids(m['pdb_id']);m=m.set_index(c)['pdb_id']
  if m.index.duplicated().any():die('Frozen target has duplicated, conflicting pdb_id')
 else:
  # Explicitly deterministic PDB grouping from target convention; documented.
  m=pd.Series({x: re.match(r'^pdb_([a-zA-Z0-9]+)_',x).group(1) if re.match(r'^pdb_([a-zA-Z0-9]+)_',x) else x for x in t})
 return t,m

def key_check(d,context,expected=None):
 if d.duplicated(['variant','sample_id']).all():die(f'{context}: invalid variant/target columns')
 counts=d.groupby(['variant','sample_id']).size()
 if expected is not None:
  req=pd.MultiIndex.from_product([V,sorted(expected)],names=['variant','sample_id'])
  if len(counts)!=len(req) or not counts.index.difference(req).empty or not req.difference(counts.index).empty:
   miss=req.difference(counts.index);extra=counts.index.difference(req)
   die(f'{context}: target+variant coverage differs: missing={len(miss)},extra={len(extra)}, examples={list(miss[:3])}')
 if not counts.eq(EXPECTED_DRAWS).all():die(f'{context}: not 10 occurrences: {counts[counts!=10].head().to_dict()}')

def legacy_file(legacy_root,v):
 p=Path(legacy_root)/f'{v}_seed42'/'03_original_skempi_predictions.csv'
 if not p.is_file(): die(f'Missing original per-candidate 03 SKEMPI file: {p}; DO NOT substitute aggregate original_metrics_summary.csv')
 return p

def prepare_legacy(root,tgt):
 frames=[];sources={};metric_src={};total_legacy={}
 for v in V:
  p=legacy_file(root,v);d=read_csv(p)
  tc=choose(d.columns,FROZEN_ID)
  d=d.rename(columns={tc:'sample_id'}) if tc!='sample_id' else d
  d['sample_id']=normids(d.sample_id)
  if 'variant' in d:
   vals=set(normids(d.variant));
   if vals!={v}:die(f'{p}: variant mismatch: {vals}')
  d['variant']=v
  n_targets=d.sample_id.nunique(); n=len(d)
  if n_targets < EXPECTED_TARGETS:die(f'{p}: only {n_targets} targets; expected at least {EXPECTED_TARGETS}')
  total_legacy[v]={'rows':int(n),'targets':int(n_targets),'outside_strict':int((~d.sample_id.isin(tgt)).sum())}
  for metric,alternatives in ALIAS.items():
   col=choose(d.columns,alternatives,optional=True)
   if col:
    if metric in d and col!=metric:die(f'{p}: ambiguous alias {metric}')
    d[metric]=pd.to_numeric(d[col].replace({'True':1,'False':0,'true':1,'false':0}),errors='coerce')
    metric_src.setdefault(metric,{})[v]=col
   elif metric in REQUIRED:die(f'{p}: required existing Benchmark A metric {metric} absent')
  d=d[d.sample_id.isin(tgt)].copy()
  if len(d)!=EXPECTED_TARGETS*EXPECTED_DRAWS:die(f'{p}: strict893 selected {len(d)} rows; expected 8930')
  for metric in REQUIRED:
   if not np.isfinite(d[metric].to_numpy(float)).all():die(f'{p}: nonfinite required {metric}: {d[metric].isna().sum()}')
  # Keep raw ID aliases and sequences for exact matching. No target-level summary allowed.
  keep=list(dict.fromkeys(['variant','sample_id']+[x for x in CAND_ID+SEQ_ID if x in d]+[x for x in ALIAS if x in d]))
  frames.append(d[keep]);sources[str(p)]=sha(p)
 a=pd.concat(frames,ignore_index=True)
 key_check(a,'legacy',tgt)
 return a,sources,metric_src,total_legacy

def prepare_structure(path,tgt):
 d=read_csv(path)
 if 'sample_id' not in d:
  tc=choose(d.columns,FROZEN_ID);d=d.rename(columns={tc:'sample_id'})
 d['sample_id']=normids(d.sample_id)
 if 'variant' not in d:die('Structure manifest lacks variant')
 d['variant']=normids(d.variant)
 if set(d.variant)-set(V):die(f'Unknown variants {set(d.variant)-set(V)}')
 d=d[d.sample_id.isin(tgt)].copy()
 key_check(d,'structure manifest',tgt)
 mapping={}
 for metric,opts in STRUCT.items():
  c=choose(d.columns,opts)
  mapping[metric]=c
  d[metric]=pd.to_numeric(d[c],errors='coerce')
  if not np.isfinite(d[metric].to_numpy(float)).all():die(f'{path}: invalid {c}: {d[metric].isna().sum()}')
 for m in ['contact_f1','fnat','native_epitope_f1','contact_precision']:
  if ((d[m]<0)|(d[m]>1)).any():die(f'{path}: {m} outside [0,1]')
 keep=list(dict.fromkeys(['variant','sample_id']+[x for x in CAND_ID+SEQ_ID if x in d]+list(STRUCT)))
 return d[keep].copy(),mapping

def key_unique(d,c,label):
 if c not in d: return False
 s=normids(d[c])
 if s.isin(['','nan','<NA>','None']).any():return False
 return not pd.DataFrame({'v':d.variant,'t':d.sample_id,'k':s}).duplicated().any()

def merge_exact(st,lg,sk,lk):
 x=st.copy();y=lg.copy()
 x['_key']=normids(x[sk]);y['_key']=normids(y[lk])
 if (x['_key'].isin(['','nan','<NA>'])).any() or (y['_key'].isin(['','nan','<NA>'])).any():
  raise ValueError('blank candidate IDs')
 if not key_unique(x,'_key','struct') or not key_unique(y,'_key','legacy'):
  raise ValueError('duplicate candidate keys')
 # Never allow silent suffix overwriting, isolate legacy metrics and candidate_seq.
 metric_cols=[z for z in ALIAS if z in y]
 lc=['variant','sample_id','_key']+metric_cols
 if choose(y.columns,SEQ_ID,optional=True):lc.append(choose(y.columns,SEQ_ID))
 z=x.merge(y[lc],on=['variant','sample_id','_key'],how='left',validate='one_to_one',indicator=True,suffixes=('','__legacy'))
 if not z['_merge'].eq('both').all():
  raise ValueError(f'unmatched structure keys: {z._merge.value_counts().to_dict()}')
 if len(z)!=len(y):raise ValueError(f'legacy keys unmatched {len(y)-len(z)}')
 # Identity check if both source tables expose candidate sequence.
 sx=choose(st.columns,SEQ_ID,optional=True)
 sy=choose(lg.columns,SEQ_ID,optional=True)
 verified=False
 if sx and sy:
  sx2=sx if sx not in lc else sx
  ly=sy+'__legacy' if sy in x.columns else sy
  if ly not in z:raise ValueError('sequence comparison column absent')
  a=z[sx2].astype('string').str.strip().str.upper()
  b=z[ly].astype('string').str.strip().str.upper()
  if a.isna().any() or b.isna().any():raise ValueError('sequence contains missing values')
  neq=(a!=b)
  if neq.any():
   bad=z.loc[neq,['variant','sample_id','_key']].head(5).to_dict('records')
   raise ValueError(f'candidate sequence mismatch (n={int(neq.sum())}): {bad}')
  verified=True
 z=z.drop(columns=['_merge'])
 return z,verified

def merge_by_sequence(st,lg):
 sx=choose(st.columns,SEQ_ID,optional=True)
 sy=choose(lg.columns,SEQ_ID,optional=True)
 if not sx or not sy:die('Sequence join requested but sequence column absent in structure or legacy data')
 x=st.copy();y=lg.copy()
 for d,c in [(x,sx),(y,sy)]:
  d['_seq_key']=d[c].astype('string').str.upper().str.strip()
  if d['_seq_key'].isna().any() or d['_seq_key'].eq('').any():die('Blank sequence prevents sequence join')
 # Equal multisets of sequence occurrences is stronger than set equality.
 k=['variant','sample_id','_seq_key']
 ax=x.groupby(k).size().rename('struct_count')
 ay=y.groupby(k).size().rename('legacy_count')
 chk=pd.concat([ax,ay],axis=1).fillna(0)
 bad=chk[chk.struct_count.ne(chk.legacy_count)]
 if not bad.empty:die('Sequence occurrence multiset mismatch: '+str(bad.head(5).to_dict('index')))
 metric_cols=[z for z in ALIAS if z in y]
 # A repeated sequence is safe to join only if every legacy score is equal.
 badscore=[]
 for metric in metric_cols:
  u=y.groupby(k)[metric].agg(lambda z: z.dropna().nunique())
  if u.gt(1).any():badscore.append((metric,u[u.gt(1)].head().to_dict()))
 if badscore:die('Repeated sequence yields differing legacy metric values; cannot match candidates by sequence: '+str(badscore[:3]))
 q=y[k+metric_cols].drop_duplicates(subset=k)
 z=x.merge(q,on=k,how='left',validate='many_to_one',indicator=True)
 if not z._merge.eq('both').all() or len(z)!=len(x):die('Sequence join incomplete')
 z=z.drop(columns=['_merge'])
 return z,True

def select_join(st,lg,args):
 if args.join_by_sequence:
  z,ok=merge_by_sequence(st,lg)
  return z,'candidate_seq','candidate_seq',ok
 if args.struct_key or args.legacy_key:
  if not(args.struct_key and args.legacy_key):die('Both --struct-key and --legacy-key required')
  sk,lk=args.struct_key,args.legacy_key
  if sk not in st or lk not in lg:die(f'Explicit join fields not present: {sk} / {lk}')
  try:z,verified=merge_exact(st,lg,sk,lk)
  except Exception as e:die(f'Explicit join invalid: {e}')
  return z,sk,lk,verified
 candidates=[('design_id','design_id'),('candidate_id','candidate_id'),('raw_draw_id','raw_draw_id'),('draw_id','draw_id'),('design_id','candidate_id'),('candidate_id','design_id')]
 errors=[];valid=[]
 for sk,lk in candidates:
  if sk not in st or lk not in lg:continue
  try:
   z,verified=merge_exact(st,lg,sk,lk)
   valid.append((sk,lk,z,verified))
  except Exception as e:errors.append(f'{sk}/{lk}: {str(e)[:180]}')
 if not valid:die('No verified exact candidate-ID join; use --struct-key / --legacy-key only after inspecting IDs. '+repr(errors))
 # multiple plausible joins must agree on the joined data, otherwise ambiguity.
 best=valid[0]
 for sk,lk,z,verified in valid[1:]:
  cols=REQUIRED
  # compare by row position in STRUCTURE original order, not candidate key sorting.
  a=best[2][cols].to_numpy(float)
  b=z[cols].to_numpy(float)
  if not np.allclose(a,b,equal_nan=True,rtol=0,atol=1e-10):
   die(f'Ambiguous candidate join: {best[0]}/{best[1]} and {sk}/{lk} yield different scores. Select a validated key explicitly.')
 return best[2],best[0],best[1],best[3]

def parse_scenarios(path):
 obj=json.loads(Path(path).read_text())
 if not isinstance(obj,dict) or 'scenarios' not in obj:die('Threshold file requires scenarios array')
 seen=set();out=[]
 for scen in obj['scenarios']:
  name=scen['name']
  if not re.fullmatch(r'[a-z0-9_]+',name) or name in seen:die(f'Bad/duplicate scenario {name}')
  seen.add(name)
  def spec(key):
   t=scen.get(key,{})
   if not isinstance(t,dict):die(f'{name}.{key} must be object')
   for m,z in t.items():
    if not isinstance(z,dict) or z.get('op') not in ['<=','>=','=='] or not isinstance(z.get('value'),(int,float)):
     die(f'Invalid threshold {name}.{key}.{m}: {z}')
   return t
  dev=spec('dev');inter=spec('interface');sk=spec('skempi')
  if not dev or not inter:die(f'{name}: dev and interface thresholds are required')
  out.append((name,dev,inter,sk))
 return obj,out

def test_threshold(frame,conds,what):
 passed=pd.Series(True,index=frame.index)
 for m,thr in conds.items():
  if m not in frame:die(f'No column for {what} threshold: {m}')
  v=pd.to_numeric(frame[m],errors='coerce')
  if v.isna().any():die(f'Nonfinite {m}, cannot compute joint pass')
  op,cut=thr['op'],float(thr['value'])
  if op=='<=': passed &= v<=cut
  elif op=='>=':passed &= v>=cut
  else:passed &= v==cut
 return passed

def decorate(frame,scenarios):
 d=frame.copy()
 for name,dev,inter,sk in scenarios:
  d[f'{name}__dev']=test_threshold(d,dev,'dev')
  d[f'{name}__interface']=test_threshold(d,inter,'interface')
  d[f'{name}__joint_dev_interface']=d[f'{name}__dev']&d[f'{name}__interface']
  if sk:
   d[f'{name}__skempi']=test_threshold(d,sk,'skempi')
   d[f'{name}__joint_plus_skempi']=d[f'{name}__joint_dev_interface']&d[f'{name}__skempi']
 return d

def pareto_frontier(frame):
 """Per target, frontier among ALL 70 model candidates. Lower penalties and
 SKEMPI are computational proxies, not experimental endpoints.
 """
 d=frame.copy()
 for c in ['pareto_dev_interface_70','pareto_dev_interface_skempi_70']:
  d[c]=False
 for sid,g in d.groupby('sample_id',sort=False):
  x=g[['developability_penalty','contact_f1','skempi_pred_ddg_kcal_mol']].to_numpy(float)
  for outcol,axes in [('pareto_dev_interface_70',[0,1]),('pareto_dev_interface_skempi_70',[0,1,2])]:
   y=x.copy();y[:,1]*=-1
   y=y[:,axes]
   # 70x70 matrix, row j dominates column i iff all <= and one <.
   better=(y[:,None,:]<=y[None,:,:]).all(axis=2)&(y[:,None,:]<y[None,:,:]).any(axis=2)
   nondominated=~better.any(axis=0)
   d.loc[g.index,outcol]=nondominated
 return d

def aggregate(frame):
 keys=['sample_id','variant']
 metric_cols=[m for m in ALIAS if m in frame and np.isfinite(pd.to_numeric(frame[m],errors='coerce')).all()]
 metric_cols +=[m for m in STRUCT]
 passes=[c for c in frame if ('__' in c and (c.endswith('__dev') or c.endswith('__interface') or c.endswith('__skempi') or c.endswith('__joint_dev_interface') or c.endswith('__joint_plus_skempi'))) or c in ['pareto_dev_interface_70','pareto_dev_interface_skempi_70']]
 agg={m:'mean' for m in metric_cols+passes}
 t=frame.groupby(keys,as_index=False).agg(agg)
 for x in passes:
  anypass=frame.groupby(keys)[x].any().reset_index(name=f'{x}__pass_at_10')
  t=t.merge(anypass,on=keys,how='left',validate='one_to_one')
 # Optional sequence diversity if all have same verified sequence per row (not canonical CDR)
 seq=choose(frame.columns,SEQ_ID,optional=True)
 if seq:
  n=frame.groupby(keys)[seq].nunique().reset_index(name='candidate_sequence_unique_rate')
  n['candidate_sequence_unique_rate']/=EXPECTED_DRAWS
  t=t.merge(n,on=keys,validate='one_to_one')
 return t,passes,metric_cols

def cluster_bootstrap(d,clusters,nboot,rng):
 # Resample PDB clusters; weighted by number of targets within each PDB.
 dd=pd.DataFrame({'cluster':clusters,'val':d}).groupby('cluster',sort=True).val.agg(['sum','count'])
 sums=dd['sum'].to_numpy(float);cnts=dd['count'].to_numpy(int)
 k=len(sums);samples=np.empty(nboot)
 for start in range(0,nboot,250):
  nb=min(250,nboot-start); idx=rng.integers(0,k,size=(nb,k))
  samples[start:start+nb]=sums[idx].sum(axis=1)/cnts[idx].sum(axis=1)
 return float(np.quantile(samples,.025)),float(np.quantile(samples,.975)),k

def perm_p(d,clusters,nperm,rng):
 gg=pd.DataFrame({'cluster':clusters,'val':d}).groupby('cluster',sort=True).val.sum().to_numpy(float)
 obs=abs(float(d.mean()))
 n=len(d);hit=0
 for start in range(0,nperm,300):
  nn=min(300,nperm-start)
  flip=rng.choice([-1.0,1.0],size=(nn,len(gg)))
  hit+=int((np.abs(flip@gg)/n>=obs-1e-13).sum())
 return (hit+1)/(nperm+1)

def bh(values):
 x=np.asarray(values,float);q=np.empty_like(x)
 idx=np.argsort(x);k=len(x)
 qq=np.minimum.accumulate((x[idx]*k/np.arange(1,k+1))[::-1])[::-1]
 q[idx]=np.minimum(1,qq)
 return q

def stats(t,pdb_map,nboot,nperm,seed):
 metrics=[c for c in t if c not in ['sample_id','variant'] and pd.api.types.is_numeric_dtype(t[c])]
 rng=np.random.default_rng(seed)
 absolute=[];paired=[];hier=[]
 for m in metrics:
  q=t.pivot(index='sample_id',columns='variant',values=m).sort_index()
  if q.shape!=(EXPECTED_TARGETS,len(V)) or not set(V).issubset(q.columns) or q.isna().any().any():
   die(f'Target-level metric {m} coverage incomplete or has nonfinite: {q.shape}')
  clusters=np.array([pdb_map[x] for x in q.index]);nc=len(set(clusters))
  for v in V:
   y=q[v].to_numpy(float)
   lo,hi,_=cluster_bootstrap(y,clusters,nboot,rng)
   absolute.append({'metric':m,'variant':v,'mean':float(y.mean()),'ci95_low':lo,'ci95_high':hi,'n_targets':len(y),'n_pdb_clusters':nc})
  comparisons=[('full',v) for v in V if v!='full']
  if m in ['contact_f1','developability_penalty','thera_dev4_penalty','skempi_pred_ddg_kcal_mol']:
   comparisons.append(('node_pair','node_only'))
  for a,b in comparisons:
   diff=(q[a].to_numpy(float)-q[b].to_numpy(float))
   lo,hi,_=cluster_bootstrap(diff,clusters,nboot,rng)
   p=perm_p(diff,clusters,nperm,rng)
   paired.append({'metric':m,'contrast':f'{a}_minus_{b}', 'mean_delta':float(diff.mean()),'ci95_low':lo,'ci95_high':hi,'p_exploratory':p,'n_targets':len(diff),'n_pdb_clusters':nc,'frac_a_higher':float(np.mean(diff>0))})
 absdf=pd.DataFrame(absolute);pairdf=pd.DataFrame(paired)
 pairdf['q_bh_exploratory_all']=bh(pairdf['p_exploratory'].values)
 return absdf,pairdf

def figures(absdf,pairdf,outdir,scenario_name):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 # Local figure style; only script output, not user-visible python chart.
 chosen=[('developability_penalty','Developability penalty (lower)'),('thera_dev4_penalty','Thera-DEV4 penalty (lower)'),('skempi_pred_ddg_kcal_mol','SKEMPI-predicted ΔΔG (lower)')]
 chosen +=[(f'{scenario_name}__joint_dev_interface','Interface + developability pass rate')]
 chosen +=[(f'{scenario_name}__joint_plus_skempi','Interface + developability + SKEMPI pass rate')]
 chosen=[a for a in chosen if a[0] in set(absdf.metric)]
 fig,axs=plt.subplots(1,len(chosen),figsize=(4.15*len(chosen),4),layout='constrained')
 axs=np.atleast_1d(axs)
 for ax,(m,title) in zip(axs,chosen):
  d=absdf[absdf.metric.eq(m)].set_index('variant').loc[V]
  y=np.arange(len(V));means=d['mean'].to_numpy(float)
  lower=means-d['ci95_low'].to_numpy(float);upper=d['ci95_high'].to_numpy(float)-means
  ax.errorbar(means,y,xerr=np.vstack([lower,upper]),fmt='o',capsize=2.2,color='steelblue')
  ax.set_yticks(y,V,fontsize=8);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
  ax.set_title(title,fontsize=9,loc='left');ax.set_xlabel('Target-equal mean; PDB-cluster 95% CI')
 for fmt in ['png','pdf']:
  fig.savefig(outdir/('Fig_developability_joint.'+fmt),dpi=210,bbox_inches='tight')
 plt.close(fig)

def inspect(args):
 target,pdb=frozen(args.strict)
 print('[STRICT]',len(target),'target IDs; PDB clusters',len(set(pdb.values)))
 for v in V:
  p=legacy_file(args.legacy_root,v)
  d=pd.read_csv(p,nrows=0); col=d.columns.tolist()
  metric={k:choose(col,alt,optional=True) for k,alt in ALIAS.items()}
  print(f'[{v}]',p)
  print('   ids:',[x for x in FROZEN_ID+CAND_ID+SEQ_ID if x in col])
  print('   metrics:',{k:z for k,z in metric.items() if z})
 st=pd.read_csv(args.structure_manifest,nrows=0);print('[STRUCT]',args.structure_manifest)
 print('   ids:',[x for x in FROZEN_ID+CAND_ID+SEQ_ID if x in st.columns])
 print('   struct:',{k:choose(st.columns,cols,optional=True) for k,cols in STRUCT.items()})
 print('[NOTE] Inspect data and run; any missing exact candidate IDs will STOP instead of using row order.')

def run(args):
 tgt,pdbmap=frozen(args.strict)
 lg,sources,metric_src,tot=prepare_legacy(args.legacy_root,tgt)
 st,structure_src=prepare_structure(args.structure_manifest,tgt)
 z,sk,lk,seq_verified=select_join(st,lg,args)
 if len(z)!=EXPECTED_TARGETS*EXPECTED_DRAWS*len(V):die('exact joined rows not 62510')
 # Dual key identity can be verified later if both files carry sequences.
 obj,scenarios=parse_scenarios(args.thresholds)
 d=decorate(z,scenarios)
 t,passes,metrics=aggregate(d)
 if len(t)!=EXPECTED_TARGETS*len(V):die('target summary not 6251 rows')
 out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
 d.to_csv(out/'Table_candidate_893_7x10.csv',index=False)
 t.to_csv(out/'Table_target_variant_893x7.csv',index=False)
 means,paired=stats(t,pdbmap,args.bootstrap,args.permutations,args.seed)
 means.to_csv(out/'Table_absolute_PDBcluster_CI.csv',index=False)
 paired.to_csv(out/'Table_paired_effects_PDBcluster_BH.csv',index=False)
 joint=means[means.metric.str.contains('joint|pass_at_10',regex=True)]
 joint.to_csv(out/'Table_joint_rates_and_PassAt10.csv',index=False)
 figures(means,paired,out,scenarios[0][0])
 report={'protocol':'dev_joint_v50','strict_targets':len(tgt),'variants':V,'candidates_per_variant':EXPECTED_TARGETS*EXPECTED_DRAWS,
         'n_candidate_rows':len(d),'n_target_variant_groups':len(t),'n_pdb_clusters':len(set(pdbmap.values)),
         'legacy_original_scoring_sources_sha256':sources,'legacy_full_target_counts':tot,
         'structure_manifest':str(Path(args.structure_manifest).resolve()),'structure_sha256':sha(args.structure_manifest),
         'frozen_sha256':sha(args.strict),'thresholds_sha256':sha(args.thresholds),'thresholds_status':obj.get('status','UNSPECIFIED'),
         'structure_metric_columns':structure_src,'metric_source_columns':metric_src,
         'exact_join':{'structure_key':sk,'legacy_key':lk,'candidate_seq_crosschecked':seq_verified},
         'notes':['No legacy group-mean comparison was reused; strict893 candidate-level subset recomputed.',
                  'SKEMPI is an existing learned proxy, NOT experimental affinity or binding free energy.',
                  'Threshold scenarios are illustrative/not clinical unless independently calibrated.',
                  'A variant-specific Top-N subset or re-ranking is NOT used; every one of 10 occurrences counted.',
                  'Resampling unit is PDB cluster, averaged target equally; P values exploratory.',
                  'An exact candidate-ID match is required. If sequence not available in both sources, candidate-seq equality unverified.']}
 (out/'audit_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(f'[DONE] strict={len(tgt)} candidates={len(d)} target_variant={len(t)} PDBclusters={len(set(pdbmap.values))}')
 print('[JOIN]',sk,'=',lk,'sequence crosscheck=',seq_verified)
 print('[LEGACY] target counts',tot)
 print('[MAIN MEANS]')
 requested=['developability_penalty','thera_dev4_penalty','skempi_pred_ddg_kcal_mol','contact_f1',f'{scenarios[0][0]}__joint_dev_interface',f'{scenarios[0][0]}__joint_plus_skempi']
 print(means[means.metric.isin(requested)].pivot(index='variant',columns='metric',values='mean').reindex(V).round(5).to_string())
 print('[SAVED]',out)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 sub=p.add_subparsers(dest='cmd',required=True)
 for cmd in ('inspect','run'):
  q=sub.add_parser(cmd)
  q.add_argument('--legacy-root',required=True,help='.../_original_scoring_eval containing variant_seed42/03_original_skempi_predictions.csv')
  q.add_argument('--strict',required=True,help='frozen_targets_strict893.csv')
  q.add_argument('--structure-manifest',required=True,help='v491 strict893_nativefull_manifest_v49.csv (NOT old v4 manifest)')
  if cmd=='run':
   q.add_argument('--thresholds',required=True)
   q.add_argument('--outdir',required=True)
   q.add_argument('--join-by-sequence',action='store_true',help='Explicit fallback: exact candidate sequence multiset; duplicate sequences require identical legacy proxy scores')
   q.add_argument('--struct-key',default='')
   q.add_argument('--legacy-key',default='')
   q.add_argument('--bootstrap',type=int,default=2000)
   q.add_argument('--permutations',type=int,default=5000)
   q.add_argument('--seed',type=int,default=42)
 a=p.parse_args()
 if a.cmd=='inspect':inspect(a)
 else:
  if a.bootstrap<10 or a.permutations<10:die('bootstrap/permutation >=10 required')
  run(a)

if __name__=='__main__':main()
