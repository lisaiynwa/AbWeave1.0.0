#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replot Benchmark A sequence/property and Benchmark B structure ablations on
identical frozen strict893 targets, seven variants, ten original candidates each.
Read-only. Require complete 893*7 target means; never mix legacy 950 averages.
Requires: numpy, pandas, matplotlib, scipy (optional for no core features).
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

VARIANTS=['full','node_only','node_pair','recycle1','no_interface','no_oas','no_pairdist']
N=893; K=7
SHORT={'full':'Full','node_only':'Node only','node_pair':'Node + pair',
       'recycle1':'Recycle-1','no_interface':'No interface',
       'no_oas':'No OAS','no_pairdist':'No pair-dist'}
# Sequence/legacy values preserved verbatim, not calibrated against AB-Gen.
DEV_METRICS=[
 'developability_penalty','thera_dev4_penalty','skempi_pred_ddg_kcal_mol',
 'FvNetCharge','FvCSP','FvChargeAsymmetry','HISum','CDRHydrophobicityMean',
 'CDRHydrophobicFraction','CDRPositiveChargeCount','CDRNegativeChargeCount',
 'N_Glycosylation_NXS_T_Count','Deamidation_NG_NS_NT_Count','Deamidation_NQ_Count',
 'Isomerization_DG_DS_Count','UnpairedCys_Fv','UnpairedCys_CDR','SequenceLiabilityCount',
 'HighHydrophobicCDR_Flag','HighAbsFvCharge_Flag']
REQ_DEV=['developability_penalty','thera_dev4_penalty','skempi_pred_ddg_kcal_mol','FvNetCharge','FvCSP','HISum']
STRUCT_METRICS=['A_all_cdr_aar','A_all_cdr_ca_rmsd','B_fnat','B_contact_f1',
                'B_contact_precision','B_native_epitope_f1','B_buried_sasa_A2',
                'B_clash_atom_pairs_lt2A','C_fnat','C_contact_f1','C_native_epitope_f1',
                'C_buried_sasa_A2','C_clash_atom_pairs_lt2A']
BLUE='#1f5f8b'; GRAY='#9aa3ad'; LIGHT='#e6ebef'; TEAL='#137d75'
COLORS={v:(BLUE if v=='full' else '#889ba8') for v in VARIANTS}

def fail(msg):raise SystemExit('[STOP] '+str(msg))
def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):
 p=Path(p)
 if not p.is_file():fail('missing: '+str(p))
 d=pd.read_csv(p,low_memory=False,dtype={'sample_id':'string','variant':'string'})
 return d

def frozen(p):
 d=read(p);idc=next((x for x in ['target_id','sample_id'] if x in d),None)
 if not idc:fail('strict CSV requires target_id or sample_id')
 d[idc]=d[idc].astype(str).str.strip()
 if d[idc].duplicated().any() or len(d)!=N:fail(f'strict list expected {N} unique rows; got {len(d)}')
 if 'pdb_id' in d:
  d['pdb_id']=d.pdb_id.astype(str).str.strip()
  if d.pdb_id.isna().any() or d.pdb_id.eq('').any():fail('blank pdb_id')
  ids=dict(zip(d[idc],d.pdb_id))
 else:
  ids={t:(re.match(r'^pdb_([^_]+)_',t).group(1) if re.match(r'^pdb_([^_]+)_',t) else t) for t in d[idc]}
 return ids

def verify_table(d,targets,label):
 req={'sample_id','variant'}
 if not req.issubset(d):fail(f'{label}: missing columns {req-set(d)}')
 d=d.copy();d['sample_id']=d.sample_id.astype(str).str.strip();d['variant']=d.variant.astype(str).str.strip()
 if d.duplicated(['sample_id','variant']).any():fail(f'{label}: duplicate variant/target rows')
 expected={(t,v) for t in targets for v in VARIANTS}
 actual=set(zip(d.sample_id,d.variant))
 if actual!=expected:fail(f'{label}: cohort mismatch: rows={len(d)}, missing={len(expected-actual)}, extra={len(actual-expected)}; examples={list(expected-actual)[:3]}')
 if len(d)!=N*K:fail(f'{label}: expected {N*K} rows')
 return d

def numeric(d,metric,label,required=True):
 if metric not in d:
  if required:fail(f'{label}: missing expected metric {metric}');
  return None
 s=pd.to_numeric(d[metric],errors='coerce')
 if not np.isfinite(s.to_numpy(dtype=float)).all():fail(f'{label}: nonfinite {metric} values')
 return s

def from_reports(dev,geom,targets,strict_complete=True):
 d=verify_table(read(dev),targets,'v50 developability target-table')
 g=verify_table(read(geom),targets,'v491 Level A/B/C target-table')
 # Check independent source agreement before trusting candidate->target alignment.
 for metric,col in [('contact_f1','B_contact_f1'),('fnat','B_fnat'),
                    ('native_epitope_f1','B_native_epitope_f1'),('contact_precision','B_contact_precision')]:
  if metric not in d or col not in g:fail('Missing cross-audit columns '+metric+' / '+col)
  t=d[['sample_id','variant',metric]].merge(g[['sample_id','variant',col]],on=['sample_id','variant'],validate='one_to_one')
  a=pd.to_numeric(t[metric],errors='coerce').to_numpy(float);b=pd.to_numeric(t[col],errors='coerce').to_numpy(float)
  diff=np.nanmax(abs(a-b))
  if not np.isfinite(diff) or diff>2e-6:fail(f'v50 vs v491 mismatch {metric}: max_abs_delta={diff}; ensure same fullatom strict893 inputs')
 for metric in REQ_DEV:
  numeric(d,metric,'v50')
 for metric in STRUCT_METRICS:
  numeric(g,metric,'v491')
 # Boolean pass-at-10 may be stored bool; pandas bool is already numeric enough for plotting.
 d=d.merge(g[['sample_id','variant']+STRUCT_METRICS],on=['sample_id','variant'],validate='one_to_one',suffixes=('','__v491'))
 # protect against silent shadowing
 for m in STRUCT_METRICS:
  if m not in d:fail(f'missing joined {m}')
 return d

def boot_cluster(y,clusters,n_boot,seed):
 y=np.asarray(y,dtype=float);cc=np.asarray(clusters)
 if len(y)!=N or not np.isfinite(y).all():fail('invalid per-target metric to bootstrap')
 t=pd.DataFrame({'c':cc,'y':y}).groupby('c').y.agg(['sum','count'])
 sums=t['sum'].to_numpy(float);counts=t['count'].to_numpy(float)
 k=len(sums);rng=np.random.default_rng(seed)
 z=np.empty(n_boot,dtype=float)
 for a in range(0,n_boot,128):
  b=min(a+128,n_boot);indices=rng.integers(k,size=(b-a,k))
  z[a:b]=sums[indices].sum(axis=1)/counts[indices].sum(axis=1)
 return float(y.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975)),k

def summarize(d,targets,metrics,n_boot,seed):
 rows=[];pairs=[]
 for mi,m in enumerate(metrics):
  if m not in d:continue
  d[m]=pd.to_numeric(d[m],errors='coerce')
  if not np.isfinite(d[m].to_numpy(float)).all():
   fail(f'metric {m} has NaN/inf. No silent drop allowed')
  p=d.pivot(index='sample_id',columns='variant',values=m).sort_index().reindex(columns=VARIANTS)
  if p.shape!=(N,K) or p.isna().any().any():fail(f'{m} pivot invalid {p.shape}')
  cl=np.array([targets[t] for t in p.index]);nc=len(set(cl))
  for vi,v in enumerate(VARIANTS):
   avg,lo,hi,nc=boot_cluster(p[v].to_numpy(float),cl,n_boot,seed+mi*101+vi)
   rows.append({'metric':m,'variant':v,'mean':avg,'ci95_low':lo,'ci95_high':hi,'n_targets':N,'n_pdb_clusters':nc})
  for vi,v in enumerate(VARIANTS[1:]):
   delta=p['full'].to_numpy(float)-p[v].to_numpy(float)
   avg,lo,hi,nc=boot_cluster(delta,cl,n_boot,seed+mi*101+vi+50000)
   pairs.append({'metric':m,'contrast':'full_minus_'+v,'mean_delta':avg,'ci95_low':lo,'ci95_high':hi,'n_targets':N,'n_pdb_clusters':nc,'fraction_full_higher':float((delta>0).mean())})
 return pd.DataFrame(rows),pd.DataFrame(pairs)

def panel(ax, stats, metric, title, unit='',note='', highlight=True):
 z=stats[stats.metric.eq(metric)].set_index('variant').reindex(VARIANTS)
 if z.isna().any().any():fail(f'missing statistics {metric}')
 y=np.arange(K);values=z['mean'].to_numpy(float)
 lo=np.clip(values-z.ci95_low.to_numpy(float),0,None)
 hi=np.clip(z.ci95_high.to_numpy(float)-values,0,None)
 for i,v in enumerate(VARIANTS):
  ax.errorbar([values[i]],[i],xerr=[[lo[i]],[hi[i]]],fmt='o',ms=4.5 if v=='full' else 3.7,
              lw=1.5 if v=='full' else 1.1,capthick=1,capsize=2.4,
              color=BLUE if v=='full' else GRAY,zorder=3)
 ax.set_yticks(y, [SHORT[v] for v in VARIANTS],fontsize=8)
 ax.invert_yaxis();ax.set_title(title,loc='left',fontsize=10,fontweight='bold',pad=9)
 ax.set_xlabel(unit if unit else 'Target mean; PDB-cluster 95% CI',fontsize=8)
 ax.grid(axis='x',alpha=.16,zorder=0);ax.tick_params(axis='x',labelsize=8)
 ax.spines[['top','right']].set_visible(False)
 if note:
  ax.text(0,-.19,note,transform=ax.transAxes,fontsize=7.0,color='#56636f',va='top')
 # Tight x limits without clipping 95% CI.
 low=float(z.ci95_low.min());up=float(z.ci95_high.max());span=up-low
 if span<1e-8:span=max(abs(low),1)*0.05
 ax.set_xlim(low-.10*span,up+.10*span)

def panel_delta(ax, data, metric, title, unit='', ylimit=None):
 z=data[data.metric.eq(metric)].set_index('variant').reindex(VARIANTS)
 if z.isna().any().any():fail(f'OpenMM paired delta missing {metric}')
 y=np.arange(K);mn=z['delta_C_minus_B'].to_numpy(float)
 left=np.maximum(0,mn-z.delta_ci95_low.to_numpy(float));right=np.maximum(0,z.delta_ci95_high.to_numpy(float)-mn)
 ax.axvline(0,lw=.85,linestyle='--',color='#667686')
 for i,v in enumerate(VARIANTS):
  ax.errorbar([mn[i]],[i],xerr=[[left[i]],[right[i]]],fmt='o',ms=4.5 if v=='full' else 3.7,
              color=BLUE if v=='full' else GRAY,capsize=2.2,zorder=3)
 ax.set_yticks(y, [SHORT[v] for v in VARIANTS],fontsize=8);ax.invert_yaxis()
 ax.set_title(title,loc='left',fontsize=10,fontweight='bold',pad=9)
 ax.set_xlabel(unit or 'Level C - Level B (95% CI)',fontsize=8)
 ax.grid(axis='x',alpha=.16);ax.spines[['top','right']].set_visible(False)
 ax.tick_params(axis='x',labelsize=8)

def savefig(fig,path,formats=('png','pdf','svg')):
 for ext in formats:
  fig.savefig(path.with_suffix('.'+ext),dpi=260,facecolor='white',bbox_inches='tight',pad_inches=.18)
 plt.close(fig)

def plot_sequence(stats,out,scenario):
 main=[
  ('A_all_cdr_aar','a   All-CDR AAR', 'Fraction; higher better','Level A'),
  ('developability_penalty','b   Developability penalty','Model penalty; lower better','Legacy score; uncalibrated'),
  ('thera_dev4_penalty','c   Thera-DEV4 penalty','Model penalty; lower better','Legacy reference score'),
  ('skempi_pred_ddg_kcal_mol','d   SKEMPI-based ΔΔG proxy','Predicted ΔΔG (kcal/mol)','Not experimental binding energy'),
  ('FvNetCharge','e   Fv net charge','Original legacy scale','Not necessarily pH 5.5 charge'),
  ('FvCSP','f   Fv charge symmetry parameter','Original legacy scale','Formula must be audited'),
  ('HISum','g   Hydrophobicity index sum','Original legacy scale','Do not apply AB-Gen 0-4 cutoff'),
  ('SequenceLiabilityCount','h   Sequence liabilities','Original sequence risk count','Unvalidated developability proxy'),
  (f'{scenario}__joint_dev_interface','i   Joint interface + dev pass','Fraction; higher better','Exploratory threshold sensitivity'),
 ]
 fig,axs=plt.subplots(3,3,figsize=(15.2,12.6),layout='constrained')
 for ax,(metric,title,unit,note) in zip(axs.flat,main):panel(ax,stats,metric,title,unit,note)
 fig.suptitle('Figure 1 | Antibody sequence recovery and computational developability',fontsize=16,fontweight='semibold')
 savefig(fig,out/'Fig1_sequence_developability_strict893')

def plot_structure(stats,out,bc,targets):
 main=[
  ('A_all_cdr_ca_rmsd','a   Original CDR Cα RMSD','Å; lower better','Level A'),
  ('B_fnat','b   Native Fnat','Fraction; higher better','Level B; full-atom native'),
  ('B_contact_f1','c   Native contact F1','F1; higher better','Level B; full-atom native'),
  ('B_native_epitope_f1','d   Native epitope F1','F1; higher better','Level B; native contact epitope'),
  ('B_contact_precision','e   Contact precision','Fraction; higher better','Level B'),
  ('B_buried_sasa_A2','f   Buried solvent-accessible area','Å²; descriptive','Larger is not necessarily better'),
  ('B_clash_atom_pairs_lt2A','g   Severe interchain clashes','Atomic pairs; lower better','Level B; <2 Å'),
 ]
 fig,axs=plt.subplots(3,3,figsize=(15.2,12.6),layout='constrained')
 for ax,(metric,title,unit,note) in zip(axs.flat[:7],main):panel(ax,stats,metric,title,unit,note)
 # paired C - B delta; computed on identical candidate groups.
 panel_delta(axs.flat[7],bc,'fnat','h   OpenMM: ΔFnat','Level C - B')
 panel_delta(axs.flat[8],bc,'clash_atom_pairs_lt2A','i   OpenMM: Δclashes','Level C - B')
 fig.suptitle('Figure 2 | Direct full-atom interface reconstruction and OpenMM effects',fontsize=16,fontweight='semibold')
 savefig(fig,out/'Fig2_structure_interface_strict893')

def supplement(stats,dev,bc,out,scenario):
 # FigS1: complete descriptive sequence proxy atlas (no imputation).
 metrics=[m for m in DEV_METRICS if m in set(stats.metric)]
 p=stats[stats.metric.isin(metrics)].pivot(index='metric',columns='variant',values='mean').reindex(index=metrics,columns=VARIANTS)
 # Each metric centered and scaled ACROSS SEVEN variant means solely for visualization.
 ar=p.to_numpy(float);mean=ar.mean(axis=1,keepdims=True);sd=ar.std(axis=1,keepdims=True)
 z=np.divide(ar-mean,sd,out=np.zeros_like(ar),where=sd>1e-9)
 fig,ax=plt.subplots(figsize=(12.7,max(8.3,.37*len(metrics)+2.7)),layout='constrained')
 img=ax.imshow(z,aspect='auto',cmap='RdBu_r',vmin=-2.3,vmax=2.3)
 ax.set_xticks(range(K),[SHORT[v] for v in VARIANTS],rotation=24,ha='right',fontsize=9)
 ax.set_yticks(range(len(metrics)),metrics,fontsize=8)
 ax.set_title('Supplementary | Sequence-property atlas (standardized for display only)',loc='left',fontsize=13)
 cb=fig.colorbar(img,ax=ax,shrink=.78);cb.set_label('Across-variant standardized mean; NOT a desirability score')
 savefig(fig,out/'FigS1_sequence_proxy_atlas')
 # FigS2: threshold sensitivity from actual existing flags; check all three scenarios separately.
 sens=[s for s in ['lenient','moderate','strict'] if f'{s}__joint_dev_interface' in set(stats.metric)]
 if sens:
  fig,axs=plt.subplots(1,len(sens),figsize=(5*len(sens),4.7),layout='constrained')
  for ax,s in zip(np.atleast_1d(axs),sens):
   panel(ax,stats,f'{s}__joint_dev_interface',s.title()+' joint pass rate','Fraction of 10 candidates','Exploratory, not clinical')
  fig.suptitle('Supplementary | Joint pass rate threshold sensitivity',fontsize=13)
  savefig(fig,out/'FigS2_threshold_sensitivity')
 # FigS3: additional C-B effects including epitope, BSA, precision
 mm=[('contact_f1','a   ΔContact F1'),('native_epitope_f1','b   ΔEpitope F1'),('buried_sasa_A2','c   ΔBSA'),('contact_precision','d   ΔPrecision')]
 fig,axs=plt.subplots(2,2,figsize=(11.3,9.0),layout='constrained')
 for ax,(m,label) in zip(axs.flat,mm):panel_delta(ax,bc,m,label,'Level C - B')
 fig.suptitle('Supplementary | Paired OpenMM changes',fontsize=13)
 savefig(fig,out/'FigS3_openmm_additional')

# B/C delta estimates and 95%CI from v4.9.1 report (correct dataset).
def validate_bc(bc,stats):
 req={'metric','variant','B_mean','C_mean','delta_C_minus_B','delta_ci95_low','delta_ci95_high','n_targets'}
 if not req.issubset(bc):fail(f'B/C report missing {req-set(bc)}')
 for metric in ['fnat','contact_f1','native_epitope_f1','contact_precision','buried_sasa_A2','clash_atom_pairs_lt2A']:
  z=bc[bc.metric.eq(metric)]
  if len(z)!=K or set(z.variant)!=set(VARIANTS):fail('B/C report incomplete '+metric)
  if not z.n_targets.eq(N).all():fail('B/C report not strict893 '+metric)
  rows=stats[stats.metric.eq('B_'+metric)].set_index('variant')
  diff=abs(z.set_index('variant').B_mean.astype(float)-rows['mean'].astype(float)).max()
  if diff>3e-6:fail(f'B/C report differs from target file for {metric} by {diff}')
  for c in ['delta_C_minus_B','delta_ci95_low','delta_ci95_high']:
   if not np.isfinite(pd.to_numeric(z[c],errors='coerce').to_numpy(float)).all():fail(f'{metric}: nonfinite {c}')

def main(argv=None):
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--strict',required=True)
 ap.add_argument('--dev-table',required=True,help='v50/Table_target_variant_893x7.csv')
 ap.add_argument('--structure-table',required=True,help='v491/report.../Table_A_B_C_target_variant_means.csv')
 ap.add_argument('--bc-report',required=True,help='v491/report.../Table_BC_absolute_and_openmm_effect.csv')
 ap.add_argument('--v50-audit',help='v50/audit_manifest.json (recommended)')
 ap.add_argument('--outdir',required=True)
 ap.add_argument('--scenario',default='moderate')
 ap.add_argument('--bootstrap',type=int,default=3000)
 ap.add_argument('--seed',type=int,default=42)
 args=ap.parse_args(argv)
 targets=frozen(args.strict)
 if len(set(targets.values()))!=493:fail('strict set expected 493 PDB clusters. Check frozen file and target identity.')
 if args.bootstrap<100:fail('bootstrap should be >=100')
 if args.v50_audit:
  x=json.loads(Path(args.v50_audit).read_text())
  if x.get('n_candidate_rows')!=62510 or x.get('n_pdb_clusters')!=493:fail('v50 audit does not match strict893 62510 candidates and 493 clusters')
  if x.get('exact_join',{}).get('candidate_seq_crosschecked') is False:
   print('[CAUTION] v50 candidate IDs matched, but sequence identity was not independently crosschecked across tables.')
 d=from_reports(args.dev_table,args.structure_table,targets)
 # No broad success claim: joint-rate is exploratory; MHCII & HER2 are NOT present.
 for m in [f'{args.scenario}__joint_dev_interface',f'{args.scenario}__joint_plus_skempi']:
  if m not in d:fail('Joint pass flag absent '+m)
 metrics=STRUCT_METRICS+[m for m in DEV_METRICS if m in d]+([m for m in ['candidate_sequence_unique_rate'] if m in d])+[
  c for c in d if '__joint_' in c or '__dev__pass_at_10' in c or c.endswith('__joint_dev_interface__pass_at_10') or c.endswith('__joint_plus_skempi__pass_at_10')]
 metrics=list(dict.fromkeys(metrics))
 stats,pairs=summarize(d,targets,metrics,args.bootstrap,args.seed)
 bc=read(args.bc_report);validate_bc(bc,stats)
 out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
 # Machine-readable method labels; calculated from original model metrics, NOT remapped literature values.
 meta=[]
 for m in metrics:
  family=('level_A_sequence_structure' if m.startswith('A_') else
          'level_BC_structure' if m.startswith(('B_','C_')) else
          'joint_exploratory_threshold' if '__' in m else
          'learned_binding_proxy' if m=='skempi_pred_ddg_kcal_mol' else
          'sequence_risk_proxy' if any(w in m for w in ['Liability','Glycosylation','Deamidation','Isomerization','Cys','Flag']) else
          'sequence_developability_proxy')
  meta.append({'metric':m,'category':family,'source':('v491 original coordinates / all-atom reference' if m.startswith(('A_','B_','C_')) else 'v50 legacy 950-to-893 per-candidate subset'),
               'ABGen_DualGPT_same_formula_verified':False,
               'NOTE':('exploratory threshold, not clinical' if '__' in m else 'sequence-based proxy, formula unverified vs AB-Gen' if family.startswith('sequence_') else '')})
 pd.DataFrame(meta).to_csv(out/'Table_893_metric_dictionary.csv',index=False)
 stats.to_csv(out/'Table_893_absolute_PDBcluster_CI.csv',index=False)
 pairs.to_csv(out/'Table_893_full_paired_delta_PDBcluster_CI.csv',index=False)
 d.to_csv(out/'Table_893_unified_target_variant.csv',index=False)
 plot_sequence(stats,out,args.scenario)
 plot_structure(stats,out,bc,targets)
 supplement(stats,d,bc,out,args.scenario)
 audit={'protocol':'unified_figures_v51','strict_targets':N,'pdb_clusters':493,'variants':VARIANTS,'target_variant_rows':len(d),
        'candidate_rows_proven_by_v50':62510 if args.v50_audit else 'NOT_VERIFIED_IN_THIS_CALL',
        'inputs_sha256':{str(Path(p).resolve()):sha256(p) for p in [args.strict,args.dev_table,args.structure_table,args.bc_report]+([args.v50_audit] if args.v50_audit else [])},
        'scenario':args.scenario,'n_bootstrap':args.bootstrap,
        'caveats':['All variants and all seven metrics use exactly the same 893 targets.','Values from v50 are source/original Benchmark-A 950-to-893 filtered metrics, not recalculated formulas.',
                   'v491 structure metrics use full-atom native CIF; no old backbone-reference values.','Legacy HISum and FvCSP not assumed equivalent to AB-Gen/DualGPT formula or scale.',
                   'SKEMPI predicted ΔΔG is a proxy; not experimental binding free energy.','HER2 specificity and MHC II minPR not available and are NOT imputed.',
                   'Joint pass thresholds are exploratory and NOT validated clinical success rates.','Bootstrap PDB cluster accounts for duplicate PDB targets but not between-PDB homology.']}
 (out/'figure_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
 print('[PASS] strict targets=893, seven variants=7, target-variant rows=6251, PDB clusters=493')
 print('[SAVED]',out)
 print('[FIG] Fig1_sequence_developability_strict893.{pdf,png,svg}')
 print('[FIG] Fig2_structure_interface_strict893.{pdf,png,svg}')
 print('[SAVED] Table_893_absolute_PDBcluster_CI.csv')

if __name__=='__main__':main()
