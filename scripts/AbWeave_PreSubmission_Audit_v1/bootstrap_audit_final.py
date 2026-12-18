#!/usr/bin/env python3
"""Independent target-weighted PDB-cluster bootstrap; no replacement of historical statistics."""
import argparse, json, traceback, sys
from pathlib import Path
import numpy as np
import pandas as pd
from audit import sha, clean, jwrite

def require(ok,msg):
 if not ok:raise ValueError(msg)
def boot(s,pdb,draws,seed):
 d=pd.DataFrame({'x':s,'pdb':pdb}).dropna();require(len(d)>0,'no valid target values');require(np.isfinite(d.x).all(),'nonfinite target values')
 g=d.groupby('pdb',sort=True).x.agg(['sum','count','mean']);rng=np.random.default_rng(seed);sums=g['sum'].to_numpy();counts=g['count'].to_numpy();means=g['mean'].to_numpy();b=[];equal=[]
 for i in range(0,draws,256):
  ix=rng.integers(0,len(g),size=(min(256,draws-i),len(g)));b.extend(sums[ix].sum(1)/counts[ix].sum(1));equal.extend(means[ix].mean(1))
 return dict(n_targets=len(d),n_clusters=len(g),mean=d.x.mean(),ci95_low=np.quantile(b,.025),ci95_high=np.quantile(b,.975),cluster_equal_mean=means.mean(),cluster_equal_low=np.quantile(equal,.025),cluster_equal_high=np.quantile(equal,.975),draws=draws,seed=seed)
class Check:
 def __init__(self,a):self.a=a;self.rows=[];self.status=[];self.inputs={};self.maps={}
 def read(self,p):p=Path(p);self.inputs[str(p)]=sha(p);return pd.read_csv(p,dtype={'sample_id':str,'pdb_id':str,'_sid':str,'_uid':str},low_memory=False)
 def mapping(self,d,id='sample_id',pdb='pdb_id'):
  m=d[[id,pdb]].drop_duplicates();require(not m.isna().any().any() and not m[id].duplicated().any(),'ambiguous/missing PDB mapping');return m.set_index(id)[pdb]
 def row(self,name,key,s,m,orig=None):
  require(s.index.is_unique,'target IDs duplicated');require(set(s.index)<=set(m.index),'missing PDB mapping');p=m.reindex(s.index);require(not p.isna().any(),'missing cluster')
  v=boot(s,p,self.a.draws,self.a.seed);v.update(experiment=name,key=str(key),missing_targets=int(s.isna().sum()))
  if orig is not None:
   for c in ['mean','ci95_low','ci95_high','n_targets','n_pdb_clusters','valid_bootstrap_draws','bootstrap_universe_clusters']:
    if c in orig:v['reported_'+c]=orig[c]
   v['mean_matches']=bool(np.isclose(v['mean'],orig['mean'],atol=1.1e-6,rtol=0));v['ci_low_difference']=v['ci95_low']-orig['ci95_low'];v['ci_high_difference']=v['ci95_high']-orig['ci95_high'];v['exact_ci_match']=bool(np.isclose(v['ci95_low'],orig['ci95_low'],atol=1e-9,rtol=0) and np.isclose(v['ci95_high'],orig['ci95_high'],atol=1e-9,rtol=0));v['reported_counts_match']=bool(v['n_targets']==orig.get('n_targets',v['n_targets']) and v['n_clusters']==orig.get('n_pdb_clusters',v['n_clusters']))
  self.rows.append(v)
 def e4(self):
  b=self.a.root/'outputs/ablation_strict893/E2_E4_v12/e4_complete';s=self.read(b/'strict893_PDBcluster_statistics.csv');v=self.read(b/'strict893_target_values.csv');d=self.read(b/'Table_E4_candidate_CA_scores.csv');m=self.mapping(v);require(len(m)==893 and m.nunique()==493,'E4 cohort');self.maps['E4']=m;require(len(d)==35720 and d._uid.nunique()==8930 and not d.duplicated(['_uid','_model']).any(),'E4 candidate count');require(d.groupby('_uid').size().eq(4).all() and d.groupby('_uid')._sid.nunique().eq(1).all() and d.groupby('_uid')._source.nunique().eq(1).all(),'E4 UID matching');require(set(d._sid)==set(m.index) and set(d._model)=={'full','node_pair','node_only','recycle1'} and set(d._source)=={'full','node_only'},'E4 design');g=d.groupby(['_sid','_source','_model']).size();require(len(g)==893*8 and g.eq(5).all(),'E4 budgets')
  keys=['mode','type','contrast','metric'];require(len(s)==18 and len(v)==18*893 and not s.duplicated(keys).any() and not v.duplicated(keys+['sample_id']).any(),'E4 table counts')
  for _,r in s.iterrows():
   metric=r.metric;require(d[metric].between(0,1).all(),'E4 invalid contact score');w=d.groupby(['_sid','_source','_model'])[metric].mean().unstack();a,b=r.contrast.split('_minus_');x=w[a]-w[b];x=x.groupby(level='_sid').mean() if r['mode']=='pooled' else x.xs(r['mode'],level='_source');q=v.copy()
   for k in keys:q=q[q[k]==r[k]]
   y=q.set_index('sample_id').value;require(set(x.index)==set(y.index) and np.allclose(x.sort_index(),y.sort_index(),atol=1.1e-6,rtol=0),'E4 target means disagree');self.row('E4',tuple(r[k] for k in keys),x,m,r)
 def e2(self):
  b=self.a.root/'outputs/ablation_strict893/E2_v3';s=self.read(b/'report/Table_E2_PDBcluster_statistics.csv');d=self.read(b/'report/Table_E2_candidate_epitope_intervention.csv');e=self.read(b/'audit/eligibility.csv');m=self.mapping(e);require(len(e)==len(m)==893 and m.nunique()==493,'E2 cohort');require(e.eligible.isin([0,1]).all(),'E2 eligibility');ids=set(e.loc[e.eligible.eq(1),'sample_id']);require(len(ids)==566 and m.loc[list(ids)].nunique()==284,'E2 decoy eligible cohort');require(len(d)==23520 and self.mapping(d).sort_index().equals(m.sort_index()) and not d.duplicated(['sample_id','mode','condition','candidate_index']).any(),'E2 candidate identity');require(set(d['mode'])=={'generated','fixed_sequence'} and set(d.condition)=={'true','none','decoy'},'E2 mode/condition');fixed=d[d['mode'].eq('fixed_sequence')];require(fixed.groupby(['sample_id','candidate_index']).design_seq.nunique().eq(1).all(),'E2 fixed sequence mismatch');require(d.native_epi_recall_ca.between(0,1).all() and d.loc[d.condition.eq('decoy'),'intended_epi_recall_ca'].between(0,1).all(),'E2 score range')
  for (mode,cond),q in d.groupby(['mode','condition']):require(set(q.sample_id)==(ids if cond=='decoy' else set(m.index)) and q.groupby('sample_id').size().eq(5).all(),'E2 budget')
  if 'E4' in self.maps:require(self.maps['E4'].sort_index().equals(m.sort_index()),'E2/E4 mapping differs')
  keys=['scope','mode','type','contrast','metric'];require(not s.duplicated(keys).any(),'E2 duplicate statistics')
  for _,r in s.iterrows():
   require(r.scope in ('strict893','strict_decoy_eligible'),'unknown scope');ii=set(m.index) if r.scope=='strict893' else ids;w=d[d.sample_id.isin(ii)&d['mode'].eq(r['mode'])].groupby(['sample_id','condition'])[r.metric].mean().unstack();
   if r['type']=='paired':a,b=r.contrast.split('_minus_');x=w[a]-w[b]
   else:x=w[r.contrast]
   require(set(x.index)==ii and x.notna().all(),'E2 missing values');self.row('E2',tuple(r[k] for k in keys),x,m,r)
 def sequence(self):
  b=self.a.root/'outputs/benchmark_A/results_common944';d=self.read(b/'target_metrics.csv');s=self.read(b/'model_summary_long.csv');arms={'AbWeave','AntiBMPNN','AntiFold','DiffAb','ProteinMPNN-Ab','ProteinMPNN-AbAg','dyMEAN'};require(len(d)==944*7 and d.sample_id.nunique()==944 and set(d.model)==arms and not d.duplicated(['sample_id','model']).any(),'A target table mismatch');require(d.n_candidates.eq(100).all() and d.groupby('sample_id').model.nunique().eq(7).all(),'A candidate budget');require(not s.duplicated(['metric','model']).any(),'A summary duplicate')
  raw=b/'candidate_metrics.csv'
  if raw.is_file():
   q=self.read(raw);require(len(q)==944*7*100 and not q.duplicated(['sample_id','model','candidate_index']).any(),'A candidate identities');require(set(q.sample_id)==set(d.sample_id) and set(q.model)==arms and q.groupby(['sample_id','model']).size().eq(100).all(),'A raw cohort');t=d.set_index(['sample_id','model']);
   for key,g in q.groupby(['sample_id','model']):
    seq=g.all_cdr_seq.astype(str).tolist();require(len(set(map(len,seq)))==1 and len(seq[0])>0,'A unequal/empty CDR lengths');a=np.array([list(x) for x in seq]);upper=np.triu_indices(len(a),1);div=(a[upper[0]]!=a[upper[1]]).mean();require(np.isclose(div,t.loc[key,'pairwise_diversity'],atol=1.1e-6,rtol=0),'A Hamming mismatch '+str(key));require(np.isclose(len(set(seq))/100,t.loc[key,'unique_rate'],atol=1e-9),'A uniqueness mismatch');require(np.isclose(g.all_cdr_aar.mean(),t.loc[key,'mean_all_cdr_aar'],atol=1.1e-6,rtol=0),'A AAR mismatch')
  mapping=None
  if 'pdb_id' in d:mapping=self.mapping(d)
  elif self.a.pdb_map:
   mapping=self.mapping(self.read(self.a.pdb_map));require(set(d.sample_id)<=set(mapping.index),'A PDB mapping incomplete')
  elif 'B_native' in self.maps and set(d.sample_id)<=set(self.maps['B_native'].index):mapping=self.maps['B_native']
  for _,r in s.iterrows():
   if r.metric not in d:continue
   x=d[d.model.eq(r.model)].set_index('sample_id')[r.metric];require(np.isfinite(x).all(),'A nonfinite target metric');targetmap=pd.Series(x.index,index=x.index);self.row('A_target_bootstrap',(r.metric,r.model),x,targetmap,r);self.rows[-1]['reported_counts_match']=bool(len(x)==r.get('n_targets',len(x)));self.rows[-1]['method_note']='target bootstrap comparator, original A evaluator sampled targets; common944 execution still needs provenance'
   if mapping is not None:self.row('A_cluster_sensitivity',(r.metric,r.model),x,mapping,r);self.rows[-1]['reported_counts_match']=True;self.rows[-1]['method_note']='cluster sensitivity, not necessarily original CI'
  if mapping is None:self.status.append({'experiment':'A_PDB_cluster','status':'BLOCKED','detail':'no complete explicit sample-to-PDB mapping; provide --pdb-map'})
 def e3(self):
  b=self.a.root/'outputs/abweave_nmi_ablation_v1/_manuscript_mechanisms_v1/E3_quality_diversity';d=self.read(b/'Table_E3_target_variant_diversity_quality.csv');s=self.read(b/'Table_E3_variant_PDBcluster_CI.csv');m=self.mapping(d);require(len(d)==6251 and len(m)==893 and m.nunique()==493 and not d.duplicated(['sample_id','variant']).any() and d.groupby('sample_id').variant.nunique().eq(7).all(),'E3 cohort')
  for _,r in s.iterrows():
   require(r.metric in d,'E3 metric missing '+r.metric);x=d[d.variant.eq(r.variant)].set_index('sample_id')[r.metric];self.row('E3',(r.metric,r.variant),x,m,r)
 def bc(self):
  b=self.a.root/'outputs/abweave_nmi_ablation_v1';candidates=[b/'_native_fullatom_reference_v49/report893_nativefull_v491',b/'_paper_figures_transfer_v51'];base=next((x for x in candidates if (x/'Table_A_B_C_target_variant_means.csv').is_file() and (x/'Table_BC_absolute_and_openmm_effect.csv').is_file()),None);require(base is not None,'v491 target/report tables absent; may be on 5060');d=self.read(base/'Table_A_B_C_target_variant_means.csv');s=self.read(base/'Table_BC_absolute_and_openmm_effect.csv');d=d if 'pdb_id' in d else d.merge(self.read(self.a.pdb_map)[['sample_id','pdb_id']],on='sample_id',how='left',validate='many_to_one');require(d.pdb_id.notna().all(),'BC PDB mapping incomplete');m=self.mapping(d);require(len(d)==6251 and len(m)==893 and m.nunique()==493 and not d.duplicated(['sample_id','variant']).any() and d.groupby('sample_id').variant.nunique().eq(7).all(),'BC cohort')
  for _,r in s.iterrows():
   k=r.metric;q=d[d.variant.eq(r.variant)].set_index('sample_id');require('B_'+k in q and 'C_'+k in q,'BC missing '+k);x=q['B_'+k];y=q['C_'+k];require(x.notna().all() and y.notna().all(),'BC missing targets');require(np.isclose(x.mean(),r.B_mean,atol=1.1e-6) and np.isclose(y.mean(),r.C_mean,atol=1.1e-6),'BC means mismatch');orig={'mean':r.delta_C_minus_B,'ci95_low':r.delta_ci95_low,'ci95_high':r.delta_ci95_high,'n_targets':r.n_targets};self.row('E1_BC',(k,r.variant,'C_minus_B'),y-x,m,orig);self.row('E1_BC',(k,r.variant,'B'),x,m);self.row('E1_BC',(k,r.variant,'C'),y,m)
 def b_native(self):
  b=self.a.root/'outputs/bioinformatics_revision/benchmarkB_three_models/structural_evaluation_v3/native';d=self.read(b/'candidate_results.csv');s=self.read(b/'report/paired_statistics.csv');m=self.mapping(d);require(len(d)==28500 and len(m)==950 and m.nunique()==511,'B1 cohort');require(d.status.eq('ok').all() and not d.duplicated(['model','sample_id','candidate_id']).any(),'B1 missing/duplicate candidates');require(set(d.model)=={'AbWeave','DiffAb','dyMEAN'} and len(d.groupby(['sample_id','model']))==2850 and d.groupby(['sample_id','model']).size().eq(10).all(),'B1 budget');require(not s.duplicated(['metric','contrast']).any(),'B1 statistics duplicate')
  self.maps['B_native']=m;metrics=s.metric.unique();require(np.isfinite(d[metrics].to_numpy(float)).all(),'B1 nonfinite scores');t=d.groupby(['sample_id','model'])[list(metrics)].mean();
  for _,r in s.iterrows():
   w=t[r.metric].unstack();c=r.contrast;x=w[c] if c in w else w[c.split('_minus_')[0]]-w[c.split('_minus_')[1]];self.row('B_native',(r.metric,c),x,m,r)
 def b_rawqc(self):
  b=self.a.root/'outputs/bioinformatics_revision/benchmarkB_three_models/rosetta_interface_v1/rawqc_v1/full';s=self.read(b/'cluster_statistics.csv');s=s[s.subset.eq('all')];require(len(s)>0 and not s.duplicated(['metric','contrast']).any(),'RawQC stats schema');require(s.n_targets.eq(950).all() and s.n_pdb_clusters.eq(511).all() and s.bootstrap_universe_clusters.eq(511).all() and s.valid_bootstrap_draws.eq(5000).all(),'RawQC counts do not match expected 950/511/5000');require(s.eligible_candidates_first.between(1,9500).all(),'RawQC invalid candidate denominator');
  for metric,counts in {'fullref_ca8_fnat':(9500,9500,9500),'fullref_ca8_precision':(9500,9500,9500),'fullref_ca8_contact_f1':(9500,9500,9500),'clash_atom_pairs_lt2A':(9500,9500,9496),'sep_dG_separated':(9492,9494,9494),'rigid_dG_separated':(9492,9494,9494)}.items():
   q=s[s.metric.eq(metric)].set_index('contrast');arms=['AbWeave','DiffAb','dyMEAN'];require(tuple(q.loc[arms,'eligible_candidates_first'])==counts,'RawQC denominator mismatch '+metric)
   for j,arm in enumerate(arms[1:],1):
    r=q.loc['AbWeave_minus_'+arm];require(r.eligible_candidates_first==counts[0] and r.eligible_candidates_second==counts[j],'RawQC paired denominator mismatch '+metric);require(np.isclose(r['mean'],q.loc['AbWeave','mean']-q.loc[arm,'mean'],atol=1e-8,rtol=0),'RawQC reported paired mean mismatch '+metric)
  s.to_csv(self.a.out/'B_rawqc_reported_stats_checked.csv',index=False)
  # Target-means schema must be unambiguous. Never replace undefined energy values by zero.
  d=self.read(b/'target_means.csv');d=d[d.subset.eq('all')] if 'subset' in d else d;arm='arm' if 'arm' in d else 'model' if 'model' in d else None;require(arm is not None,'RawQC target means arm/model column missing');m=self.mapping(d);require(len(m)==950 and m.nunique()==511,'RawQC target mapping');
  if 'value' not in d and {'metric','mean','count'}<=set(d):
   d=d.rename(columns={'mean':'value'})
  if {'metric','value'}<=set(d):
   require(not d.duplicated(['sample_id',arm,'metric']).any(),'RawQC long table duplicate');t=d.pivot(index=['sample_id',arm],columns='metric',values='value')
  elif set(s.metric)<=set(d):
   require(not d.duplicated(['sample_id',arm]).any(),'RawQC wide table duplicate');t=d.set_index(['sample_id',arm])[list(s.metric.unique())]
  else:raise ValueError('RawQC target_means schema not recognized; use explicit recipe; reported-count check saved')
  for _,r in s.iterrows():
   w=t[r.metric].unstack();c=r.contrast;x=w[c] if c in w else w[c.split('_minus_')[0]]-w[c.split('_minus_')[1]];self.row('B_rawqc',(r.metric,c),x,m,r)
 def generic(self,recipe):
  # Explicit normalized long target table, no implicit guesses. One row/target/arm/metric.
  spec=json.loads(Path(recipe).read_text());d=self.read(spec['target_csv']);cols=spec.get('columns',{});d=d.rename(columns={v:k for k,v in cols.items()});req={'sample_id','pdb_id','metric','arm','value'};require(req<=set(d),'generic target columns '+str(req-set(d)));require(not d.duplicated(['sample_id','metric','arm']).any(),'duplicate target/metric/arm');m=self.mapping(d);stats=self.read(spec['statistics_csv']) if spec.get('statistics_csv') else None
  if stats is not None:
   stats=stats.rename(columns={v:k for k,v in spec.get('statistics_columns',{}).items()});
   for k,v in spec.get('statistics_filter',{}).items():stats=stats[stats[k].eq(v)]
   require(not stats.duplicated(['metric','contrast']).any(),'ambiguous reported statistics')
  for metric,q in d.groupby('metric'):
   w=q.pivot(index='sample_id',columns='arm',values='value').apply(pd.to_numeric,errors='raise');arms=spec.get('arms',list(w.columns));comparisons=spec.get('comparisons',[])
   for name,x in [(a,w[a]) for a in arms]+[(a+'_minus_'+b,w[a]-w[b]) for a,b in comparisons]:
    orig=None
    if stats is not None:
     t=stats[stats.metric.eq(metric)&stats.contrast.eq(name)];require(len(t)==1,f'reported stats missing {metric}/{name}');orig=t.iloc[0]
    self.row(spec['name'],(metric,name),x,m,orig)
 def run(self,name,func):
  start=len(self.rows)
  try:func();r=self.rows[start:];bad=any(not v.get('mean_matches',True) or not v.get('reported_counts_match',True) for v in r);self.status.append({'experiment':name,'status':'FAIL' if bad else 'REVIEW','detail':f'{len(r)} estimates independently bootstrapped; CI differences require historical RNG/seed/weighting/eligible universe verification'})
  except Exception as e:self.status.append({'experiment':name,'status':'BLOCKED','detail':repr(e)});(self.a.out/(name+'_error.txt')).write_text(traceback.format_exc())

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/data/lis/xabgen_v2'));p.add_argument('--out',type=Path,required=True);p.add_argument('--draws',type=int,default=5000);p.add_argument('--seed',type=int,default=2026);p.add_argument('--recipe',type=Path,action='append',default=[]);p.add_argument('--pdb-map',type=Path);p.add_argument('--skip-builtins',action='store_true');a=p.parse_args();require(a.draws>=100,'draws >=100');a.out.mkdir(parents=True,exist_ok=False);c=Check(a)
 if not a.skip_builtins:
  c.run('B_rawqc',c.b_rawqc);c.run('E1_BC',c.bc)
 for i,r in enumerate(a.recipe):c.run('recipe_'+str(i),lambda r=r:c.generic(r))
 for name in ['Joint3']:
  if not a.recipe:c.status.append({'experiment':name,'status':'BLOCKED','detail':'need frozen target-level table recipe; use result_inventory.csv, never infer cluster from truncated sample ID'})
 pd.DataFrame(c.rows).to_csv(a.out/'bootstrap_comparison.csv',index=False);pd.DataFrame(c.status).to_csv(a.out/'status.csv',index=False);jwrite(a.out/'input_sha256.json',c.inputs);print(pd.DataFrame(c.status).to_string(index=False));return 2 if any(x['status']=='FAIL' for x in c.status) else 0
if __name__=='__main__':sys.exit(main())
