#!/usr/bin/env python3
"""Recompute historical Sharma/AB-Gen-style sequence proxies on frozen AbWeave candidates.

Origin of formulas & tables: Sharma et al., PNAS 2014; Xu et al., GPB 2023;
DMS_opt/helpers.R (historical reference implementation). No imputation, no hidden thresholds.

IMPORTANT: This is an *explicit Python port of a historic implementation* and must
be benchmarked against the exact tool used for the claimed study before describing
it as bitwise equivalent to DualGPT-AB. MHC-II is not inferred from these proxies.
"""
import argparse, collections, functools, hashlib, json, math, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

V=['full','node_only','node_pair','recycle1','no_interface','no_oas','no_pairdist']
KEY=['variant','sample_id','design_id']
AA20='ACDEFGHIKLMNPQRSTVWY'
AA3={"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y", "HID":"H","HIE":"H","HIP":"H","CYX":"C","MSE":"M","ASH":"D","GLH":"E","LYN":"K"}
BASE=Path(__file__).resolve().parent

def die(s): raise SystemExit('[STOP] '+str(s))
def file_hash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def clean_seq(s,what):
 s=str(s).strip().upper()
 if not s or not set(s)<=set(AA20):raise ValueError(f'{what}: missing or noncanonical sequence: {s[:80]!r}')
 return s

def load_ref():
 p={};e={}
 for line in (BASE/'ref/pKas_DMS_opt.csv').read_text().splitlines():
  a,*values=line.strip().split(',')
  p[a]=[float(x) if x else None for x in values]
 for line in (BASE/'ref/Eisenberg_DMS_opt.csv').read_text().splitlines():
  a,x,y=line.split(',');e[a]=float(x)
 if len(p)!=20 or len(e)!=20:die('reference pKa/Eisenberg AA tables incomplete')
 return p,e
P,EI=load_ref()
PHOBIC=set('ACFILPVWY')
PHILIC=set(AA20)-PHOBIC

@functools.lru_cache(maxsize=250000)
def net_charge_historical(seq,ph=5.5):
 """Port of DMS_opt/helpers.R `net_charge`, including original rowwise pKa convention.

 This is historical reference behaviour, not a claim that each internal residue
 physically carries an N- and C-terminus. That distinction needs disclosure.
 """
 seq=clean_seq(seq,'netcharge')
 count=collections.Counter(seq);total=0.0
 for aa,n in count.items():
  ac,bc,sc=P[aa]
  # Exact R helper operations: dod[,1] negative acid, dod[,2] positive base;
  # side-chain acid rows C/D/E/Y and base rows H/K/R.
  v= -1/(10**(ac-ph)+1) + 1-1/(10**(bc-ph)+1)
  if sc is not None:
   frac=1/(10**(sc-ph)+1)
   if aa in 'CDEY':v-=frac
   elif aa in 'HKR':v+=1-frac
   else:raise ValueError('Unexpected sidechain pKa for '+aa)
  total+=n*v
 return float(total)

@functools.lru_cache(maxsize=250000)
def hi_eisenberg_historical(seq):
 """HIndex = -sum(Eisenberg[phobic])/sum(Eisenberg[philic]), no smoothing."""
 seq=clean_seq(seq,'HIndex');c=collections.Counter(seq)
 num=sum(c[a]*EI[a] for a in PHOBIC)
 den=sum(c[a]*EI[a] for a in PHILIC)
 if abs(den)<1e-12:return math.nan
 return float(-num/den)

def score_one(h,l,h3,l1,l3):
 h=clean_seq(h,'vh_seq');l=clean_seq(l,'vl_seq')
 h3=clean_seq(h3,'cdr_h3');l1=clean_seq(l1,'cdr_l1');l3=clean_seq(l3,'cdr_l3')
 # The input CDR strings originate from per-chain AbNumber IMGT numbering during
 # `prepare`. A CDR motif can legitimately occur multiple times in a variable
 # sequence; substring uniqueness is NOT a biological or numbering requirement.
 # Confirm only that it occurs at least once on its numbered parent chain.
 for c,full,label in [(h3,h,'H3'),(l1,l,'L1'),(l3,l,'L3')]:
  if c not in full:raise ValueError(f'{label} IMGT-numbered region is absent from corresponding variable chain')
 qh=net_charge_historical(h);ql=net_charge_historical(l)
 hi3=hi_eisenberg_historical(h3)
 hi1=hi_eisenberg_historical(l1)
 hiL3=hi_eisenberg_historical(l3)
 for name,value in [('H3',hi3),('L1',hi1),('L3',hiL3)]:
  if not math.isfinite(value):
   raise ValueError(f'{name} Eisenberg index nonfinite (zero hydrophilic denominator); manual audit required')
 return dict(lit_VHCharge=qh,lit_VLCharge=ql,lit_FvNetCharge=qh+ql,lit_FvCSP=qh*ql,
             lit_HIndex_H3=hi3,lit_HIndex_L1=hi1,lit_HIndex_L3=hiL3,
             lit_HISum=hi3+hi1+hiL3)

def read_csv(path):
 p=Path(path)
 if not p.is_file():die('missing '+str(p))
 return pd.read_csv(p,dtype={k:str for k in KEY},low_memory=False)

def strict_ids(path):
 d=pd.read_csv(path,dtype=str)
 c='sample_id' if 'sample_id' in d else 'target_id' if 'target_id' in d else None
 if not c:die('strict file lacks sample_id or target_id')
 ids=set(d[c].dropna().astype(str).str.strip())
 if len(ids)!=893:die(f'strict targets={len(ids)} not 893')
 return ids

def verify_candidates(df,strict,who):
 if not set(KEY)<=set(df):die(who+' lacks candidate key columns '+str(set(KEY)-set(df)))
 if df[KEY].isna().any().any():die(who+' null candidate IDs')
 if df.duplicated(KEY).any():die(who+' duplicated candidate keys')
 if set(df.variant)!=set(V):die(who+' variant mismatch')
 if len(df)!=62510:die(f'{who}: rows={len(df)}, expected 62510')
 if set(df.sample_id)!=strict:die(who+' target set differs from strict')
 counts=df.groupby(['sample_id','variant']).size()
 if len(counts)!=6251 or not counts.eq(10).all():die(who+' target x variant counts invalid')
 return df

def pdb_sequences(path):
 """Read only CA records, alternate A or blank; no PDBFixer or OpenMM."""
 path=Path(str(path))
 if not path.is_file():raise FileNotFoundError(path)
 chains=collections.defaultdict(collections.OrderedDict)
 with path.open(errors='replace') as f:
  for line in f:
   if line.startswith('ENDMDL'):break
   if not line.startswith('ATOM  ') or line[12:16].strip()!='CA':continue
   if line[16:17] not in (' ','A'):continue
   cid=line[21:22].strip();res=line[17:20].strip().upper()
   if res not in AA3:continue
   rid=(line[22:26].strip(),line[26:27].strip())
   if rid not in chains[cid]:chains[cid][rid]=AA3[res]
 return {c:''.join(rs.values()) for c,rs in chains.items() if rs}

@functools.lru_cache(maxsize=200000)
def number_cdr(seq,expected):
 try:from abnumber import Chain
 except ImportError:raise RuntimeError('abnumber/ANARCI missing. Install per README or use prepared IMGT region table.')
 chain=Chain(seq,scheme='imgt',cdr_definition='imgt')
 ct=str(chain.chain_type).upper()
 if expected=='H' and ct!='H':raise ValueError('IMGT chain classified '+ct+' not H')
 if expected=='L' and ct not in ('K','L'):raise ValueError('IMGT chain classified '+ct+' not K/L')
 return (str(chain.cdr1_seq),str(chain.cdr3_seq),ct)

def resolve_antibody_chains(all_ch, model_ab, heavy_override='', light_override=''):
 """Use per-target antibody-only role IDs, then classify H vs K/L by IMGT.

 Antigen chains MUST NOT be used as a fallback. Chain order is not H/L order.
 """
 ids=[q.strip() for q in str(model_ab).split(':') if q.strip()]
 if len(ids)!=2 or len(set(ids))!=2:
  raise ValueError(f'model_ab must identify exactly two distinct antibody chains, got {model_ab!r}')
 missing=[q for q in ids if q not in all_ch]
 if missing:
  raise ValueError(f'PDB missing model_ab chains={missing}; model_ab={ids}, PDB={sorted(all_ch)}')
 if bool(heavy_override) != bool(light_override):
  raise ValueError('--heavy-chain and --light-chain must be supplied together')
 if heavy_override:
  if {heavy_override,light_override}!=set(ids):
   raise ValueError('chain overrides must match the antibody chains from roles model_ab')
  hc,lc=heavy_override,light_override
  h1,h3,ht=number_cdr(all_ch[hc],'H')
  l1,l3,lt=number_cdr(all_ch[lc],'L')
  return hc,lc,h1,h3,l1,l3,ht,lt
 classifications=[]
 for cid in ids:
  try:
   c1,c3,ct=number_cdr(all_ch[cid],'')
  except Exception as ex:
   raise ValueError(f'IMGT numbering failed for antibody chain {cid}: {ex!r}') from ex
  classifications.append((cid,c1,c3,ct))
 heavy=[x for x in classifications if x[3]=='H']
 light=[x for x in classifications if x[3] in ('K','L')]
 if len(heavy)!=1 or len(light)!=1:
  types=[(x[0],x[3]) for x in classifications]
  raise ValueError(f'Expected exactly one H and one K/L by IMGT for model_ab={ids}; got {types}')
 hc,h1,h3,ht=heavy[0]
 lc,l1,l3,lt=light[0]
 if not all([h1,h3,l1,l3]):raise ValueError('missing IMGT CDR region')
 return hc,lc,h1,h3,l1,l3,ht,lt


def prepare(a):
 strict=strict_ids(a.strict)
 d=verify_candidates(read_csv(a.manifest).loc[lambda x:x.sample_id.isin(strict)].copy(),strict,'input manifest')
 if a.pdb_col not in d:die('missing PDB column '+a.pdb_col+'; inspect merged v491 or source manifest')
 roles=pd.read_csv(a.roles,dtype=str).fillna('')
 if not {'sample_id','model_ab'}<=set(roles):die('roles needs sample_id and model_ab')
 if roles.sample_id.duplicated().any():die('duplicated sample role')
 roles=roles.set_index('sample_id').to_dict('index')
 if set(d.sample_id)-set(roles):die('missing roles for targets: '+str(sorted(set(d.sample_id)-set(roles))[:5]))
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 tmp=out.with_suffix('.partial.csv')
 errors=[];n=0
 with tmp.open('w') as handle:
  import csv
  fields=KEY+['vh_seq','vl_seq','cdr_h3','cdr_l1','cdr_l3','vh_numbered_type','vl_numbered_type','source_B_pdb','source_chain_h','source_chain_l']
  writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
  for row in d.sort_values(KEY).to_dict('records'):
   try:
    sid=row['sample_id'];p=row[a.pdb_col];all_ch=pdb_sequences(p)
    hc,lc,h1,h3,l1,l3,ht,lt=resolve_antibody_chains(all_ch,roles[sid]['model_ab'],a.heavy_chain,a.light_chain)
    vh,vl=all_ch[hc],all_ch[lc]
    record={k:str(row[k]) for k in KEY}
    record.update(vh_seq=vh,vl_seq=vl,cdr_h3=h3,cdr_l1=l1,cdr_l3=l3,
                  vh_numbered_type=ht,vl_numbered_type=lt,source_B_pdb=str(p),source_chain_h=hc,source_chain_l=lc)
    writer.writerow(record);n+=1
   except Exception as ex:
    errors.append({**{k:str(row[k]) for k in KEY},'error':repr(ex)})
    if len(errors)>=a.max_errors:break
   if (n+len(errors))%2000==0:print(f'[PREPARE] processed={n+len(errors)} valid={n} errors={len(errors)}',flush=True)
 if errors:
  audit=out.with_suffix('.errors.csv');pd.DataFrame(errors).to_csv(audit,index=False)
  die(f'prepare incomplete; errors={len(errors)}; see {audit}; partial={tmp}')
 if n!=62510:die(f'prepare rows={n} !=62510')
 os.replace(tmp,out);print('[DONE] complete 62510 prepared full Fv sequences ->',out)


def probe(a):
 roles=pd.read_csv(a.roles,dtype=str).fillna('')
 if not {'sample_id','model_ab'}<=set(roles):die('roles needs sample_id and model_ab')
 hit=roles[roles.sample_id==a.sample_id]
 if len(hit)!=1:die(f'expected one role for {a.sample_id!r}, got {len(hit)}')
 manifest=read_csv(a.manifest)
 hitm=manifest[(manifest.sample_id==a.sample_id)&(manifest.variant==a.variant)]
 if hitm.empty:die(f'no manifest rows for {a.sample_id!r} {a.variant!r}')
 row=hitm.iloc[0]
 path=row[a.pdb_col]
 all_ch=pdb_sequences(path)
 print('[PROBE] target=',a.sample_id,'variant=',a.variant,'design_id=',row.design_id)
 print('[PROBE] PDB=',path)
 print('[PROBE] all chains=',{k:len(v) for k,v in all_ch.items()})
 print('[PROBE] model_ab=',hit.iloc[0].model_ab,'model_ag=',hit.iloc[0].get('model_ag',''))
 hc,lc,h1,h3,l1,l3,ht,lt=resolve_antibody_chains(all_ch,hit.iloc[0].model_ab)
 print('[PASS] heavy chain ID=',hc,'type=',ht,'VH len=',len(all_ch[hc]),'CDRH3=',h3)
 print('[PASS] light chain ID=',lc,'type=',lt,'VL len=',len(all_ch[lc]),'CDRL1=',l1,'CDRL3=',l3)


def pdb_cluster(sid):
 # Identity grouping follows previous strict893 analysis where same PDB can contribute multiple targets.
 match=re.match(r'pdb_([^_]+)',str(sid))
 return match.group(1).lower() if match else str(sid)

def cluster_ci(x,groups,nboot,seed):
 data=pd.DataFrame({'x':np.asarray(x,float),'cluster':np.asarray(groups,str)})
 if not np.isfinite(data.x).all():die('nonfinite values for bootstrap')
 agg=data.groupby('cluster',sort=True).x.agg(['sum','count'])
 s=agg['sum'].to_numpy();n=agg['count'].to_numpy()
 rng=np.random.default_rng(seed)
 draws=[]
 for i in range(nboot):
  ix=rng.integers(len(s),size=len(s))
  draws.append(s[ix].sum()/n[ix].sum())
 return float(np.mean(x)),float(np.quantile(draws,.025)),float(np.quantile(draws,.975)),len(s)

def score(a):
 strict=strict_ids(a.strict)
 cohorts=verify_candidates(read_csv(a.candidates),strict,'v50 candidate table')
 sequences=verify_candidates(read_csv(a.sequences),strict,'sequence table')
 need=['vh_seq','vl_seq','cdr_h3','cdr_l1','cdr_l3']
 if not set(need)<=set(sequences):die('missing full variable/CDR fields '+str(set(need)-set(sequences)))
 seqs=sequences[KEY+need].copy()
 merged=cohorts.merge(seqs,on=KEY,validate='one_to_one',how='left',indicator=True)
 if not merged['_merge'].eq('both').all():die('one or more candidate keys missing in sequence table')
 merged=merged.drop(columns='_merge')
 # Important: this join proves keys match; because v50 sequence_crosscheck=False,
 # a true independent candidate sequence validation requires a separate source check.
 fields=['lit_VHCharge','lit_VLCharge','lit_FvNetCharge','lit_FvCSP','lit_HIndex_H3','lit_HIndex_L1','lit_HIndex_L3','lit_HISum']
 scores=[];errors=[]
 for i,(h,l,h3,l1,l3) in enumerate(merged[need].itertuples(index=False,name=None)):
  try:scores.append(score_one(h,l,h3,l1,l3))
  except Exception as ex:
   if len(errors)<25:errors.append({**{k:merged.iloc[i][k] for k in KEY},'error':repr(ex)})
   scores.append({k:math.nan for k in fields})
  if (i+1)%10000==0:print('[SCORE]',i+1,'/',len(merged),flush=True)
 if errors:
  p=Path(a.outdir);p.mkdir(parents=True,exist_ok=True)
  pd.DataFrame(errors).to_csv(p/'score_errors.csv',index=False)
  die('Invalid sequences / zero Eisenberg denominator; no final score written: '+str(errors[:3]))
 merged=pd.concat([merged.reset_index(drop=True),pd.DataFrame(scores)],axis=1)
 for k in fields:
  if not np.isfinite(merged[k].to_numpy(dtype=float)).all():die('nonfinite '+k)
 merged['pass_lit_FvNetCharge']=(merged.lit_FvNetCharge<6.20).astype(int)
 merged['pass_lit_FvCSP']=(merged.lit_FvCSP>6.61).astype(int)
 merged['pass_lit_HISum']=((merged.lit_HISum>=0)&(merged.lit_HISum<=4)).astype(int)
 merged['pass_lit_joint3']=(merged[['pass_lit_FvNetCharge','pass_lit_FvCSP','pass_lit_HISum']].all(axis=1)).astype(int)
 names=['pass_lit_FvNetCharge','pass_lit_FvCSP','pass_lit_HISum','pass_lit_joint3']
 if a.mhc_table:
  mhc=pd.read_csv(a.mhc_table,dtype={k:str for k in KEY},low_memory=False)
  if not set(KEY+['MHCII_minPR'])<=set(mhc):die('MHCII table needs candidate keys + MHCII_minPR')
  verify_candidates(mhc,strict,'MHCII table')
  merged=merged.merge(mhc[KEY+['MHCII_minPR']],on=KEY,how='left',validate='one_to_one')
  merged['MHCII_minPR']=pd.to_numeric(merged.MHCII_minPR,errors='coerce')
  if not np.isfinite(merged.MHCII_minPR).all():die('missing/invalid real MHCII minPR')
  merged['pass_lit_MHCII']=(merged.MHCII_minPR>2.51).astype(int)
  merged['pass_lit_joint4']=(merged.pass_lit_joint3.astype(bool)&merged.pass_lit_MHCII.astype(bool)).astype(int)
  names+=['pass_lit_MHCII','pass_lit_joint4']
 else:print('[NOTE] No MHC-II result supplied. Only *3-property* joint rate is computed; no 4-property claim.')
 if a.bootstrap<100:die('bootstrap too small')
 out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
 merged.to_csv(out/'Table_candidates_literature_893.csv',index=False)
 comparisons=[]
 for old_metric,new_metric in [('FvNetCharge','lit_FvNetCharge'),('FvCSP','lit_FvCSP'),('HISum','lit_HISum')]:
  if old_metric in merged:
   for v,sub in merged.groupby('variant',sort=False):
    old_vals=pd.to_numeric(sub[old_metric],errors='coerce').to_numpy(float)
    new_vals=sub[new_metric].to_numpy(float)
    if not np.isfinite(old_vals).all():die('nonfinite original '+old_metric)
    comparisons.append({'variant':v,'original_metric':old_metric,'literature_metric':new_metric,
      'original_mean':float(old_vals.mean()),'literature_style_mean':float(new_vals.mean()),
      'fraction_exactly_equivalent_at_tol_1e-5':float(np.isclose(old_vals,new_vals,rtol=0,atol=1e-5).mean())})
 if comparisons:pd.DataFrame(comparisons).to_csv(out/'Table_old_vs_literature_metrics.csv',index=False)
 tv=merged.groupby(['variant','sample_id'],as_index=False)[names].mean()
 for met in names:
  rate=tv[met].copy()
  tv[met+'_PassAt10']=merged.groupby(['variant','sample_id'],sort=False)[met].max().reindex(pd.MultiIndex.from_frame(tv[['variant','sample_id']])).to_numpy()
 tv.to_csv(out/'Table_target_variant_passrates.csv',index=False)
 rows=[];paired=[]
 for met in names:
  pivot=tv.pivot(index='sample_id',columns='variant',values=met)[V].sort_index()
  clusters=[pdb_cluster(s) for s in pivot.index]
  if len(set(clusters))!=493:die(f'PDB-cluster count={len(set(clusters))}, expected 493; inspect sample IDs')
  for i,v in enumerate(V):
   m,lo,hi,n=cluster_ci(pivot[v],clusters,a.bootstrap,a.seed+i+23*len(rows))
   rows.append({'metric':met,'variant':v,'rate':m,'ci95_low':lo,'ci95_high':hi,'n_targets':893,'n_pdb_clusters':n})
  for j,v in enumerate(V[1:]):
   delta=pivot.full-pivot[v]
   m,lo,hi,n=cluster_ci(delta,clusters,a.bootstrap,a.seed+10000+j+51*len(paired))
   paired.append({'metric':met,'contrast':'full_minus_'+v,'mean_delta':m,'ci95_low':lo,'ci95_high':hi,'n_targets':893,'n_pdb_clusters':n})
 abs_df=pd.DataFrame(rows);abs_df.to_csv(out/'Table_literature_passrates_PDB_CI.csv',index=False)
 pd.DataFrame(paired).to_csv(out/'Table_literature_full_vs_ablations_CI.csv',index=False)
 fig_out=out/'Fig_literature_property_passrates_893.pdf'
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 n=len(names);fig,axs=plt.subplots(1,n,figsize=(max(13,n*3.6),4.2),layout='constrained')
 axs=np.atleast_1d(axs)
 for j,met in enumerate(names):
  d=abs_df[abs_df.metric==met].set_index('variant').reindex(V)
  y=d.rate.to_numpy(float);lo=d.ci95_low.to_numpy(float);hi=d.ci95_high.to_numpy(float)
  axs[j].bar(np.arange(7),y,color=['#285D7A']+['#A1B6C3']*6,width=.72)
  axs[j].errorbar(np.arange(7),y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt='none',ecolor='#222222',capsize=2,linewidth=.7)
  axs[j].set_xticks(np.arange(7),['Full','Node\nonly','Node\n+Pair','Recycle1','No\ninterface','No\nOAS','No\npairdist'],rotation=40,ha='right')
  axs[j].set_ylim(0,1.03);axs[j].set_title(chr(65+j)+'  '+met.replace('pass_lit_',''),loc='left',fontsize=10)
  axs[j].set_ylabel('Candidate pass rate');axs[j].grid(axis='y',alpha=.15)
 fig.suptitle('Historical AB-Gen/Sharma-style developability proxies | strict 893 targets (candidate-level, PDB-cluster CIs)',fontsize=12)
 fig.savefig(fig_out,bbox_inches='tight');fig.savefig(fig_out.with_suffix('.png'),dpi=220,bbox_inches='tight');plt.close(fig)
 audit={'cohort':{'targets':893,'variants':7,'candidates':62510,'candidate_score_provenance':'v50 candidate keys + user-provided annotated full variable domains'},
  'reference_method':'Python port of DMS_opt historical Sharma-style parameters; not independently proven bitwise identical to DualGPT-AB scoring pipeline',
  'reference_tables':{f.name:file_hash(f) for f in sorted((BASE/'ref').glob('*.csv'))},
  'inputs':{k:{'path':str(Path(p).resolve()),'sha256':file_hash(p)} for k,p in [('candidates',a.candidates),('sequences',a.sequences),('strict',a.strict)]},
  'MHCII_included':bool(a.mhc_table),'HER2_specificity_included':False,
  'notes':['Net charge follows historical DMS_opt per-residue pKa algorithm at pH 5.5. The original helper treats terminal pKa contributions on each amino acid type; see source and benchmark reference calibrator.',
          'HI uses Eisenberg ratio (Sharma 2014), L1+L3+H3 in IMGT regions, rather than positive Kyte-Doolittle sum over all six CDRs.',
          'Original Sharma/AB-Gen thresholds were derived in different framework context; pass rates here are cross-framework computational proxy comparisons, NOT clinical success.',
          'No assumption of experimental HER2 binding or real MHC-II scores.','Candidate ID exact match does not independently prove sequence match across original generator and B PDB; perform separate sequence provenance audit.']}
 (out/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
 print('[DONE]',out,'rows',len(merged),'3-property joint computed; MHC-II=',bool(a.mhc_table))
 print(abs_df.pivot(index='variant',columns='metric',values='rate').round(4).to_string())


# Published historical DMS_opt helper's Herceptin reference sequences, used only for
# cross-implementation sanity checks (not as a scaffold for AbWeave candidates).
HERCEPTIN_VH=("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEW"
             "VARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVY"
             "YCSRWGGDGFYAMDYWGQGTLVTVSS")
HERCEPTIN_VL=("DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLI"
             "YSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPP"
             "TFGQGTKVEIK")

def reference_check(a):
 result=score_one(HERCEPTIN_VH,HERCEPTIN_VL,'SRWGGDGFYAMDY','QDVNTA','QQHYTTPPT')
 control=dict(reference='2019 DMS_opt helpers.R Herceptin VH/VL from public repository',
             reference_FvCSP_threshold_from_paper=6.61,
             computed=result,
             warning='The historical helper implementation and published threshold do NOT automatically coincide; do not calibrate using this result as if it were the same output. The H3 region definition also matters.')
 print(json.dumps(control,ensure_ascii=False,indent=2))
 if a.out:Path(a.out).write_text(json.dumps(control,ensure_ascii=False,indent=2)+'\n')

def export_mhc(a):
 """Prepare 15-mers overlapping IMGT CDRH3 with 10 aa flank; no predictor called."""
 import csv,gzip
 strict=strict_ids(a.strict)
 d=verify_candidates(read_csv(a.sequences),strict,'sequences for MHC export')
 if not {'vh_seq','cdr_h3'}<=set(d):die('Need full variable heavy sequence and IMGT CDRH3')
 out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
 mapping=out/'MHCII_candidate_15mer_map.csv.gz'
 fasta=out/'MHCII_unique_15mers.fasta'
 peptide_to_id={};candidate_windows=0
 with gzip.open(mapping,'wt',newline='') as f:
  w=csv.DictWriter(f,fieldnames=KEY+['peptide_id','start_zero_based','peptide'])
  w.writeheader()
  for i,r in enumerate(d[KEY+['vh_seq','cdr_h3']].to_dict('records')):
   vh=clean_seq(r['vh_seq'],'vh_seq');h3=clean_seq(r['cdr_h3'],'cdr_h3')
   if vh.count(h3)!=1:die('CDRH3 cannot be uniquely located in VH: '+str({k:r[k] for k in KEY}))
   begin=vh.index(h3);end=begin+len(h3)
   left=max(0,begin-10);right=min(len(vh),end+10)
   # A 15mer must overlap H3 and lie entirely in the available ±10 flank.
   nwindows=0
   for j in range(left,max(left,right-14)):
    peptide=vh[j:j+15]
    if len(peptide)!=15 or j+15<=begin or j>=end:continue
    if peptide not in peptide_to_id:peptide_to_id[peptide]='pep%07d'%(len(peptide_to_id)+1)
    w.writerow({**{k:r[k] for k in KEY},'peptide_id':peptide_to_id[peptide],
                'start_zero_based':j,'peptide':peptide});candidate_windows+=1;nwindows+=1
   if nwindows==0:die('No overlapping 15mer in 10aa flank for '+str({k:r[k] for k in KEY}))
   if i%10000==0 and i:print('[MHC PREP]',i,flush=True)
 with fasta.open('w') as f:
  for peptide,pid in peptide_to_id.items():f.write('>'+pid+'\n'+peptide+'\n')
 print('[DONE] Unique 15mer peptides=',len(peptide_to_id),'candidate->peptide windows=',candidate_windows)
 print('[NOTE] This is INPUT only. Obtain real NetMHCIIpan v4.1 EL rank for 34 documented HLA-II alleles, then reduce min rank across every scored 15mer and HLA allele per candidate.')
 print('[NOTE] Zero windows are impossible for standard CDRH3; no MHC-II score has been invented.')


def validate_sequences(a):
 """Fast sequence-only preflight. Preserve all 62,510 records and audit repeated CDR motifs."""
 import csv
 strict=strict_ids(a.strict)
 df=verify_candidates(read_csv(a.sequences),strict,'sequence preflight')
 required=['vh_seq','vl_seq','cdr_h3','cdr_l1','cdr_l3']
 if not set(required)<=set(df):die('preflight requires '+str(required))
 out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
 errors=[];repeats=[];counts=collections.Counter()
 for record in df[KEY+required].itertuples(index=False,name=None):
  variant,sid,did,h,l,h3,l1,l3=record
  key={'variant':variant,'sample_id':sid,'design_id':did}
  try:
   h=clean_seq(h,'vh_seq');l=clean_seq(l,'vl_seq')
   h3=clean_seq(h3,'cdr_h3');l1=clean_seq(l1,'cdr_l1');l3=clean_seq(l3,'cdr_l3')
   for label,motif,full in [('H3',h3,h),('L1',l1,l),('L3',l3,l)]:
    n=full.count(motif)
    if n<1:raise ValueError(f'{label} CDR absent from its parent chain')
    if n>1:
     repeats.append({**key,'CDR':label,'substring_occurrences':n,'CDR_sequence':motif})
     counts[f'repeated_{label}']+=1
   result=score_one(h,l,h3,l1,l3)
   if not all(math.isfinite(v) for v in result.values()):raise ValueError('nonfinite property score')
   counts['valid']+=1
  except Exception as ex:
   errors.append({**key,'error':repr(ex)})
 pd.DataFrame(errors,columns=KEY+['error']).to_csv(out/'preflight_errors.csv',index=False)
 pd.DataFrame(repeats,columns=KEY+['CDR','substring_occurrences','CDR_sequence']).to_csv(out/'preflight_repeated_motifs.csv',index=False)
 report={'total':len(df),'valid':counts['valid'],'errors':len(errors),
         'repeated_motifs':len(repeats),'per_CDR_repeats':{k:v for k,v in counts.items() if k.startswith('repeated_')},
         'note':'Repeats are allowed because CDRs were provided by IMGT-numbered AbNumber extraction. CDR-missing and zero-denominator failures are rejected.'}
 (out/'preflight_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
 print('[PREFLIGHT]',json.dumps(report,ensure_ascii=False),flush=True)
 print('[FILES]',out/'preflight_errors.csv',out/'preflight_repeated_motifs.csv')
 if errors:die('sequence preflight found invalid candidates. Inspect preflight_errors.csv, and do NOT drop rows.')
 print('[PASS] complete 62510 candidate preflight, no excluded rows',flush=True)

def inspect(a):
 for label,p in [('strict',a.strict),('manifest',a.manifest),('roles',a.roles)]:
  d=pd.read_csv(p,nrows=2)
  print(label,str(p),'columns:',list(d.columns))
  if label=='manifest':
   cand=[c for c in d if 'pdb' in c.lower() or 'path' in c.lower()]
   print('Candidate PDB/path fields:',cand)
   for c in cand[:12]:print(' ',c,':',str(d.iloc[0].get(c,''))[:200])


def main():
 p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='mode',required=True)
 i=sp.add_parser('inspect');i.add_argument('--manifest',required=True);i.add_argument('--roles',required=True);i.add_argument('--strict',required=True)
 a=sp.add_parser('prepare');a.add_argument('--manifest',required=True);a.add_argument('--roles',required=True);a.add_argument('--strict',required=True)
 a.add_argument('--pdb-col',default='levelB_pdb');a.add_argument('--heavy-chain',default='');a.add_argument('--light-chain',default='');a.add_argument('--output',required=True);a.add_argument('--max-errors',type=int,default=20)
 s=sp.add_parser('score');s.add_argument('--candidates',required=True);s.add_argument('--sequences',required=True);s.add_argument('--strict',required=True);s.add_argument('--outdir',required=True)
 s.add_argument('--mhc-table');s.add_argument('--bootstrap',type=int,default=2000);s.add_argument('--seed',type=int,default=42)
 t=sp.add_parser('probe');t.add_argument('--manifest',required=True);t.add_argument('--roles',required=True);t.add_argument('--sample-id',required=True);t.add_argument('--variant',default='full');t.add_argument('--pdb-col',default='levelB_pdb')
 v=sp.add_parser('validate');v.add_argument('--sequences',required=True);v.add_argument('--strict',required=True);v.add_argument('--outdir',required=True)
 r=sp.add_parser('reference-check');r.add_argument('--out')
 m=sp.add_parser('export-mhc');m.add_argument('--sequences',required=True);m.add_argument('--strict',required=True);m.add_argument('--outdir',required=True)
 args=p.parse_args()
 {'inspect':inspect,'prepare':prepare,'probe':probe,'score':score,'validate':validate_sequences,'reference-check':reference_check,'export-mhc':export_mhc}[args.mode](args)
if __name__=='__main__':main()
