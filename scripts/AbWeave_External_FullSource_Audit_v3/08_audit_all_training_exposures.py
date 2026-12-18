#!/usr/bin/env python3
"""Audit Graph/OAS/Thera sequence exposure and Thera target annotations.

Full mode reads all 4,867 Graph examples, 100,000 OAS records, and 1,209 Thera
records and verifies train/val/test counts. --inspect-only reads HEADERS ONLY.
The target_raw field in Thera is a target NAME, not an antigen sequence.
This is not a proof of unseen antigen families or zero pretraining exposure.
"""
import argparse, csv, gzip, hashlib, json, math, re, sys
from collections import defaultdict,Counter
from pathlib import Path
import pandas as pd
from Bio import SeqIO

ROOT_DEFAULT='/data/lis/xabgen_v2'
EXPECTED={'graph':{'train':3467,'val':399,'test':1001},
          'oas':{'train':80000,'val':10000,'test':10000},
          'thera':{'train':966,'val':121,'test':122}}
ALIASES={
 '13HA':{'CD30','TNFRSF8','P28908','TUMOR NECROSIS FACTOR RECEPTOR SUPERFAMILY MEMBER 8'},
 '9XB6':{'IL33','IL-33','O95760','INTERLEUKIN 33','INTERLEUKIN-33'},
 '32MG':{'TREM2','TREM-2','Q9NZC2','TRIGGERING RECEPTOR EXPRESSED ON MYELOID CELLS 2'},
 '13BS':{'IL36RN','IL-36RA','Q9UBH0'},
 '9TVR':{'FGFR4','P22455'},
}
H_KEYS=['heavy_seq','vh_seq','vh_sequence','sequence_vh','vh','heavy_sequence','h_sequence','seq_heavy','seq_vh','hseq','variable_heavy_sequence','heavy_aa_sequence','sequence_heavy']
L_KEYS=['light_seq','vl_seq','vl_sequence','sequence_vl','vl','light_sequence','l_sequence','seq_light','seq_vl','lseq','variable_light_sequence','light_aa_sequence','sequence_light']
ID_KEYS=['sample_id','record_id','id','sequence_id','pair_id','antibody_id']
SPLIT_KEYS=['split','dataset_split','data_split','partition','subset','fold','set']
AG_SEQ_KEYS=['antigen_seq','antigen_sequence','antigen_aa_sequence','target_antigen_sequence','antigen_full_sequence']
TARGET_KEYS=['target_raw','target_category','target','target_name','target_names','target_antigen','antigen','antigen_name','target_uniprot','antigen_uniprot','uniprot_target','target_uniprot_id']
SEQ=set('ACDEFGHIKLMNPQRSTVWYX')

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def normalize_seq(s):
 if s is None or pd.isna(s):return ''
 return re.sub(r'[^A-Za-z]','',str(s)).upper()

def find_col(cols,candidates,requested=None):
 cols=list(cols)
 if requested:
  if requested not in cols:raise ValueError('Column '+requested+' not in '+str(cols))
  return requested
 found=[k for k in candidates if k in cols]
 return found[0] if found else None

def read_table(path):
 path=Path(path)
 if not path.is_file():raise FileNotFoundError(path)
 return pd.read_csv(path,dtype=str,low_memory=False,keep_default_na=True)

def read_source(source,path,dev4,opts):
 d=read_table(path)
 h=find_col(d.columns,H_KEYS,opts.get(source+'_heavy'))
 l=find_col(d.columns,L_KEYS,opts.get(source+'_light'))
 identifier=find_col(d.columns,ID_KEYS,opts.get(source+'_id'))
 split_col=find_col(d.columns,SPLIT_KEYS,opts.get(source+'_split'))
 cols={'heavy':h,'light':l,'id':identifier,'split':split_col,'target_metadata':[x for x in TARGET_KEYS if x in d.columns]}
 if not h or not identifier:raise ValueError(f'{source}: missing heavy sequence or stable ID. Source columns: {list(d.columns)}. Supply --{source}-heavy/--{source}-id')
 if len(d)!=sum(EXPECTED[source].values()):raise ValueError(f'{source}: wrong source row count {len(d)}')
 if split_col:
  split=d[split_col].astype(str).str.lower().str.strip().replace({'validation':'val','valid':'val','testing':'test','training':'train'})
 else:
  s=read_table(dev4)
  ds=find_col(s.columns,SPLIT_KEYS)
  di=find_col(s.columns,ID_KEYS)
  if not ds or not di:raise ValueError(f'{source}: no split column in source and DEV4 sidecar missing id/split')
  mapping=dict(zip(s[di].astype(str),s[ds].astype(str).str.lower().str.strip().replace({'validation':'val','valid':'val','training':'train'})))
  split=d[identifier].astype(str).map(mapping)
  if split.isna().any():raise ValueError(f'{source}: {split.isna().sum()} source IDs absent in DEV4 split table')
 counts=split.value_counts().to_dict()
 if counts!=EXPECTED[source]:raise ValueError(f'{source}: split counts mismatch {counts} != {EXPECTED[source]}')
 ids=d[identifier].astype(str)
 if ids.duplicated().any():raise ValueError(f'{source}: duplicated source IDs ({ids.duplicated().sum()})')
 heavy=d[h].map(normalize_seq)
 light=d[l].map(normalize_seq) if l else pd.Series(['']*len(d),index=d.index)
 if (heavy.str.len()<35).any():raise ValueError(f'{source}: short/empty heavy-chain records {(heavy.str.len()<35).sum()}')
 for seqcol,nm in ((heavy,'heavy'),(light,'light')):
  bad=seqcol.map(lambda s:bool(s) and not set(s)<=SEQ)
  if bad.any():raise ValueError(f'{source}: invalid {nm} residues in {int(bad.sum())} rows')
 rows=[{'source':source,'split':sp,'sample_id':sid,'heavy':hh,'light':ll} for sp,sid,hh,ll in zip(split,ids,heavy,light)]
 targets=[]
 additional_antigens=[]
 for seqcol in [x for x in AG_SEQ_KEYS if x in d.columns]:
  for row_id,val,sp in zip(ids,d[seqcol],split):
   ant_seq=normalize_seq(val)
   if not ant_seq:continue
   if len(ant_seq)<30 or not set(ant_seq)<=SEQ:
    raise ValueError(f'{source}: invalid antigen sequence in explicit column {seqcol}, sample={row_id}')
   additional_antigens.append({'source':source,'split':sp,'sample_id':row_id,'chain_id':seqcol,'antigen_seq':ant_seq})
 for targetcol in cols['target_metadata']:
  for row_id,val,sp in zip(ids,d[targetcol],split):
   if pd.isna(val):continue
   targets.append({'source':source,'split':sp,'sample_id':row_id,'field':targetcol,'value':str(val)})
 return rows,targets,additional_antigens,{'source_path':str(path),'sha256':sha(path),'n_rows':len(d),'split_counts':counts,'columns_used':cols,'light_nonempty':int((light.str.len()>0).sum()),'n_target_metadata_cells':len(targets),'n_explicit_antigen_seqs':len(additional_antigens)}

def read_graph(graph_dir):
 graph_dir=Path(graph_dir)
 prov=graph_dir/'graph_antigen_export_audit.json'
 if not prov.exists():raise FileNotFoundError(prov)
 a=json.loads(prov.read_text())
 if a.get('status')!='COMPLETE_GRAPH_EXPORT':raise RuntimeError('Graph export not complete: '+a.get('status','unknown'))
 rows=[];ant=[];paths={}
 for sp,expected in EXPECTED['graph'].items():
  p=graph_dir/f'all_chains_{sp}.csv'
  d=read_table(p)
  if d.sample_id.nunique()!=expected:raise ValueError(f'graph {sp}: {d.sample_id.nunique()} != {expected}')
  ant.append((sp,graph_dir/f'antigen_{sp}.csv'))
  if d.duplicated(['sample_id','chain_id']).any():raise ValueError(f'graph {sp} duplicate chain IDs')
  for sid,g in d.groupby('sample_id',sort=False):
   hs=g[g.chain_type=='antibody_H'].sequence.tolist();ls=g[g.chain_type=='antibody_L'].sequence.tolist()
   if not hs:raise ValueError(f'Graph {sp} {sid}: no antibody H')
   # Multiple chains of same role are unusual; fail closed for exact pair match.
   if len(hs)>1 or len(ls)>1:raise ValueError(f'Graph {sp} {sid}: multiple antibody H/L chain records')
   rows.append({'source':'graph','split':sp,'sample_id':sid,'heavy':hs[0],'light':ls[0] if ls else ''})
  paths[sp]={'path':str(p),'sha256':sha(p),'samples':d.sample_id.nunique(),'chains':len(d)}
 return rows,ant,paths

def external_queries(public):
 public=Path(public)
 fasta=list(SeqIO.parse(public/'external_antigens.fasta','fasta'))
 if len(fasta)<3:raise RuntimeError('At least three external antigen FASTA records required')
 ext={}
 for rec in fasta:
  pid=rec.id.split('|')[0].upper()
  q=str(rec.seq).upper()
  if len(q)<30 or not set(q)<=SEQ:raise ValueError('Invalid antigen '+pid)
  f=public/'templates'/f'{pid}_antibody.fasta'
  if not f.exists():raise FileNotFoundError('Expected external antibody FASTA '+str(f))
  a=list(SeqIO.parse(f,'fasta'))
  h=next((str(x.seq).upper() for x in a if x.id.lower().endswith('heavy')),None)
  l=next((str(x.seq).upper() for x in a if x.id.lower().endswith('light')),None)
  if not h or not l:raise ValueError('External PDB missing paired H/L FASTA '+pid)
  ext[pid]={'antigen':q,'heavy':h,'light':l,'description':rec.description}
 return ext

def chain_exposure(q,s):
 if not s or len(s)<70:return {'exact':False,'partial_90aa':False}
 exact=q==s or (len(s)>=90 and s in q) or (len(q)>=90 and q in s)
 partial=(any(s[i:i+90] in q for i in range(max(0,len(s)-89))) if len(s)>=90 else False)
 return {'exact':exact,'partial_90aa':partial}

def audit_antibodies(external,rows):
 results=[];summary=[]
 for pid,q in external.items():
  totals=defaultdict(Counter);samples=[]
  for r in rows:
   h=chain_exposure(q['heavy'],r['heavy']);l=chain_exposure(q['light'],r['light'])
   pair=h['exact'] and l['exact']
   if h['exact'] or l['exact'] or pair or h['partial_90aa'] or l['partial_90aa']:
    samples.append({'pdb_id':pid,'source':r['source'],'split':r['split'],'sample_id':r['sample_id'],
                    'exact_heavy_or_full_variable_containment':int(h['exact']),
                    'exact_light_or_full_variable_containment':int(l['exact']),
                    'exact_pair_both_chains':int(pair),
                    'heavy_90aa_exact_segment':int(h['partial_90aa']),
                    'light_90aa_exact_segment':int(l['partial_90aa'])})
   for name,val in [('exact_H',h['exact']),('exact_L',l['exact']),('exact_pair',pair),('H_90aa',h['partial_90aa']),('L_90aa',l['partial_90aa'])]:totals[(r['source'],r['split'])][name]+=int(val)
  results+=samples
  for (source,split),ctr in sorted(totals.items()):
   summary.append({'pdb_id':pid,'source':source,'split':split,**{k:int(ctr[k]) for k in ['exact_H','exact_L','exact_pair','H_90aa','L_90aa']}})
 return results,summary

def metadata_hits(external,targets):
 """Conservative target-name/UniProt matching, not a protein sequence match.

 Normalizing separators allows IL33, IL-33 and IL 33 to match, while
 alphanumeric token boundaries prevent arbitrary substring hits.
 """
 records=[]
 for pid in external:
  terms=ALIASES.get(pid,set())
  for row in targets:
   val=str(row['value']).upper()
   matched=[]
   for t in sorted(terms):
    term=t.upper()
    if re.search(r'(?<![A-Z0-9])'+re.escape(term)+r'(?![A-Z0-9])',val):
     matched.append(t);continue
    # Separator-tolerant exact phrase matching, with token boundaries in
    # original metadata to avoid substrings of unrelated protein identifiers.
    tokens=re.findall(r'[A-Z0-9]+',term)
    if len(tokens)>1:
     pattern=r'(?<![A-Z0-9])'+r'[^A-Z0-9]*'.join(map(re.escape,tokens))+r'(?![A-Z0-9])'
     if re.search(pattern,val):matched.append(t)
    elif re.fullmatch(r'[A-Z]+[0-9]+',term):
     m=re.match(r'([A-Z]+)([0-9]+)',term)
     pattern=r'(?<![A-Z0-9])'+re.escape(m.group(1))+r'[^A-Z0-9]*'+re.escape(m.group(2))+r'(?![A-Z0-9])'
     if re.search(pattern,val):matched.append(t)
   if matched:
    records.append({'pdb_id':pid,**row,'matched_aliases':'|'.join(sorted(set(matched)))})
 return records

def write(path,records,cols):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(records)

def target_inventory(targets):
 """Counts for auditing whether Thera target_raw was actually read.

 Each (source, split, field, value) frequency is retained; these values
 are annotations, not a source of molecular antigen amino-acid sequences.
 """
 c=Counter((r['source'],r['split'],r['field'],r['value']) for r in targets)
 return [dict(source=k[0],split=k[1],field=k[2],value=k[3],n_rows=int(n))
         for k,n in sorted(c.items())]

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--root',default=ROOT_DEFAULT)
 ap.add_argument('--graph-dir',required=True)
 ap.add_argument('--public',required=True)
 ap.add_argument('--out',required=True)
 ap.add_argument('--inspect-only',action='store_true')
 for source in ('oas','thera'):
  for key in ('heavy','light','id','split'):ap.add_argument(f'--{source}-{key}')
 a=ap.parse_args();root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 sources={
 'oas':root/'dataset/oas_human_paired_strict_v2/manifests/oas_human_paired_strict_v3_1.csv.gz',
 'thera':root/'dataset/therasabdab/component_split_direct_fv_v2/thera_all_split_arms.csv'}
 sidecars={
 'oas':root/'dataset/processed/developability/v35_new_split_20260728/oas/oas_dev4.csv',
 'thera':root/'dataset/processed/developability/v35_new_split_20260728/thera/thera_dev4.csv'}
 options=vars(a)
 if a.inspect_only:
  headers={}
  for name,p in sources.items():
   if not p.exists():headers[name]={'status':'MISSING','path':str(p)};continue
   with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as fh:
    header=next(csv.reader(fh))
   headers[name]={'status':'SCHEMA_ONLY_NOT_LOADED',
                  'path':str(p),'n_columns':len(header),'columns':header,
                  'suggested':{key:find_col(header,keys) for key,keys in [('heavy',H_KEYS),('light',L_KEYS),('id',ID_KEYS),('split',SPLIT_KEYS)]},
                  'target_annotation_fields':[c for c in TARGET_KEYS if c in header],
                  'explicit_antigen_seq_fields':[c for c in AG_SEQ_KEYS if c in header],
                  'note':'No sequences or annotations have been audited yet; rerun WITHOUT --inspect-only.'}
  (out/'source_column_discovery.json').write_text(json.dumps(headers,indent=2,ensure_ascii=False))
  print('INSPECT_ONLY (schemas only; OAS and Thera NOT YET AUDITED)',out/'source_column_discovery.json');return 0
 external=external_queries(a.public)
 graphrows,antigens,graph_src=read_graph(a.graph_dir)
 rows=list(graphrows);targets=[];extra_antigens=[];prov={'graph':graph_src}
 for name,p in sources.items():
  r,t,ag,pr=read_source(name,p,sidecars[name],options)
  rows.extend(r);targets+=t;extra_antigens+=ag;prov[name]=pr
 hits,summ=audit_antibodies(external,rows)
 mh=metadata_hits(external,targets)
 write(out/'all_training_target_annotations.csv',targets,['source','split','sample_id','field','value'])
 write(out/'target_annotation_inventory.csv',target_inventory(targets),['source','split','field','value','n_rows'])
 write(out/'source_coverage_by_split.csv',
       [{'source':src,'split':sp,'n_records':sum(r['source']==src and r['split']==sp for r in rows),
         'expected_records':EXPECTED[src][sp]} for src in EXPECTED for sp in EXPECTED[src]],
       ['source','split','n_records','expected_records'])
 write(out/'external_antibody_overlaps.csv',hits,['pdb_id','source','split','sample_id','exact_heavy_or_full_variable_containment','exact_light_or_full_variable_containment','exact_pair_both_chains','heavy_90aa_exact_segment','light_90aa_exact_segment'])
 write(out/'external_antibody_summary.csv',summ,['pdb_id','source','split','exact_H','exact_L','exact_pair','H_90aa','L_90aa'])
 write(out/'external_target_metadata_hits.csv',mh,['pdb_id','source','split','sample_id','field','value','matched_aliases'])
 write(out/'additional_training_antigens.csv',extra_antigens,['source','split','sample_id','chain_id','antigen_seq'])
 for pid in external:
  print(pid,'antibody overlaps',sum(h['pdb_id']==pid for h in hits),'target metadata hits',sum(m['pdb_id']==pid for m in mh))
 (out/'training_source_coverage.json').write_text(json.dumps({'status':'COMPLETE_FOR_GRAPH_OAS_THERA_TABLES_NOT_ALL_PROTEIN_PRETRAINING',
   'candidate_pdbs':list(external),'n_graph_source_rows':len(graphrows),
   'n_all_training_source_rows':len(rows),'n_additional_explicit_antigen_sequences':len(extra_antigens),
   'n_target_annotation_cells':len(targets),'n_target_name_hits':len(mh),
   'source_provenance':prov,
   'warnings':['Graph provides known antigen chains; additional explicitly named antigen-sequence fields from OAS/Thera are exported separately when present.',
               'Thera target annotations are not an antigen sequence-alignment database.',
               'Exact/90-aa antibody matches are exposure flags, not complete homology screening.',
               'The external PDB Fab H/L FASTA may contain constant regions; query alignment should use Fv sequences for full near-homology analysis.',
               'Other training data and pretrained protein model corpora are not audited here.',
               'Absence of hits is not evidence of complete antibody or antigen structural-family independence.']},indent=2))
 print('AUDIT FINISHED',out, 'Graph/OAS/Thera all loaded and split counts verified;',
       'Thera target_raw metadata rows:',sum(r['source']=='thera' and r['field']=='target_raw' for r in targets),
       'OAS antigen sequence rows:',sum(r['source']=='oas' for r in extra_antigens))
 print('NOTE: antigen sequence homology and other model pretraining sources still require separate checks')
 return 0
if __name__=='__main__':sys.exit(main())
