#!/usr/bin/env python3
"""Screen public antigen chains against complete SAbDab2 train/val/test graph extracts.
This is an operational SEQUENCE screen, not a fold/epitope/homology certification.
"""
import argparse,csv,json,re,sys,hashlib
from pathlib import Path
from collections import defaultdict
import pandas as pd
from Bio import SeqIO
from Bio.Align import PairwiseAligner

AA=set('ACDEFGHIKLMNPQRSTVWYX')
EXPECTED={'train':3467,'val':399,'test':1001}

def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 return h.hexdigest()

def pair_score(q,t,al):
 a=al.align(q,t)
 if len(a)==0:return {'identity':0.,'query_cov':0.,'ref_cov':0.,'match_len':0,'aligned':0,'identical':0,'exact_fragment':0}
 c=a[0].coordinates; aligned=matches=0; blocks=[]
 for k in range(c.shape[1]-1):
  x,y=map(int,c[0,k:k+2]);u,v=map(int,c[1,k:k+2])
  if x<y and u<v:
   m=min(y-x,v-u)
   aligned+=m;matches+=sum(a==b for a,b in zip(q[x:x+m],t[u:u+m]));blocks.append((q[x:x+m],t[u:u+m]))
 # Exact identical uninterrupted fragment >=25 aa, useful for domain-truncated templates.
 longest=0
 for s1,s2 in blocks:
  run=0
  for aa,bb in zip(s1,s2):
   run=run+1 if aa==bb else 0;longest=max(longest,run)
 return {'identity':matches/aligned if aligned else 0.,'query_cov':aligned/len(q),'ref_cov':aligned/len(t),'match_len':longest,'aligned':aligned,'identical':matches,'exact_fragment':int(longest>=25)}

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--export-dir',required=True)
 ap.add_argument('--queries',required=True)
 ap.add_argument('--out',required=True)
 ap.add_argument('--report-top',type=int,default=10)
 ap.add_argument('--extra-antigens',default=None,help='Optional verified OAS/Thera explicitly labeled antigen sequences from 08')
 args=ap.parse_args()
 inp=Path(args.export_dir);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 prov=json.loads((inp/'graph_antigen_export_audit.json').read_text())
 if prov.get('status')!='COMPLETE_GRAPH_EXPORT':
  print('ERROR: graph export incomplete, refuse to issue antigen-novelty clearance.',file=sys.stderr)
  return 2
 sequences={};db_files={}
 for sp,exp in EXPECTED.items():
  p=inp/f'antigen_{sp}.csv';db_files[sp]={'file':str(p),'sha256':sha(p)}
  df=pd.read_csv(p,dtype={'sample_id':str,'chain_id':str,'antigen_seq':str})
  if any(z not in df.columns for z in ['sample_id','chain_id','antigen_seq']):raise ValueError(f'{p} has wrong columns')
  if df.sample_id.nunique()!=exp:
   raise RuntimeError(f'{sp}: expected {exp} source samples, got {df.sample_id.nunique()} distinct sample IDs. Cannot claim nonoverlap.')
  if df[['sample_id','chain_id']].duplicated().any():raise RuntimeError(f'{sp}: repeated sample_id+chain_id keys')
  if df.antigen_seq.isna().any():raise RuntimeError(f'{sp}: missing antigen sequences')
  bad=df[~df.antigen_seq.apply(lambda s:len(s)>=2 and set(s.upper())<=AA)]
  if len(bad):raise RuntimeError(f'{sp}: {len(bad)} invalid antigen sequence rows')
  sequences[sp]=df
 if args.extra_antigens:
  additional=pd.read_csv(args.extra_antigens,dtype=str)
  required={'source','split','sample_id','chain_id','antigen_seq'}
  if not required<=set(additional.columns):raise ValueError('Missing required extra-antigen fields')
  for (source,split),group in additional.groupby(['source','split']):
   sp=f'{source}_{split}'
   if any(not s or len(s)<30 or not set(s)<=AA for s in group.antigen_seq):
    raise ValueError('Invalid additional antigen sequence in '+sp)
   sequences[sp]=group.rename(columns={'antigen_seq':'antigen_seq'})
 queries=list(SeqIO.parse(args.queries,'fasta'))
 if len(queries)<1:raise RuntimeError('At least one candidate external antigen FASTA entry required')
 al=PairwiseAligner(mode='local',match_score=2,mismatch_score=-1,open_gap_score=-10,extend_gap_score=-0.5)
 records=[];summary=[]
 for rec in queries:
  q=str(rec.seq).upper().replace('-','');qid=rec.id.split('|')[0].upper()
  if len(q)<30 or not set(q)<=AA:raise RuntimeError(f'{rec.id}: invalid antigen sequence')
  potential=[];splitbest={}
  for sp,df in sequences.items():
   dedup={}
   for r in df.itertuples(index=False):
    dedup.setdefault(r.antigen_seq,[]).append((r.sample_id,r.chain_id))
   rowlist=[]
   for ant,aliases in dedup.items():
    z=pair_score(q,ant,al)
    z.update({'pdb_id':qid,'external_description':rec.description,'split':sp,'matched_sample_id':aliases[0][0],
              'matched_chain_id':aliases[0][1],'n_aliases':len(aliases),'reference_antigen_len':len(ant), 'query_len':len(q)})
    # Screening controls are fixed BEFORE examining results. Favor query coverage and matches.
    z['score_for_ranking']=round(z['identity']*z['query_cov'],5)
    z['same_antigen']=int(z['identity']>=0.95 and z['query_cov']>=0.8)
    z['homology_review']=int((z['identity']>=0.35 and z['query_cov']>=0.65) or z['exact_fragment'])
    rowlist.append(z)
   rowlist.sort(key=lambda d:(d['same_antigen'],d['homology_review'],d['score_for_ranking'],d['match_len']),reverse=True)
   potential.extend(rowlist[:args.report_top])
   best=rowlist[0]
   splitbest[sp]={'best_sample_id':best['matched_sample_id'],'best_antigen_chain':best['matched_chain_id'],
                 'identity':best['identity'],'query_coverage':best['query_cov'], 'ref_coverage':best['ref_cov'], 'longest_exact_run_aa':best['match_len'],
                 'any_same_antigen':any(x['same_antigen'] for x in rowlist),
                 'any_homology_review':any(x['homology_review'] for x in rowlist)}
  records+=potential
  if any(x['any_same_antigen'] for x in splitbest.values()):status='REJECT_SAME_OR_NEAR_IDENTICAL_ANTIGEN'
  elif any(x['any_homology_review'] for x in splitbest.values()):status='REVIEW_ANTIGEN_HOMOLOGY_OR_MATCHED_DOMAIN'
  else:status='PASS_SEQUENCE_SCREEN_ONLY'
  summary.append({'pdb_id':qid,'antigen_description':rec.description, 'query_len':len(q), 'status':status,
                  **{f'{sp}_{key}':val for sp,vals in splitbest.items() for key,val in vals.items()}})
  print(qid,status,'train nearest',splitbest['train']['best_sample_id'],round(splitbest['train']['identity'],3),round(splitbest['train']['query_coverage'],3))
 pd.DataFrame(summary).to_csv(out/'external_target_decisions.csv',index=False)
 pd.DataFrame(records).to_csv(out/'nearest_antigen_hits.csv',index=False)
 passed=[r['pdb_id'] for r in summary if r['status']=='PASS_SEQUENCE_SCREEN_ONLY']
 final={'selected_first_three_sequence_screen_only':passed[:3] if len(passed)>=3 else [],
        'all_screened':len(queries),'status':'THREE_SEQUENCE_CANDIDATES_AVAILABLE' if len(passed)>=3 else 'FEWER_THAN_THREE_SEQUENCE_SCREEN_PASSES',
        'warnings':['Sequence screen does not prove antigen-family, fold, or epitope independence.','Need verify external PDB experimental chains and antibody sequence overlap.','No binding-affinity or ASGBIE result is implied.'],
        'queries_file':str(args.queries),'queries_sha256':sha(args.queries),'source_export_audit':str(inp/'graph_antigen_export_audit.json'),
        'source_files':db_files,'extra_antigens':args.extra_antigens,'decision_thresholds':{'same_antigen_identity':0.95,'same_antigen_query_coverage':0.8,'homology_review_identity':0.35,'homology_review_query_coverage':0.65,'exact_identical_run_aa':25}}
 (out/'external_target_screen_provenance.json').write_text(json.dumps(final,indent=2,ensure_ascii=False))
 print('DONE',out,'sequence screening only; external target family check remains')
 return 0 if len(passed)>=3 else 3

if __name__=='__main__':sys.exit(main())
