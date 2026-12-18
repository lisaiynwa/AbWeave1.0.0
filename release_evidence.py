#!/usr/bin/env python3
"""Targeted, read-only historical provenance checks. Never regenerates paper data."""
import argparse,csv,hashlib,json,os,re
from pathlib import Path
import pandas as pd
import numpy as np

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(x,m):
    if not x:raise RuntimeError(m)
def write(p,data):p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--levelc-table',type=Path,action='append',default=[]);a=p.parse_args();root=a.root.resolve();stage=a.stage.resolve();arc=stage/'archive';out=a.out.resolve();need(not out.is_relative_to(root) and not out.is_relative_to(stage),'Output must be outside frozen trees');out.mkdir(parents=True,exist_ok=False)
    base=arc/'outputs/abweave_nmi_ablation_v1';target=pd.read_csv(base/'_paper_figures_transfer_v51/Table_A_B_C_target_variant_means.csv');b=pd.read_csv(base/'_dev_joint_inputs_v50/strict893_v491_struct.csv');keys=['sample_id','variant','design_id'];need(len(b)==62510 and not b.duplicated(keys).any(),'Frozen B keys');need(len(target)==6251 and not target.duplicated(keys[:2]).any(),'Frozen target groups');metrics=['fnat','contact_f1','contact_precision','clash_atom_pairs_lt2A','candidate_contact_pairs','native_epitope_f1','buried_sasa_A2']
    found=[];logs=[];candidates=[]
    abl=root/'outputs/abweave_nmi_ablation_v1'
    dirs=[d for d in abl.iterdir() if d.is_dir() and re.search(r'native.full|allatom|openmm|_abc_|v49|v51|_dev_joint|_paper_figures|_original_scoring',d.name,re.I)]
    for d in dirs:
        for parent,sub,files in os.walk(d):
            sub[:]=[x for x in sub if x not in {'__pycache__','raw_pdb','stage1_openmm','stage2_openmm','openmm_tmp','pdbs','backbone_shards','epoch_checkpoints'}]
            for name in files:
                f=Path(parent)/name
                if not f.is_file() or not f.resolve().is_relative_to(root):continue
                if re.search(r'\.(csv|csv\.gz)$',name,re.I) and re.search(r'candidate|openmm|nativefull|level.?[bc]|manifest|struct|interaction|summary|metric',name,re.I):
                    try:cols=list(pd.read_csv(f,nrows=0).columns)
                    except Exception as e:found.append({'path':str(f.relative_to(root)),'error':str(e)});continue
                    ok=set(keys+[l+'_'+m for m in metrics for l in ('B','C')])<=set(cols);found.append({'path':str(f.relative_to(root)),'bytes':f.stat().st_size,'exact_BC_schema':ok,'columns':'|'.join(cols)});
                    if ok:candidates.append(f)
                elif re.search(r'\.(json|log|sh|txt|yaml|yml)$',name,re.I) and re.search(r'config|command|run|openmm|summary|provenance',name,re.I):logs.append({'path':str(f.relative_to(root)),'bytes':f.stat().st_size})
    pd.DataFrame(found).to_csv(out/'levelc_candidate_inventory.csv',index=False);pd.DataFrame(logs).to_csv(out/'levelc_protocol_inventory.csv',index=False)
    validations=[]
    for f in dict.fromkeys([*a.levelc_table,*candidates]):
        try:
            q=pd.read_csv(f,low_memory=False);need(set(keys+[l+'_'+m for m in metrics for l in ('B','C')])<=set(q),'Exact schema missing; inspect column definitions, do not infer aliases');need(len(q)==62510 and not q.duplicated(keys).any(),'Expected exact 62510 unique records');need(set(map(tuple,q[keys].values))==set(map(tuple,b[keys].values)),'Candidate identity mismatch');g=q.groupby(keys[:2])[[l+'_'+m for m in metrics for l in ('B','C')]].mean();t=target.set_index(keys[:2]).sort_index();g=g.sort_index();need(g.index.equals(t.index) and np.isfinite(q[g.columns].to_numpy(float)).all(),'Incomplete scores');err=float(np.max(np.abs(g.to_numpy()-t[g.columns].to_numpy())));need(err<=1.1e-6,'Frozen mean mismatch '+str(err));validations.append({'path':str(f),'status':'PASS_BC_CANDIDATE_SCORE_REPLAY','sha256':sha(f),'max_mean_error':err,'scope':'scores only; raw paired structures and historical OpenMM protocol still require verification'})
        except Exception as e:validations.append({'path':str(f),'status':'REVIEW','reason':str(e)})
    write(out/'levelc_validation.json',validations)
    # Exact selected checkpoint identity and source selection record. A matching checkpoint is not proof of historical run use.
    ck=pd.read_csv(stage/'review/checkpoint_manifest.csv',dtype=str);need(len(ck)==7 and ck.variant.is_unique,'Checkpoint manifest');weights=[];tokens={}
    for r in ck.itertuples():
        selected=root/r.source;arch=arc/r.archive_path;need(arch.is_file() and sha(arch)==r.sha256,'Archive checkpoint mismatch '+r.variant);selected_ok=selected.is_file() and sha(selected)==r.sha256
        rec=abl/r.variant/'seed_42/final_selected_checkpoint.txt';record=rec.read_text().strip() if rec.is_file() else '';resolved=(root/record).resolve() if record else None;record_ok=resolved==selected.resolve();weights.append({'variant':r.variant,'archive_sha256':r.sha256,'source_hash_match':selected_ok,'selection_record_match':record_ok,'source':r.source,'historical_run_use':'REVIEW'});tokens[r.variant]=(r.source,r.sha256)
    pd.DataFrame(weights).to_csv(out/'checkpoint_selection.csv',index=False)
    hit=[];runroots=[abl,root/'outputs/benchmark_A',root/'outputs/bioinformatics_revision/benchmarkB_three_models',root/'outputs/ablation_strict893']
    for d in runroots:
        if not d.is_dir():continue
        for parent,sub,files in os.walk(d):
            sub[:]=[x for x in sub if x not in {'__pycache__','raw_pdb','stage1_openmm','stage2_openmm','openmm_tmp','pdbs','backbone_shards','epoch_checkpoints','candidate_pool_unique','selected_by_sample','done','candidate_pool_preselected'}]
            for name in files:
                f=Path(parent)/name
                if f.suffix.lower() not in ('.json','.log','.txt','.yaml','.yml','.sh') or not re.search(r'config|run|command|manifest|summary|log|checkpoint',name,re.I) or f.stat().st_size>16*1024*1024:continue
                try:
                    for i,line in enumerate(f.open(errors='replace'),1):
                        for v,(rel,h) in tokens.items():
                            if rel in line or h in line:hit.append({'path':str(f.relative_to(root)),'line':i,'variant':v,'evidence':'sha256_string' if h in line else 'exact_selected_path','selection_only':name in ('final_selected_checkpoint.txt','selected_checkpoint.txt')})
                except (OSError,UnicodeError):continue
    pd.DataFrame(hit,columns=['path','line','variant','evidence','selection_only']).to_csv(out/'historical_checkpoint_mentions.csv',index=False)
    # Check frozen train/val/test counts; exact pair overlap only if explicit chain sequence columns exist.
    dev=arc/'dataset/processed/developability/v35_new_split_20260728';splits=[];pairs={};expected={'graph':{'train':3467,'val':399,'test':1001},'oas':{'train':80000,'val':10000,'test':10000},'thera':{'train':966,'val':121,'test':122}}
    for name,ex in expected.items():
        f=dev/name/f'{name}_dev4.csv';q=pd.read_csv(f,low_memory=False);splitcol='split' if 'split' in q else None;counts=q[splitcol].value_counts().to_dict() if splitcol else {};seqcols=next(((h,l) for h,l in [('heavy_seq','light_seq'),('native_heavy_seq','native_light_seq'),('vh_seq','vl_seq'),('VH','VL')] if {h,l}<=set(q)),None);splits.append({'dataset':name,'sha256':sha(f),'counts':counts,'expected':ex,'count_status':'PASS' if counts==ex else 'REVIEW','columns':list(q),'pair_columns':seqcols})
        if seqcols and splitcol:
            h,l=seqcols;x=q[[h,l,splitcol]].dropna().copy();x[h]=x[h].str.strip().str.upper();x[l]=x[l].str.strip().str.upper();x=x[x[h].str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+')&x[l].str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+')];pairs[name]={sp:set(zip(z[h],z[l])) for sp,z in x.groupby(splitcol)}
    overlaps=[]
    if 'graph' in pairs:
        for held in ['val','test']:
            for name,v in pairs.items():
                if 'train' in v and held in pairs['graph']:overlaps.append({'source':name,'heldout':held,'unique_train_pairs':len(v['train']),'unique_heldout_pairs':len(pairs['graph'][held]),'exact_pair_overlap':len(v['train']&pairs['graph'][held])})
    audits=[]
    for rel in ['dataset/oas_human_paired/audits/leakage_audit.json','dataset/oas_human_paired_strict_v2/audits/final_split_audit.json','dataset/sabdab2_protein_v1/audits/leakage_audit.json','dataset/therasabdab/component_split_direct_fv_v2/thera_split_audit.json']:
        f=arc/rel
        if f.is_file():audits.append({'path':rel,'sha256':sha(f),'report':json.loads(f.read_text())})
    write(out/'training_split_and_overlap.json',{'splits':splits,'exact_pair_overlap_checks':overlaps,'historical_audits':audits,'limitations':['Descriptor tables may not contain actual VH/VL sequences; missing columns are not a zero-overlap result.','Exact pair checks are not antigen-family or antibody homology audits.','Historical reports must be linked to final data partitions and actual training input hashes.']})
    write(out/'release_evidence_status.json',{'status':'REVIEW_REQUIRED','levelc_tables_verified':sum(r['status'].startswith('PASS') for r in validations),'historical_checkpoint_mentions':len(hit),'checkpoint_selection_checks':weights,'training_split_checks':splits,'remaining':['Confirm exact historical runtime commands and hashes; review mentions in context.','Recover paired B/C structures and OpenMM settings.','Verify final split sequences and antigen/antibody homology scope.']});print('[DONE] targeted historical evidence written',out)
if __name__=='__main__':main()
