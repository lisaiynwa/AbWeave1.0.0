#!/usr/bin/env python3
import argparse,csv,json,os
from pathlib import Path
A='outputs/benchmark_A'
A944='outputs/benchmark_A/results_common944'
ABL='outputs/abweave_nmi_ablation_v1'
BC='outputs/abweave_nmi_ablation_v1/_paper_figures_transfer_v51'
B='outputs/bioinformatics_revision/benchmarkB_three_models'
BN='outputs/bioinformatics_revision/benchmarkB_three_models/structural_evaluation_v3/native'
ROS='outputs/bioinformatics_revision/benchmarkB_three_models/rosetta_interface_v1'
RAW='outputs/bioinformatics_revision/benchmarkB_three_models/rosetta_interface_v1/rawqc_v1/full'
E4='outputs/ablation_strict893/E2_E4_v12/e4_complete'
E2='outputs/ablation_strict893/E2_v3/report'
J='outputs/abweave_nmi_ablation_v1/_literature_properties_893_v533'
MODELS={'DiffAb', 'AntiFold', 'ProteinMPNN-AbAg', 'AntiBMPNN', 'ProteinMPNN-Ab', 'AbWeave', 'dyMEAN'}
VARS={'node_only', 'no_interface', 'recycle1', 'no_oas', 'full', 'node_pair', 'no_pairdist'}
BMODELS=['AbWeave', 'DiffAb', 'dyMEAN']
KEY=['model', 'sample_id', 'candidate_index']
BEXPECTED={'fullref_ca8_fnat': [0.7447212292885279, 0.7227853375307134, 0.31219251071971765], 'fullref_ca8_precision': [0.6718978154083032, 0.6177561275975243, 0.1807235338765086], 'fullref_ca8_contact_f1': [0.6887051737014465, 0.649501436346595, 0.21194167447843104], 'irmsd_bb_A': [1.7146482373748217, 2.241669256572535, 6.578882403132013], 'ab_bb_rmsd_ag_aligned_A': [1.073415391847107, 1.3987854205779873, 22.635686070095247]}
REXPECTED={'sep_dG_separated': ([3788.059922842105, 4183.97392468421, 23019.20406009649], [9492, 9494, 9494]), 'rigid_dG_separated': ([2605.539101368421, 3376.3745558421056, 19849.770587283627], [9492, 9494, 9494]), 'predicted_peptide_breaks': ([1.4992631578947369, 0.3058947368421053, 0.7210526315789474], [9500, 9500, 9496]), 'bb_clash_ab_internal': ([18.234842105263155, 4.1775789473684215, 33.87042105263158], [9500, 9500, 9500]), 'bb_clash_cross': ([3.2464210526315798, 4.705684210526315, 30.207368421052635], [9500, 9500, 9500]), 'clash_atom_pairs_lt2A': ([10.81642105263158, 14.354842105263156, 87.66326315789475], [9500, 9500, 9496])}

def need(x,msg):
    if not x: raise RuntimeError(msg)

def js(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,p)

def csvout(p,rs,cols):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rs)
    os.replace(tmp,p)

def same(x,y,tol=1.1e-6):
    import numpy as np
    return bool(np.allclose(x,y,atol=tol,rtol=0,equal_nan=False))

def pdread(p,**kw):
    import pandas as pd
    return pd.read_csv(p,low_memory=False,**kw)

def read(p,cols=None):
    return pdread(p,usecols=cols) if cols else pdread(p)

def counts(d,ids,arms,arm,k,label):
    need(set(d.sample_id.astype(str))==set(ids),label+' target universe')
    need(set(d[arm])==set(arms),label+' arm universe')
    g=d.groupby(['sample_id',arm]).size();need(len(g)==len(ids)*len(arms) and g.eq(k).all(),label+' per-target budget')

def mapping(d,ids,n):
    q=d[['sample_id','pdb_id']].drop_duplicates();need(q.notna().all().all() and not q.sample_id.duplicated().any(),'ambiguous PDB mapping')
    q=q[q.sample_id.isin(ids)].copy();need(set(q.sample_id)==set(ids) and q.pdb_id.nunique()==n,f'Expected {len(ids)} targets / {n} PDB accessions')
    return q.sort_values('sample_id')

def replay(arc,out):
    """Re-aggregate archived score tables, not neural inference or structural rescoring."""
    import pandas as pd
    import numpy as np
    need(not out.exists(),'Use a new replay output directory');out.mkdir(parents=True)
    report=[];summaries=[]
    def ok(label):report.append(label);print('[PASS]',label,flush=True)
    def add(section,metric,arm,value,n_targets,n_candidates=None):
        summaries.append(dict(section=section,metric=metric,model_or_variant=arm,mean=float(value),n_targets=int(n_targets),n_candidates=n_candidates))
    ids=set(read(arc/A944/'common_targets_944.csv').sample_id)
    am=mapping(read(arc/A944/'sample_to_pdb_verified.csv'),ids,507);need(len(am)==944,'A cohort size')
    d=read(arc/A944/'candidate_metrics.csv.gz',KEY+['all_cdr_aar','all_cdr_seq']);counts(d,ids,MODELS,'model',100,'A');need(not d.duplicated(KEY).any(),'A draw identity')
    t=read(arc/A944/'target_metrics.csv').set_index(['model','sample_id']);g=d.groupby(['model','sample_id']);z=g.all_cdr_aar.mean();need(t.index.is_unique and set(z.index)==set(t.index) and same(z,t.loc[z.index,'mean_all_cdr_aar']),'A target mean')
    for arm in sorted(MODELS):
        add('Figure 2','mean_all_cdr_aar',arm,z.loc[arm].mean(),944,94400)
    ok('Figure 2: 660800 draws, 944/507, frozen mean AAR');del d,g,z,t
    b=read(arc/BN/'candidate_results.csv');bids=set(b.sample_id);need(len(bids)==950,'B targets');mapping(b,bids,511);counts(b,bids,BMODELS,'model',10,'B');need(not b.duplicated(['model','sample_id','candidate_id']).any() and b.status.eq('ok').all(),'B candidate identity/status')
    bt=b.groupby(['model','sample_id'])[list(BEXPECTED)].mean()
    for metric,vals in BEXPECTED.items():
        for arm,ref in zip(BMODELS,vals):
            value=bt.loc[arm,metric].mean();need(same(value,ref),'B mean '+metric+'/'+arm);add('Table 1',metric,arm,value,950,9500)
    ok('Table 1: all 15 structure means');del b,bt
    q=read(arc/RAW/'target_means.csv');q=q[q['subset']=='all']
    for metric,(vals,ns) in REXPECTED.items():
        for arm,ref,n in zip(BMODELS,vals,ns):
            z=q[(q.metric==metric)&(q.arm==arm)];need(len(z)==950 and z.sample_id.nunique()==950 and z['mean'].notna().all() and same(z['mean'].mean(),ref) and z['count'].sum()==n,'Raw QC '+metric+'/'+arm)
            add('Table 1' if metric in {'bb_clash_cross','clash_atom_pairs_lt2A'} else 'Table 2',metric,arm,z['mean'].mean(),950,int(n))
    ok('Tables 1/2: all 18 raw-QC means and valid counts')
    t=read(arc/BC/'Table_A_B_C_target_variant_means_with_pdb.csv');s=read(arc/BC/'Table_BC_absolute_and_openmm_effect.csv');eids=set(t.sample_id);need(len(eids)==893,'E1 targets');mapping(t,eids,493);counts(t,eids,VARS,'variant',1,'E1');need(len(s)==49 and not s.duplicated(['variant','metric']).any(),'E1 summary')
    for r in s.itertuples():
        z=t[t.variant==r.variant]
        for lev,ref in [('B',r.B_mean),('C',r.C_mean)]:
            v=z[lev+'_'+r.metric];need(v.notna().all() and same(v.mean(),ref),'E1 mean '+lev+'/'+r.metric+'/'+r.variant);add('Figure 4',lev+'_'+r.metric,r.variant,v.mean(),893)
    ok('Figure 4: 98 B/C means, 893/493')
    f=read(arc/E4/'Table_E4_candidate_CA_scores.csv');counts(f,eids,{'full','node_only','node_pair','recycle1'},'variant',10,'E4');mapping(f,eids,493);need(not f.duplicated(['sample_id','variant','seq_uid']).any(),'E4 sequence identity')
    sel=read(arc/E4/'Table_E4_fixed_sequence_selection.csv');need(len(sel)==8930 and not sel.duplicated(['sample_id','seq_uid']).any(),'E4 fixed sequence selection')
    jn=f[['sample_id','seq_uid','candidate_seq']].drop_duplicates().merge(sel[['sample_id','seq_uid','candidate_seq']],on=['sample_id','seq_uid'],validate='one_to_one',suffixes=('_candidate','_selected'))
    need(len(jn)==8930 and jn.candidate_seq_candidate.eq(jn.candidate_seq_selected).all(),'E4 fixed identities differ')
    ok('Figure 5: 35720 scores, 8930 fixed sequences and matching identities')
    e=read(arc/E2/'Table_E2_candidate_epitope_intervention.csv');need(len(e)==23520 and set(e.sample_id)==eids and not e.duplicated(['sample_id','condition','mode','candidate_index']).any(),'E2 candidate identity/count');mapping(e,eids,493)
    dec=read(arc/E2/'Table_E2_selected_decoy_patches.csv');exc=read(arc/E2/'Table_E2_excluded_or_ineligible_targets.csv');need(len(dec)==566 and len(exc)==327 and len(set(dec.sample_id))==566 and len(set(exc.sample_id))==327 and set(dec.sample_id).isdisjoint(exc.sample_id) and set(dec.sample_id)|set(exc.sample_id)==eids,'E2 decoy eligibility')
    ok('Figure 6: 23520 intervention scores and 566/327 eligibility split')
    j=read(arc/J/'Table_all_62510_candidates_with_missingness.csv');counts(j,eids,VARS,'variant',10,'Joint3');need(not j.duplicated(['sample_id','variant','design_id']).any(),'Joint3 identities')
    missing=read(arc/J/'Table_unscorable_candidate_diagnostics.csv');need(len(missing)==44 and not missing.duplicated(['sample_id','variant','design_id']).any(),'Joint3 missingness evidence')
    ok('Figure 7: 62510 occurrences and 44 unscorable diagnostics retained')
    csvout(out/'recomputed_means.csv',summaries,['section','metric','model_or_variant','mean','n_targets','n_candidates'])
    js(out/'replay_report.json',{'status':'PASS_SCORE_TABLE_CHECKS','checks':report,'limitations':['Not fresh structure scoring or neural inference.','Figure 2 property and nativeness statistics and bootstrap CIs are not recomputed by this script.','Figures 5–7 checks here validate recorded cohorts and identities, not all numerical contrasts or confidence intervals.','Figure 4 Level C candidate-level raw scores/structures are not reconstructed from target means.']})

if __name__=="__main__":
    p=argparse.ArgumentParser(description="Re-aggregate selected frozen AbWeave score tables")
    p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();arc=a.archive.resolve();out=a.out.resolve()
    need(not out.is_relative_to(arc),"Output must be outside archive")
    replay(arc,out)
