#!/usr/bin/env python3
"""Read-only manuscript Fig. 5 / Fig. 6 update (formerly Fig. 4 / Fig. 5).
No model inference. Reuse reported cluster bootstrap CIs; audit means against raw data.
"""
import argparse, hashlib, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib import font_manager
from matplotlib.patches import Rectangle

N,C,M,MC=893,493,566,284
METRICS4=['cdr_ca_fnat','cdr_ca_contact_f1']
CONTRASTS4=['node_pair_minus_node_only','full_minus_node_pair','full_minus_recycle1']
MODES4={'full':('Full source','#0072B2','o'),'node_only':('Node-only source','#B65C94','s'),'pooled':('Pooled','#222222','D')}
MODES5={'generated':('Generated sequence','#16698A','o'),'fixed_sequence':('Fixed sequence','#A24C23','s')}
VARIANTS={'full':('Full','#0072B2','o'),'no_oas':('No OAS','#B65C94','P'),'node_only':('Node only','#008667','D'),'node_pair':('Node + pair','#B37400','^'),'recycle1':('Recycle = 1','#545760','s'),'no_interface':('No interface','#CA5200','v'),'no_pairdist':('No pair distance','#399BC2','X')}
SCOPES={'strict893':(N,C),'strict_decoy_eligible':(M,MC)}
NATIVE='native_epi_recall_ca'; INTENDED='intended_epi_recall_ca'
COLS=['mean','ci95_low','ci95_high','n_targets','n_pdb_clusters']

def need(ok,msg):
    if not ok: raise ValueError(msg)
def read(p,cols=()):
    d=pd.read_csv(p,dtype={'sample_id':str,'pdb_id':str,'_sid':str,'_uid':str},low_memory=False)
    need(set(cols)<=set(d),f'{p}: missing {set(cols)-set(d)}')
    return d

def close(a,b,msg):
    need(np.isclose(float(a),float(b),rtol=0,atol=1.1e-6),f'{msg}: {a} != {b}')

def interval_check(d,n,c,lo,hi,label):
    a=d[COLS].apply(pd.to_numeric,errors='raise')
    need(np.isfinite(a.to_numpy()).all(),f'{label}: nonfinite statistics')
    need(a.n_targets.eq(n).all() and a.n_pdb_clusters.eq(c).all(),f'{label}: incorrect cohort')
    need((a.ci95_low<=a.ci95_high).all(),f'{label}: reversed CI')
    need(((a[['mean','ci95_low','ci95_high']]>=lo-1e-9)&(a[['mean','ci95_low','ci95_high']]<=hi+1e-9)).all().all(),f'{label}: outside allowed bounds')

def keys(d,cols,expected,label):
    need(not d.duplicated(cols).any() and set(map(tuple,d[cols].to_numpy()))==set(expected),f'{label}: missing/duplicate/unexpected statistic rows')

def cohort(d,label,n=N,c=C):
    p=d[['sample_id','pdb_id']].drop_duplicates()
    need(not p.isna().any().any() and len(p)==p.sample_id.nunique()==n and p.pdb_id.nunique()==c,f'{label}: cohort mapping mismatch')
    return dict(zip(p.sample_id,p.pdb_id))

def read4(base):
    sp=base/'strict893_PDBcluster_statistics.csv'; vp=base/'strict893_target_values.csv'; rp=base/'Table_E4_candidate_CA_scores.csv'
    k=['mode','type','contrast','metric']
    s=read(sp,k+COLS); v=read(vp,k+['sample_id','pdb_id','value']); d=read(rp,['_sid','_uid','_source','_model']+METRICS4)
    expected=[(m,'paired',a,b) for m in MODES4 for a in CONTRASTS4 for b in METRICS4]
    keys(s,k,expected,'E4 statistics'); interval_check(s,N,C,-1,1,'E4')
    cm=cohort(v,'E4 target values'); ids=set(cm)
    need(len(v)==18*N and not v.duplicated(k+['sample_id']).any(),'E4 target values incomplete')
    need(len(d)==35720 and set(d._sid)==ids and d._uid.nunique()==8930,'E4 raw size/cohort mismatch')
    need(not d.duplicated(['_uid','_model']).any() and d.groupby('_uid').size().eq(4).all(),'E4 UID pairing mismatch')
    need(d.groupby('_uid')._sid.nunique().eq(1).all() and d.groupby('_uid')._source.nunique().eq(1).all(),'E4 UID identity mismatch')
    need(set(d._source)=={'full','node_only'} and set(d._model)=={'full','node_pair','node_only','recycle1'},'E4 unexpected source/model')
    g=d.groupby(['_sid','_source','_model']).size()
    need(len(g)==N*8 and g.eq(5).all(),'E4 source/model candidate budgets')
    need(np.isfinite(d[METRICS4].to_numpy()).all() and d[METRICS4].ge(0).all().all() and d[METRICS4].le(1).all().all(),'E4 invalid score')
    for metric in METRICS4:
        w=d.groupby(['_sid','_source','_model'])[metric].mean().unstack()
        for con in CONTRASTS4:
            a,b=con.split('_minus_'); x=w[a]-w[b]
            for mode in MODES4:
                y=x.groupby(level='_sid').mean() if mode=='pooled' else x.xs(mode,level='_source')
                z=v[(v.metric==metric)&(v.contrast==con)&(v['mode']==mode)]
                need(set(z.sample_id)==ids and len(z)==N,'E4 incomplete target contrast')
                need(np.allclose(y.sort_index(),z.set_index('sample_id').value.sort_index(),atol=1.1e-6,rtol=0),'E4 target values disagree with raw')
                r=s[(s.metric==metric)&(s.contrast==con)&(s['mode']==mode)].iloc[0]
                close(y.mean(),r['mean'],f'E4 {metric}/{con}/{mode}')
    print('[PASS] E4 893 / 493 / 8930 UIDs / 35720 raw / 18 estimates')
    s['panel']=s.metric.map(dict(zip(METRICS4,['a','b']))); s['source_file']=str(sp)
    return s,cm,[sp,vp,rp]

def read5(base,expected_cm,e3):
    sp=base/'report/Table_E2_PDBcluster_statistics.csv'; rp=base/'report/Table_E2_candidate_epitope_intervention.csv'; ep=base/'audit/eligibility.csv'; jp=base/'report/PASS.json'
    j=json.loads(jp.read_text()); need(all(j.get(k)==v for k,v in {'n_targets':N,'n_pdb_clusters':C,'decoy_eligible_targets':M,'decoy_eligible_clusters':MC,'candidate_rows':23520}.items()),'E2 PASS cohort mismatch')
    cutoff=j['protocol']['settings']['contact_cutoff']; need(cutoff==8.0,'E2 contact cutoff changed')
    e=read(ep,['sample_id','pdb_id','eligible']); cm=cohort(e,'E2 eligibility'); need(cm==expected_cm,'E2/E4 target-PDB mapping mismatch'); need(len(e)==N and e.eligible.isin([0,1]).all(),'E2 bad eligibility')
    eligible=set(e.loc[e.eligible.eq(1),'sample_id']); need(len(eligible)==M and len({cm[i] for i in eligible})==MC,'E2 decoy cohort mismatch')
    k=['scope','mode','type','contrast','metric']; s=read(sp,k+COLS)
    d=read(rp,['sample_id','pdb_id','mode','condition','candidate_index','design_seq',NATIVE,INTENDED])
    need(len(d)==23520 and cohort(d,'E2 raw')==cm,'E2 raw mismatch')
    need(not d.duplicated(['sample_id','mode','condition','candidate_index']).any(),'E2 duplicate candidates')
    need(set(d['mode'])==set(MODES5) and set(d.condition)=={'true','none','decoy'},'E2 mode/condition mismatch')
    need(np.isfinite(d[NATIVE]).all() and d[NATIVE].between(0,1).all(),'E2 invalid native recall')
    dec=d[d.condition.eq('decoy')]; need(np.isfinite(dec[INTENDED]).all() and dec[INTENDED].between(0,1).all(),'E2 invalid intended recall')
    fixed=d[d['mode'].eq('fixed_sequence')]; need(fixed.groupby(['sample_id','candidate_index']).design_seq.nunique().eq(1).all(),'E2 fixed sequences mismatch')
    expected=[]; rows=[]
    for scope,(n,c) in SCOPES.items():
        ids=set(cm) if scope=='strict893' else eligible
        conds=['true','none'] if scope=='strict893' else ['true','decoy','none']
        for mode in MODES5:
            z=d[d['mode'].eq(mode)]
            for cond in conds:
                raw=z[z.condition.eq(cond)]
                target_ids=eligible if cond=='decoy' else set(cm)
                need(set(raw.sample_id)==target_ids and raw.groupby('sample_id').size().eq(5).all(),'E2 wrong condition budget')
            w=z[z.sample_id.isin(ids)&z.condition.isin(conds)].groupby(['sample_id','condition'])[NATIVE].mean().unstack()
            need(len(w)==n and np.isfinite(w.to_numpy()).all(),'E2 missing paired targets')
            for typ,con,metric,x in [('absolute',c0,NATIVE,w[c0]) for c0 in conds]+[('paired','true_minus_'+c0,NATIVE,w['true']-w[c0]) for c0 in conds if c0!='true']+([('absolute','decoy',INTENDED,dec[dec['mode'].eq(mode)].groupby('sample_id')[INTENDED].mean())] if scope!='strict893' else []):
                key=(scope,mode,typ,con,metric); expected.append(key)
                q=s.copy()
                for col,val in zip(k,key): q=q[q[col]==val]
                need(len(q)==1,f'E2 missing/duplicate {key}'); interval_check(q,n,c,-1 if typ=='paired' else 0,1,'E2 '+str(key)); close(x.mean(),q.iloc[0]['mean'],'E2 '+str(key))
                row=q.iloc[0].to_dict(); row['panel']='c' if metric==INTENDED else ('a' if typ=='absolute' else 'b'); row['source_file']=str(sp); rows.append(row)
    keys(s,k,expected,'E2 statistics')
    e3s=read(e3,['metric','variant']+COLS); e3s=e3s[e3s.metric.isin(['diversity_hamming','contact_f1_mean'])].copy()
    keys(e3s,['metric','variant'],[(m,v) for m in ['diversity_hamming','contact_f1_mean'] for v in VARIANTS],'E3 panel d'); interval_check(e3s,N,C,0,1,'E3 panel d')
    for variant in VARIANTS:
        a=e3s[(e3s.variant==variant)&(e3s.metric=='diversity_hamming')].iloc[0]; b=e3s[(e3s.variant==variant)&(e3s.metric=='contact_f1_mean')].iloc[0]
        row=b.to_dict(); row.update(panel='d',x_metric=a.metric,x=a['mean'],x_ci_low=a.ci95_low,x_ci_high=a.ci95_high,source_file=str(e3)); rows.append(row)
    print('[PASS] E2 893 / 493, decoy 566 / 284, 23520 rows; E3 original 7 variants; E2/E4 identical cohort')
    return pd.DataFrame(rows),[sp,rp,ep,jp,e3]

def style(requested_font='Arial'):
    try:
        font_manager.findfont(requested_font, fallback_to_default=False)
        font=requested_font
    except ValueError:
        font='DejaVu Sans'
        print(f'[WARN] {requested_font} unavailable; using {font}')
    plt.rcParams.update({'font.family':font,'font.size':8,'axes.labelsize':8,
        'axes.titlesize':9,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
        'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.65,'axes.axisbelow':True,'pdf.fonttype':42,
        'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
        'figure.facecolor':'white','xtick.major.width':.65,'ytick.major.width':.65,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'savefig.transparent':False})
    return font

def panel(ax,tag,title,x):
    ax.set_title(f'{tag.upper()}   {title}',loc='left',fontweight='bold',pad=8); ax.set_xlabel(x,fontweight='bold'); ax.grid(axis='x',lw=.5,color='#e5e7eb'); ax.xaxis.set_major_locator(MaxNLocator(nbins=5)); ax.tick_params(axis='y',length=0)
def ticks(ax,labels):
    ax.set_yticks(range(len(labels)),labels); ax.set_ylim(len(labels)-.55,-.55)
def point(ax,r,y,col,marker,hollow=False):
    ax.hlines(y,r.ci95_low,r.ci95_high,color=col,lw=1.1); ax.vlines([r.ci95_low,r.ci95_high],y-.045,y+.045,color=col,lw=.8); ax.plot(r.mean,y,marker=marker,linestyle='none',ms=4.8,mfc='white' if hollow else col,mec=col,mew=.9,zorder=4)
def handles(modes):
    return [Line2D([],[],label=lab,marker=mark,linestyle='none',mec=col,mfc='white' if m=='fixed_sequence' or (modes is VARIANTS and m=='full') else col,ms=5) for m,(lab,col,mark) in modes.items()]
def fig4(s):
    fig,axes=plt.subplots(1,2,figsize=(178/25.4,79/25.4)); fig.subplots_adjust(left=.205,right=.98,bottom=.19,top=.80,wspace=.19)
    labels=['Node + pair −\nNode only','Full − Node + pair','Full − Recycle = 1']
    lo=min(-.05,s.ci95_low.min()-.035); hi=max(.05,s.ci95_high.max()+.035)
    for ax,tag,metric,xlabel in zip(axes,['a','b'],METRICS4,['Δ Fnat (Cα)','Δ Contact F1 (Cα)']):
        panel(ax,tag,'',xlabel); ticks(ax,labels); ax.axvline(0,color='#666',lw=.8,ls='--'); ax.set_xlim(lo,hi)
        for r in s[s.metric.eq(metric)].itertuples(index=False):
            _,col,m=MODES4[r.mode]; point(ax,r,CONTRASTS4.index(r.contrast)+{'full':-.22,'node_only':0,'pooled':.22}[r.mode],col,m)
    axes[1].tick_params(labelleft=False); fig.legend(handles=handles(MODES4),loc='upper center',bbox_to_anchor=(.57,.99),ncol=3,frameon=False)
    return fig

ZOOM_VARIANTS=('full','no_oas','node_pair','no_interface','no_pairdist')

def draw_e3(ax, data, ms=4.8, lw=.85):
    for r in data.itertuples(index=False):
        _,col,marker=VARIANTS[r.variant]
        ax.hlines(r.mean,r.x_ci_low,r.x_ci_high,color=col,lw=lw,zorder=3)
        ax.vlines(r.x,r.ci95_low,r.ci95_high,color=col,lw=lw,zorder=3)
        ax.plot(r.x,r.mean,marker=marker,ls='none',ms=ms,
                mfc='white' if r.variant=='full' else col,mec=col,mew=.85,zorder=4)

def limits_with_padding(q, mean, low, high, fraction=.12, minimum=.001):
    lo=float(q[[mean,low]].min().min()); hi=float(q[[mean,high]].max().max())
    pad=max((hi-lo)*fraction,minimum)
    return max(0.,lo-pad),min(1.,hi+pad)

def add_e3_inset(ax, q):
    """Zoom exactly the five named variants, not a rank-selected subset."""
    z=q[q.variant.isin(ZOOM_VARIANTS)].copy()
    need(len(z)==5 and set(z.variant)==set(ZOOM_VARIANTS),'E3 zoom variant mismatch')
    xlim=limits_with_padding(z,'x','x_ci_low','x_ci_high')
    ylim=limits_with_padding(z,'mean','ci95_low','ci95_high')
    # Indicate the exact region in the main plot; no connector obscures data.
    ax.add_patch(Rectangle((xlim[0],ylim[0]),xlim[1]-xlim[0],ylim[1]-ylim[0],
                 fill=False,edgecolor='#686868',linestyle=':',linewidth=.8,zorder=2))
    inset=ax.inset_axes([.17,.17,.52,.49],zorder=6)
    inset.set_facecolor('white')
    draw_e3(inset,z,ms=4.3,lw=.8)
    inset.set_xlim(*xlim); inset.set_ylim(*ylim)
    for spine in inset.spines.values():
        spine.set_visible(True); spine.set_color('#686868'); spine.set_linewidth(.6)
    inset.grid(False)
    inset.xaxis.set_major_locator(MaxNLocator(nbins=3,prune='both'))
    inset.yaxis.set_major_locator(MaxNLocator(nbins=3,prune='both'))
    inset.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    inset.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    inset.tick_params(axis='both',labelsize=7,length=2,pad=1.5,width=.6)
    return {'variants':list(ZOOM_VARIANTS),'xlim':list(xlim),'ylim':list(ylim)}

def fig5(s):
    fig,axes=plt.subplots(2,2,figsize=(178/25.4,151/25.4)); fig.subplots_adjust(left=.15,right=.975,bottom=.21,top=.86,wspace=.65,hspace=.62); a,b,c,d=axes.flat
    specs=[(a,'a','Native epitope recall','Native epitope recall', [('strict893','true','True (893)'),('strict893','none','None (893)'),('strict_decoy_eligible','true','True (566)'),('strict_decoy_eligible','decoy','Decoy (566)'),('strict_decoy_eligible','none','None (566)')]),(b,'b','Paired recall changes','Δ native epitope recall',[('strict893','true_minus_none','True − none (893)'),('strict_decoy_eligible','true_minus_none','True − none (566)'),('strict_decoy_eligible','true_minus_decoy','True − decoy (566)')])]
    for ax,tag,title,xlabel,items in specs:
        panel(ax,tag,title,xlabel); ticks(ax,[t[2] for t in items]); q=s[s.panel.eq(tag)]
        for j,(scope,con,_) in enumerate(items):
            for r in q[q.scope.eq(scope)&q.contrast.eq(con)].itertuples(index=False):
                _,col,m=MODES5[r.mode]; point(ax,r,j+(-.14 if r.mode=='generated' else .14),col,m,r.mode=='fixed_sequence')
        ax.axhline(1.5 if tag=='a' else .5,lw=.6,color='#c7c7c7')
        ax.set_xlim(min(0,q.ci95_low.min()*1.12),max(.01,q.ci95_high.max()*1.10))
        if tag=='b': ax.axvline(0,color='#666',ls='--',lw=.8)
    fig.legend(handles=handles(MODES5),loc='upper center',bbox_to_anchor=(.55,.98),ncol=2,frameon=False)
    panel(c,'c','Decoy-site recall (n = 566)','Decoy epitope recall (%)'); ticks(c,['Generated','Fixed sequence'])
    q=s[s.panel.eq('c')].copy(); q[['mean','ci95_low','ci95_high']]*=100
    for r in q.itertuples(index=False):
        _,col,m=MODES5[r.mode]; point(c,r,list(MODES5).index(r.mode),col,m,r.mode=='fixed_sequence')
    c.set_xlim(0,max(.01,q.ci95_high.max()*1.15))
    panel(d,'d','Diversity vs. Contact F1','CDR sequence diversity')
    d.set_ylabel('Contact F1 (Level B)',fontweight='bold'); d.tick_params(axis='y',length=3)
    q=s[s.panel.eq('d')].copy()
    draw_e3(d,q)
    d.set_xlim(*limits_with_padding(q,'x','x_ci_low','x_ci_high',.08,.005))
    d.set_ylim(*limits_with_padding(q,'mean','ci95_low','ci95_high',.08,.005))
    fig._e3_zoom=add_e3_inset(d,q)
    fig.legend(handles=handles(VARIANTS),loc='lower center',bbox_to_anchor=(.55,.012),ncol=4,frameon=False,columnspacing=.9,handletextpad=.35)
    return fig

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('/data/lis/xabgen_v2')); p.add_argument('--e4',type=Path); p.add_argument('--e2',type=Path); p.add_argument('--e3-stats',type=Path); p.add_argument('--out',type=Path); p.add_argument('--formats',default='pdf,svg,eps,png,tiff'); p.add_argument('--dpi',type=int,default=1200,help='TIFF dpi'); p.add_argument('--font',default='Arial'); a=p.parse_args()
    root=a.root; e4=a.e4 or root/'outputs/ablation_strict893/E2_E4_v12/e4_complete'; e2=a.e2 or root/'outputs/ablation_strict893/E2_v3'; e3=a.e3_stats or root/'outputs/abweave_nmi_ablation_v1/_manuscript_mechanisms_v1/E3_quality_diversity/Table_E3_variant_PDBcluster_CI.csv'; out=a.out or root/'outputs/bioinformatics_revision/figures_ablation_fig5_fig6_v1'
    formats=list(dict.fromkeys(a.formats.split(','))); need(set(formats)<={'pdf','svg','eps','png','tiff'} and a.dpi>0,'bad formats/dpi'); need(not out.exists(),'Output already exists: choose a new --out (old results protected)')
    s4,cm,p4=read4(e4); s5,p5=read5(e2,cm,e3); font=style(a.font); out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fig45_',dir=out.parent) as tmp:
        work=Path(tmp)/'result'; work.mkdir()
        cap4='Fig. 5 | Fixed-sequence architecture comparisons. A, Paired differences in Cα Fnat. B, Paired differences in Cα contact F1. Across 893 complexes (493 PDB clusters), ten fixed candidate records per target (five from Full and five from Node-only) were evaluated using four checkpoints, giving 35,720 structure scores. Contacts use an 8 Å Cα cutoff. Points indicate target-equal mean paired differences, separately by sequence source and pooled; error bars indicate 95% PDB-cluster bootstrap confidence intervals (5,000 replicates).'
        cap5='Fig. 6 | Epitope-conditioning sensitivity and sequence–structure trade-offs. A, Native epitope recall for the full cohort (893 complexes, 493 PDB clusters; true and no cue) and matched-decoy-eligible subset (566 complexes, 284 PDB clusters; true, decoy and no cue). B, Target-paired recall differences within each indicated cohort. C, Intended decoy-site recall in the eligible subset. Generated and fixed-sequence modes each use five candidates per target and condition; fixed-sequence arms share candidate identities. Contacts use an 8 Å Cα cutoff. D, Original E3 operating points for seven configurations across 893 complexes, using the original E3 diversity and contact F1 definitions (not the E2 Cα recall metric). Points and intervals show target-equal means and reported 95% PDB-cluster bootstrap confidence intervals. The inset magnifies Full, No OAS, Node + pair, No interface and No pair distance using the same point estimates and confidence intervals.'
        for name,s,draw,cap in [('Fig5_fixed_sequence_CA_paired_strict893',s4,fig4,cap4),('Fig6_epitope_conditioning_and_diversity_strict893',s5,fig5,cap5)]:
            fig=draw(s)
            if hasattr(fig,'_e3_zoom'): zoom=fig._e3_zoom
            for fmt in formats:
                kw={'pil_kwargs':{'compression':'tiff_lzw'}} if fmt=='tiff' else {}; fig.savefig(work/f'{name}.{"tif" if fmt=="tiff" else fmt}',dpi=300 if fmt=='png' else a.dpi,**kw)
            plt.close(fig); s.to_csv(work/f'{name}_source_data.csv',index=False,float_format='%.12g'); (work/f'{name}_legend.txt').write_text(cap+'\n',encoding='utf-8')
        (work/'PASS.json').write_text(json.dumps({'e4_targets':N,'e4_clusters':C,'e2_targets':N,'e2_clusters':C,'decoy_targets':M,'decoy_clusters':MC,'inputs':{str(x):sha(x) for x in p4+p5},'script_sha256':sha(Path(__file__)),'ci_policy':'reuse reported CI, validate means and cohort against raw','figure_width_mm':178,'figure_heights_mm':[79,151],'font':font,'dpi_tiff':a.dpi,'dpi_png':300,'e3_inset':zoom},indent=2)+'\n')
        need(not out.exists(),'Output created concurrently; stop'); work.rename(out)
    print('[PASS] Wrote',out)
if __name__=='__main__': main()
