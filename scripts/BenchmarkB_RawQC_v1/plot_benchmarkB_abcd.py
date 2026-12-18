#!/usr/bin/env python3
"""Publication figure: AbWeave / DiffAb / dyMEAN, common950 Benchmark B.
Read frozen cluster_statistics.csv; no filtering, rescoring or CI recalculation.
Dependencies: numpy, pandas, matplotlib, Pillow.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, MaxNLocator, StrMethodFormatter

MODELS = ('AbWeave', 'DiffAb', 'dyMEAN')
COLORS = ('#0072B2', '#B05889', '#7559A5')
A = ('fullref_ca8_fnat','fullref_ca8_precision','fullref_ca8_contact_f1')
B = ('irmsd_bb_A','ab_bb_rmsd_ag_aligned_A')
C = ('bb_clash_cross','clash_atom_pairs_lt2A')
D = ('sep_dG_separated','rigid_dG_separated')
EXTRA = ('dg_per_100A2', 'sep_dSASA_int')
METRICS = A+B+C+D
COUNTS = {m:(9500,9500,9500) for m in A+B+(C[0],)}
COUNTS[C[1]] = (9500,9500,9496)
COUNTS.update({m:(9492,9494,9494) for m in D+('dg_per_100A2',)})
COUNTS['sep_dSASA_int'] = (9500,9500,9496)
CONTRASTS = MODELS+('AbWeave_minus_DiffAb','AbWeave_minus_dyMEAN')


def load_stats(path):
    x = pd.read_csv(path)
    required = {'subset','metric','contrast','mean','ci95_low','ci95_high','n_targets',
        'n_pdb_clusters','bootstrap_universe_clusters','valid_bootstrap_draws',
        'eligible_candidates_first','eligible_candidates_second'}
    if not required <= set(x):
        raise ValueError(f'Missing fields: {sorted(required-set(x))}')
    d=x.loc[x.subset.eq('all') & x.metric.isin(METRICS+EXTRA) & x.contrast.isin(CONTRASTS)].copy()
    # Require all plotted rows and paired differences; extras are included for audit.
    expected=pd.MultiIndex.from_product([METRICS+EXTRA,CONTRASTS],names=['metric','contrast'])
    if d.duplicated(['metric','contrast']).any() or set(zip(d.metric,d.contrast))!=set(expected):
        raise ValueError('Missing or duplicate metric/contrast rows. Use full RawQC cluster_statistics.csv.')
    for k,v in {'n_targets':950,'n_pdb_clusters':511,'bootstrap_universe_clusters':511,'valid_bootstrap_draws':5000}.items():
        if not pd.to_numeric(d[k],errors='raise').eq(v).all(): raise ValueError(f'{k} != {v}')
    for k in ['mean','ci95_low','ci95_high','eligible_candidates_first','eligible_candidates_second']:
        d[k]=pd.to_numeric(d[k],errors='raise')
    if not np.isfinite(d[['mean','ci95_low','ci95_high']].to_numpy()).all(): raise ValueError('Non-finite statistic')
    if not (d.ci95_low<=d.ci95_high).all(): raise ValueError('Reversed CI')
    d=d.set_index(['metric','contrast']).loc[expected].reset_index()
    for m in METRICS+EXTRA:
        r=d[d.metric.eq(m)].set_index('contrast')
        z=r.loc[list(MODELS)]
        if tuple(z.eligible_candidates_first)!=COUNTS[m]: raise ValueError(f'{m}: unexpected eligible counts')
        for idx,j in [('AbWeave_minus_DiffAb',1),('AbWeave_minus_dyMEAN',2)]:
            rr=r.loc[idx]
            if (rr.eligible_candidates_first,rr.eligible_candidates_second)!=(COUNTS[m][0],COUNTS[m][j]):
                raise ValueError(f'{m}/{idx}: unexpected paired counts')
            if not np.isclose(rr['mean'],z.iloc[0]['mean']-z.iloc[j]['mean'],rtol=1e-8,atol=1e-9):
                raise ValueError(f'{m}/{idx}: paired point estimate mismatch')
        if m in A and not ((z.ci95_low>=0)&(z.ci95_high<=1)).all(): raise ValueError(f'{m}: score out of range')
        if m in A+B+C and (z[['mean','ci95_low','ci95_high']]<0).any().any(): raise ValueError(f'{m}: negative statistic')
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stats',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--height-mm',type=float,default=128)
    p.add_argument('--font',default='Arial')
    p.add_argument('--no-hatch',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    if not 115<=a.height_mm<=180: p.error('height must be 115–180 mm')
    d=load_stats(a.stats)
    a.out.mkdir(parents=True,exist_ok=True)
    stem=a.out/'BenchmarkB_abcd'
    paths=[stem.with_suffix('.'+e) for e in ('tif','eps','pdf','svg','png','csv','json','txt')]
    if not a.overwrite and any(f.exists() for f in paths): raise FileExistsError('Outputs exist; use a new --out or --overwrite.')
    try:
        font_manager.findfont(a.font,fallback_to_default=False); font=a.font
    except ValueError:
        font='DejaVu Sans'; print(f'[WARN] {a.font} unavailable; using {font}')
    plt.rcParams.update({'font.family':font,'font.size':8,'axes.labelsize':8,
        'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':8,
        'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'figure.facecolor':'white','savefig.facecolor':'white','hatch.linewidth':.4})
    hatches=('','///','...') if not a.no_hatch else ('','','')
    fig=plt.figure(figsize=(178/25.4,a.height_mm/25.4))
    gs=fig.add_gridspec(2,2,left=.095,right=.98,bottom=.115,top=.86,wspace=.36,hspace=.61)
    axa=fig.add_subplot(gs[0,0]); sub=gs[0,1].subgridspec(1,2,wspace=.50)
    axb1=fig.add_subplot(sub[0]); axb2=fig.add_subplot(sub[1]); axc=fig.add_subplot(gs[1,0]); axd=fig.add_subplot(gs[1,1])
    def plot(ax,metrics,labels,ylabel,ylim=None,step=None):
        xx=np.arange(len(metrics)); w=.245
        for i,model in enumerate(MODELS):
            r=d[d.contrast.eq(model)].set_index('metric').loc[list(metrics)]
            y=r['mean'].to_numpy(); lo=r.ci95_low.to_numpy(); hi=r.ci95_high.to_numpy()
            x=xx+(i-1)*w
            ax.bar(x,y,width=w*.94,color=COLORS[i],hatch=hatches[i],edgecolor='#303030',linewidth=.45,zorder=3)
            # Draw percentile bounds independently (valid even if point outside CI).
            ax.vlines(x,lo,hi,color='#222222',linewidth=.8,zorder=4)
            ax.hlines(lo,x-.045,x+.045,color='#222222',linewidth=.65,zorder=4)
            ax.hlines(hi,x-.045,x+.045,color='#222222',linewidth=.65,zorder=4)
        ax.set_xlim(-.5,len(metrics)-.5)
        ax.set_xticks(xx,labels,fontweight='bold'); ax.set_ylabel(ylabel,labelpad=4)
        ax.tick_params(direction='out',length=2.5,width=.65,pad=3); ax.tick_params(axis='x',length=0)
        ax.set_axisbelow(True); ax.grid(axis='y',color='#e5e5e5',linewidth=.45)
        if ylim: ax.set_ylim(*ylim)
        else:
            r=d[d.metric.isin(metrics)&d.contrast.isin(MODELS)]
            lo=min(0,float(r.ci95_low.min()),float(r['mean'].min())); hi=max(float(r.ci95_high.max()),float(r['mean'].max()))
            ax.set_ylim(lo-(hi-lo)*.05 if lo<0 else 0,hi+(hi-lo)*.12)
        if step: ax.yaxis.set_major_locator(MultipleLocator(step))
        else: ax.yaxis.set_major_locator(MaxNLocator(5))
    plot(axa,A,['Fnat','Contact\nprecision','Contact F1'],'Score',(0,1),.2)
    plot(axb1,(B[0],),['Interface\nRMSD'],'RMSD (Å)',(0,8),2)
    plot(axb2,(B[1],),['Antigen-aligned\nantibody RMSD'],'',(0,28),7)
    plot(axc,C,['Raw\nbackbone','Repacked\nheavy atoms'],'Interfacial clashes',(0,120),30)
    plot(axd,D,['Repacked\nseparated state','Non-repacked\nseparated state'],r'Rosetta $\Delta G$ (REU)')
    axd.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    for ax,letter in [(axa,'a'),(axb1,'b'),(axc,'c'),(axd,'d')]:
        pos=ax.get_position(); fig.text(pos.x0-.075,pos.y1+.035,letter,fontsize=12,fontweight='bold',ha='left',va='bottom')
    handles=[Patch(facecolor=c,edgecolor='#303030',linewidth=.45,hatch=h,label=m) for c,h,m in zip(COLORS,hatches,MODELS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.975),ncol=3,frameon=False,handlelength=1.4,columnspacing=2)
    for ext in ('eps','pdf','svg'): fig.savefig(stem.with_suffix('.'+ext))
    fig.savefig(stem.with_suffix('.png'),dpi=300)
    fig.savefig(stem.with_suffix('.tif'),dpi=1200,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)
    d['plotted']=d.metric.isin(METRICS)&d.contrast.isin(MODELS)
    d.to_csv(stem.with_suffix('.csv'),index=False)
    stem.with_suffix('.json').write_text(json.dumps({'source':str(a.stats),'source_sha256':hashlib.sha256(a.stats.read_bytes()).hexdigest(),'width_mm':178,'height_mm':a.height_mm,'font':font,'models':MODELS,'metrics':METRICS,'dpi_tiff':1200,'subset':'all','n_targets':950,'clusters':511,'bootstrap':5000,'counts_by_metric':COUNTS,'notes':'B uses independent linear axes. D shows actual scores, not differences vs native. Energy values retained regardless of sign; no-interface and protocol-incompatible scores excluded.'},indent=2)+'\n')
    stem.with_suffix('.txt').write_text('Figure X. Structural and interfacial evaluation on 950 shared test complexes (10 candidates per target per method). (a) Native-contact recovery, precision and F1 using an 8 Å Cα threshold. (b) Interface backbone RMSD and antigen-aligned antibody backbone RMSD, shown on independent linear axes. (c) Cross-interface atom pairs closer than 2 Å in raw backbones and after standardized side-chain repacking. (d) Rosetta interface energy (REU) after fixed-backbone repacking, with separated-state side-chain repacking enabled or disabled, respectively. No backbone relaxation was applied. Bars represent target-averaged means; error bars are 95% percentile CIs from 5,000 resamples of 511 PDB clusters. Raw-structure metrics include 9,500 candidates per method. Repacked clash counts include 9,500, 9,500 and 9,496 candidates; energy metrics include 9,492, 9,494 and 9,494 interface-bearing candidates, respectively (AbWeave, DiffAb, dyMEAN). Positive energy values were retained; four dyMEAN candidates were incompatible with the noncovalent scoring protocol. These scores are not experimental binding free energies.\n')
    print(d.loc[d.plotted,['metric','contrast','mean','ci95_low','ci95_high','eligible_candidates_first']].to_string(index=False))
    print(f'[DONE] 178 x {a.height_mm:g} mm; font={font}; {a.out}')

if __name__=='__main__': main()
