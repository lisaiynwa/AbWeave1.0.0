#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AbWeave B/C *summary-table* plotting, independent of candidate-level figure code.

Input Table_BC_absolute_and_openmm_effect.csv must contain per-variant, per-metric
stage B/C means, *precomputed paired* C-B estimates and 95% CIs.

This script never treats distinct reference versions as B/C stages, does not
recompute CIs from marginal means, and does not fabricate pLDDT or DockQ.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

VARIANTS = ['full','no_interface','no_oas','no_pairdist','node_only','node_pair','recycle1']
LABELS = {'full':'Full','no_interface':'No interface','no_oas':'No OAS',
          'no_pairdist':'No pair distance','node_only':'Node only',
          'node_pair':'Node + pair','recycle1':'Recycle = 1'}
COLORS = {'full':'#0072B2','no_interface':'#D55E00','no_oas':'#CC79A7',
          'no_pairdist':'#56B4E9','node_only':'#009E73',
          'node_pair':'#E69F00','recycle1':'#555555'}
METRIC_LABEL = {'fnat':'Fnat','contact_f1':'Contact F1',
                'native_epitope_f1':'Native epitope F1'}
ALIASES = {'fnat':'fnat','fnat_to_native':'fnat',
           'contact_f1':'contact_f1','contact_f1_to_native':'contact_f1',
           'native_epitope_f1':'native_epitope_f1',
           'native_epitope_f1_5a':'native_epitope_f1',
           'epitope_f1':'native_epitope_f1'}
NEEDED = ['metric','source','variant','n_targets','n_candidates_per_group',
          'B_mean','C_mean','delta_C_minus_B','delta_ci95_low','delta_ci95_high']
NUMERIC = ['n_targets','n_candidates_per_group','B_mean','C_mean','delta_C_minus_B',
           'delta_ci95_low','delta_ci95_high','delta_p_exploratory']


def die(message): raise SystemExit('[ERROR] '+str(message))
def emit(message): print(message,flush=True)
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def load(path,label,strict=True):
    path=Path(path)
    if not path.is_file():die(f'{label}: file does not exist: {path}')
    d=pd.read_csv(path,dtype=str,low_memory=False)
    d.columns=d.columns.str.strip()
    missing=set(NEEDED)-set(d)
    if missing:die(f'{label}: missing columns {sorted(missing)} in {path}')
    for k in ['metric','variant','source']:
        d[k]=d[k].astype('string').str.strip()
    for c in NUMERIC:
        if c in d:
            d[c]=pd.to_numeric(d[c],errors='coerce')
    d['metric_raw']=d['metric']
    d['metric']=d['metric'].str.lower().map(lambda s:ALIASES.get(s,s))
    d['source']=d['source'].fillna('unreported')
    d['table_path']=str(path)
    if d.duplicated(['metric','variant']).any():
        q=d.loc[d.duplicated(['metric','variant'],keep=False), ['metric','variant','source']]
        die(f'{label}: duplicate (metric, variant) rows; source-specific strata must not be averaged. Example:\n{q.head(12).to_string(index=False)}')
    for c in ['B_mean','C_mean','delta_C_minus_B','delta_ci95_low','delta_ci95_high']:
        bad=d[c].isna()
        if bad.any():die(f'{label}: {bad.sum()} missing/non-numeric {c} fields')
    if ((d['delta_ci95_low']-d['delta_ci95_high'])>1e-10).any():die(f'{label}: invalid CI ordering')
    mismatch=((d['C_mean']-d['B_mean'])-d['delta_C_minus_B']).abs()
    bad=mismatch>1.1e-5
    if bad.any():
        die(f'{label}: C_mean-B_mean inconsistent with delta in {int(bad.sum())} rows; max={mismatch.max():g}')
    # A 95% CI on a paired difference should normally cover its point estimate.
    ci_bad=(d['delta_C_minus_B']<d['delta_ci95_low']-1e-8)|(d['delta_C_minus_B']>d['delta_ci95_high']+1e-8)
    if ci_bad.any():die(f'{label}: {ci_bad.sum()} deltas outside their purported 95% CI')
    for c in ['B_mean','C_mean']:
        viol=(d[c]<-1e-6)|(d[c]>1+1e-6)
        if d.loc[viol,'metric'].isin(METRIC_LABEL).any():
            die(f'{label}: normalized interface metrics outside [0,1]')
    n_target_vals=d.loc[d['metric'].isin(METRIC_LABEL),'n_targets'].dropna().unique()
    if len(n_target_vals)>1:
        emit(f'[WARN] {label}: n_targets differs across metric/variant rows: {sorted(n_target_vals)}')
    emit(f'[READ] {label}: rows={len(d)}, metrics={sorted(d.metric.unique())}, '
         f'variants={sorted(d.variant.unique())}, source={sorted(d.source.unique())}')
    return d


def select_interface(d,require_all=True):
    x=d[d.metric.isin(METRIC_LABEL)].copy()
    if x.empty:die('No Fnat, Contact F1, or native epitope F1 in summary table')
    available=sorted(x.metric.unique())
    missing=sorted(set(METRIC_LABEL)-set(available))
    if missing:emit(f'[WARN] Missing interface metric(s): {missing}; plot available metrics only')
    if require_all:
        missing_variant={m:sorted(set(VARIANTS)-set(x.loc[x.metric.eq(m),'variant'])) for m in available}
        missing_variant={k:v for k,v in missing_variant.items() if v}
        if missing_variant:die(f'Missing variants: {missing_variant}')
    # Do not silently combine subgroup/source duplicates.
    x['variant']=pd.Categorical(x['variant'],categories=VARIANTS,ordered=True)
    return x.sort_values(['metric','variant']).copy()


def style():
    plt.rcParams.update({
        'font.family':'DejaVu Sans', 'font.size':8, 'axes.labelsize':8.5,
        'axes.titlesize':10, 'axes.titleweight':'semibold',
        'xtick.labelsize':7.5,'ytick.labelsize':8,
        'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.linewidth':0.65,'axes.spines.top':False,'axes.spines.right':False,
        'savefig.facecolor':'white','figure.facecolor':'white',
        'svg.fonttype':'none', 'figure.constrained_layout.use':False
    })


def save(fig,out,basename,formats,dpi):
    publication_export(fig, out, 'Fig4', dpi)


def fig01(x,out,formats,dpi):
    metrics=[m for m in METRIC_LABEL if m in set(x.metric)]
    fig,axs=plt.subplots(len(metrics),1,figsize=(178/25.4,2.35*len(metrics)+0.65),squeeze=False)
    legend=[Line2D([0],[0],color='#444444',marker='o',markersize=5,linestyle='none',
                   markerfacecolor='white',markeredgewidth=1.2,label='Level B (pre-OpenMM)'),
            Line2D([0],[0],color='#444444',marker='s',markersize=4.8,linestyle='none',
                   markerfacecolor='#444444',label='Level C (post-OpenMM)')]
    for i,m in enumerate(metrics):
        ax=axs[i,0]
        sub=x[x.metric.eq(m)].set_index('variant')
        vs=[v for v in VARIANTS if v in sub.index]
        yy=np.arange(len(vs))
        for j,v in enumerate(vs):
            b=float(sub.loc[v,'B_mean']);c=float(sub.loc[v,'C_mean']); col=COLORS[v]
            ax.plot([b,c],[j,j],color=col,alpha=0.75,lw=1.65,zorder=2)
            ax.scatter([b],[j],marker='o',s=42,facecolors='white',edgecolors=col,
                       linewidths=1.4,zorder=4)
            ax.scatter([c],[j],marker='s',s=29,color=col,zorder=5)
        ax.set_yticks(yy,labels=[LABELS[v] for v in vs]);ax.invert_yaxis()
        ax.set_xlim(-0.02,1.015)
        ax.set_xticks(np.linspace(0,1,6))
        ax.set_xlabel(METRIC_LABEL[m], fontweight='bold')
        ax.set_title(f'{chr(65+i)}',loc='left',pad=10,fontweight='bold')
        ax.grid(axis='x',color='#e8e8e8',zorder=0)
        ax.set_axisbelow(True)
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(0.55,0.995),ncol=2,frameon=False)
    fig.subplots_adjust(left=.22,right=.97,top=.90,bottom=.07,hspace=.62)
    save(fig,out,'Fig01_interface_quality_BC',formats,dpi)


def publication_export(fig, out, name, dpi):
    from PIL import Image
    w,h=fig.get_size_inches()*25.4
    if abs(w-178)>1e-6: raise ValueError(f'Unexpected width: {w}')
    plt.rcParams['savefig.bbox']=None
    fig.canvas.draw()
    b=fig.get_tightbbox(fig.canvas.get_renderer()); fw,fh=fig.get_size_inches()
    if b is not None and min(b.x0,b.y0,fw-b.x1,fh-b.y1)<-.02:
        print('[WARN] Check preview for clipping')
    for ext in ('pdf','svg','eps'):
        fig.savefig(out/f'{name}.{ext}', facecolor='white',bbox_inches=None)
    fig.savefig(out/f'{name}_preview.png',dpi=250,facecolor='white',bbox_inches=None)
    old=fig.dpi
    try:
        fig.set_dpi(dpi); fig.canvas.draw()
        with Image.frombuffer('RGBA',fig.canvas.get_width_height(),fig.canvas.buffer_rgba(),'raw','RGBA',0,1) as im:
            with im.convert('RGB') as rgb:
                rgb.save(out/f'{name}.tif',dpi=(dpi,dpi),compression='tiff_lzw')
    finally: fig.set_dpi(old)
    with Image.open(out/f'{name}.tif') as im:
        if im.mode!='RGB' or any(abs(x-dpi)>1 for x in im.info['dpi']) or abs(im.width-w/25.4*dpi)>1.1 or abs(im.height-h/25.4*dpi)>1.1:
            raise ValueError('TIFF export verification failed')
        report={'width_mm':float(w),'height_mm':float(h),'width_px':im.width,'height_px':im.height,'dpi':dpi,'mode':im.mode}
    (out/f'{name}_format.json').write_text(json.dumps(report,indent=2)+'\n')
    plt.close(fig)
    print(f'[PASS] {name}: {w:.2f} x {h:.2f} mm, RGB {dpi} dpi')

def main():
    from tempfile import TemporaryDirectory
    p=argparse.ArgumentParser(description='Figure 4 only: direct redraw from frozen B/C summary')
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--dpi',type=int,default=1200)
    a=p.parse_args()
    if a.dpi<1200: die('Use at least 1200 dpi for final line artwork')
    x=select_interface(load(a.summary,'frozen B/C summary'))
    if len(x)!=21 or set(x.metric)!=set(METRIC_LABEL) or set(x.variant)!=set(VARIANTS) or not x.source.eq('BC').all() or not x.n_targets.eq(893).all() or not x.n_candidates_per_group.eq(10).all(): die('Expected 21 rows: 3 metrics x 7 configurations, 893 targets x 10')
    full=x[(x.variant=='full')&(x.metric=='fnat')].iloc[0]
    if not np.allclose([full.B_mean,full.C_mean],[.495218,.482190],atol=1.1e-6,rtol=0): die('Wrong B/C version; Full Fnat mismatch')
    print('[PASS] Figure 4: 21 strict893 architecture rows; original means only')
    if a.check_only: return
    if a.out.exists(): die('Output exists; choose a new directory')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    style()
    with TemporaryDirectory(prefix='.fig4_',dir=a.out.parent) as tmp:
        work=Path(tmp)/'result'; work.mkdir()
        fig01(x,work,[],a.dpi)
        x.to_csv(work/'Fig4_source_data.csv',index=False)
        (work/'Fig4_figure_notes.txt').write_text('Fnat, contact F1 and native epitope F1. 893 targets, 493 PDB accession clusters, ten candidates per target/configuration; 5 Å heavy-atom contacts. Open circles and filled squares denote Level B and C means. No marginal B/C CIs are drawn. Node + pair denotes global context disabled.\n',encoding='utf-8')
        (work/'input_manifest.json').write_text(json.dumps({'summary':str(a.summary.resolve()),'sha256':sha256(a.summary),'script_sha256':sha256(__file__),'provenance':'adapted from archived plot_bc_summary_no_titles.py; final historical executable not identified'},indent=2)+'\n')
        work.rename(a.out)
    print('[DONE]',a.out)

if __name__=='__main__': main()
