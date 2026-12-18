#!/usr/bin/env python3
"""Read frozen Benchmark B RawQC statistics and export publication-oriented tables.
No rescoring, filtering by energy, CI recalculation or input modifications.
Default server backend: standard-library OOXML (no dependencies).
Optional --backend artifact uses artifact_tool in environments where available.
"""
import argparse, csv, hashlib, math, json, zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

ROOT=Path('/data/lis/xabgen_v2')
MODELS=('AbWeave','DiffAb','dyMEAN')
PAIRS=('AbWeave_minus_DiffAb','AbWeave_minus_dyMEAN')
FIELDS=['subset','metric','contrast','mean','ci95_low','ci95_high','n_targets','n_pdb_clusters','bootstrap_universe_clusters','valid_bootstrap_draws','eligible_candidates_first','eligible_candidates_second']
# metric, group, publication heading, direction, display decimals, expected valid candidate counts
METRICS=[
 ('fullref_ca8_fnat','Interface recovery','Fnat ↑','up',3,(9500,9500,9500)),
 ('fullref_ca8_precision','Interface recovery','Contact precision ↑','up',3,(9500,9500,9500)),
 ('fullref_ca8_contact_f1','Interface recovery','Contact F1 ↑','up',3,(9500,9500,9500)),
 ('irmsd_bb_A','Structural accuracy','iRMSD (Å) ↓','down',3,(9500,9500,9500)),
 ('ab_bb_rmsd_ag_aligned_A','Structural accuracy','Ab RMSD (Å) ↓','down',3,(9500,9500,9500)),
 ('bb_clash_cross','Interfacial clashes','Backbone ↓','down',2,(9500,9500,9500)),
 ('clash_atom_pairs_lt2A','Interfacial clashes','Repacked ↓','down',2,(9500,9500,9496)),
 ('sep_dG_separated','Rosetta ΔG (REU)','Repacked ↓','down',2,(9492,9494,9494)),
 ('rigid_dG_separated','Rosetta ΔG (REU)','Non-repacked ↓','down',2,(9492,9494,9494)),
 ('predicted_peptide_breaks','Local backbone geometry','Peptide breaks ↓','down',3,(9500,9500,9496)),
 ('bb_clash_ab_internal','Local backbone geometry','Ab internal clashes ↓','down',3,(9500,9500,9500)),
]
EXTRA=[('dg_per_100A2','Energy sensitivity','ΔG per 100 Å² (REU) ↓','down',2,(9492,9494,9494)),('sep_dSASA_int','Interface area','BSA (Å²)','none',2,(9500,9500,9496))]

def need(ok,msg):
    if not ok: raise ValueError(msg)
def as_int(x):
    v=float(x); need(math.isfinite(v) and v.is_integer(),f'Invalid count: {x}'); return int(v)
def load(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f); need(set(FIELDS)<=set(reader.fieldnames or []),'Missing RawQC fields'); rows=[{k:r[k] for k in FIELDS} for r in reader if r['subset']=='all']
    need(rows,'No subset=all rows'); by={}
    for r in rows:
        key=(r['metric'],r['contrast']); need(key not in by,f'Duplicate: {key}'); need(r['contrast'] in MODELS+PAIRS,f'Unexpected contrast: {key}')
        for k in ('mean','ci95_low','ci95_high'):
            r[k]=float(r[k]); need(math.isfinite(r[k]),f'Nonfinite {k}: {key}')
        need(r['ci95_low']<=r['ci95_high'],f'Reversed CI: {key}')
        for k in FIELDS[6:]: r[k]=as_int(r[k]) if r[k]!='' else None
        for k,n in zip(FIELDS[6:10],(950,511,511,5000)): need(r[k]==n,f'{key}: {k} != {n}')
        need(0<r['eligible_candidates_first']<=9500,f'Bad denominator {key}')
        if r['contrast'] in PAIRS: need(r['eligible_candidates_second'] is not None and 0<r['eligible_candidates_second']<=9500,f'Bad paired denominator {key}')
        by[key]=r
    for metric in {r['metric'] for r in rows}:
        need(all((metric,c) in by for c in MODELS+PAIRS),f'Missing contrast for {metric}')
    for m,group,label,direction,dec,counts in METRICS+EXTRA:
        z=[by[m,c] for c in MODELS]; need(tuple(r['eligible_candidates_first'] for r in z)==counts,f'{m}: unexpected valid candidate counts')
        for c,j in zip(PAIRS,(1,2)):
            r=by[m,c]; need((r['eligible_candidates_first'],r['eligible_candidates_second'])==(counts[0],counts[j]),f'{m}/{c}: paired coverage changed')
            need(math.isclose(r['mean'],z[0]['mean']-z[j]['mean'],rel_tol=1e-8,abs_tol=1e-9),f'{m}/{c}: difference mismatch')
    return rows,by

def col(n):
    s=''
    while n:
        n,r=divmod(n-1,26);s=chr(65+r)+s
    return s

def rank_styles(values,direction,dec):
    # Rank displayed values, so visually identical rounded values are not styled differently.
    v=[round(x,dec) for x in values]; order=sorted(set(v),reverse=direction=='up')
    return [('best' if x==order[0] else 'second' if len(order)>1 and x==order[1] else 'plain') if direction!='none' else 'plain' for x in v]

def table_plan(name,metrics,by):
    groups=['Model']; merges=[]; last=None
    for i,m in enumerate(metrics,2):
        g=m[1]; groups.append(g if g!=last else None)
        if g!=last:
            if last is not None and i-start>1: merges.append(f'{col(start)}1:{col(i-1)}1')
            start=i; last=g
    if len(metrics)+2-start>1: merges.append(f'{col(start)}1:{col(len(metrics)+1)}1')
    merges.append('A1:A2'); data=[groups,[None]+[m[2] for m in metrics]]
    styles=[[ 'group' for _ in groups],['header' for _ in groups]]
    ranks=[rank_styles([by[m[0],c]['mean'] for c in MODELS],m[3],m[4]) for m in metrics]
    for j,c in enumerate(MODELS):
        data.append([c]+[by[m[0],c]['mean'] for m in metrics]); styles.append(['model']+[f'{ranks[i][j]}{m[4]}' for i,m in enumerate(metrics)])
    return dict(name=name,data=data,styles=styles,merges=merges,widths=[18]+[17 if i!=2 else 19 for i in range(len(metrics))],heights={1:30,2:34,3:21,4:21,5:21})

def list_plan(name,headers,rows,widths):
    data=[headers]+rows; styles=[['header']*len(headers)]+[['plain']*len(headers) for _ in rows]
    return dict(name=name,data=data,styles=styles,merges=[],widths=widths,heights={1:30})

def plans(rows,by,path):
    specs={m[0]:m for m in METRICS+EXTRA}
    primary=table_plan('Table1_compact',METRICS[:7],by); full=table_plan('Table1_full',METRICS,by)
    h=['Metric','Model','Mean','95% CI low','95% CI high','Valid candidates','Generated candidates','Targets','PDB clusters','Bootstrap draws','Source metric']
    ci=[]
    for m,*_ in METRICS+EXTRA:
        for c in MODELS:
            r=by[m,c]; ci.append([specs[m][2],c,r['mean'],r['ci95_low'],r['ci95_high'],r['eligible_candidates_first'],9500,r['n_targets'],r['n_pdb_clusters'],r['valid_bootstrap_draws'],m])
    paired=[]
    for r in rows:
        if r['contrast'] in PAIRS:
            paired.append([r['metric'],r['contrast'],r['mean'],r['ci95_low'],r['ci95_high'],r['eligible_candidates_first'],r['eligible_candidates_second'],r['n_targets'],r['n_pdb_clusters'],r['valid_bootstrap_draws'], 'yes' if r['ci95_low']>0 or r['ci95_high']<0 else 'no'])
    notes=[
       ['Title','Table 1. Structural and interfacial performance across three antibody design methods.'],
       ['Cohort','950 shared test complexes; 10 candidate occurrences per model and target; 9,500 per method; 28,500 total.'],
       ['Statistics','Target-equal means; 95% percentile confidence intervals from 5,000 bootstrap resamples of 511 PDB clusters.'],
       ['Ranking','Bold = best displayed mean; underline = second distinct displayed mean. Ties at display precision share rank. Rankings are descriptive, not significance tests.'],
       ['Contacts','Fnat, precision and F1 use full-reference antibody–antigen Cα contacts at 8 Å.'],
       ['RMSD','iRMSD = interface backbone RMSD; Ab RMSD = antigen-aligned antibody backbone RMSD.'],
       ['Clashes','Cross-interface atom pairs <2 Å, in raw predicted backbones or standardized fixed-backbone repacked heavy atoms.'],
       ['Energy','Rosetta ref2015 ΔG in REU, with/without side-chain repacking in the separated state. Bound structures repacked in both protocols. Not experimental binding free energy.'],
       ['Coverage','All raw metrics use 9,500/model; repacked clashes and peptide breaks use 9,500/9,500/9,496; energies use 9,492/9,494/9,494 (AbWeave/DiffAb/dyMEAN).'],
       ['Exclusions','Four dyMEAN records were incompatible with noncovalent scoring (cross-interface SSBOND); no-interface records also excluded from energy metrics. Positive energies retained.'],
       ['Geometry','Peptide breaks are the scoring workflow counts; Ab internal clashes are raw intramolecular backbone clashes. Report both to avoid selective reporting.'],
       ['Comparability','Methods evaluated under respective generation protocols; dyMEAN also predicts antibody docking pose.'],
       ['Inference','Pairwise CIs are unadjusted; CI excluding zero is not a multiplicity-adjusted significance claim.'],
       ['Source',str(path.resolve())],['SHA256',hashlib.sha256(path.read_bytes()).hexdigest()],['Source subset','all (no strict/relaxed filtering)'],
       ['Original statistics rows',len(rows)],['Output','Compact and full are alternate layouts; use one main table. Full statistics retain all input all-subset metrics.']]
    return [primary,full,list_plan('Mean_and_95CI',h,ci,[26,16,18,18,18,16,18,12,14,16,31]),list_plan('Paired_95CI',['Metric','Contrast','Mean difference','95% CI low','95% CI high','Valid first','Valid second','Targets','PDB clusters','Bootstrap draws','CI excludes 0'],paired,[33,29,19,19,19,14,14,12,14,16,16]),list_plan('All_statistics',FIELDS,[[r[k] for k in FIELDS] for r in rows],[13,34,29,21,21,21,14,14,20,18,19,19]),list_plan('Notes',['Item','Definition / provenance'],notes,[23,100])]

# For deployment on servers without spreadsheet packages: emit a minimal standards-based
# Open XML workbook. It uses inline strings, numeric cells, merged headers and styles.
NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG='http://schemas.openxmlformats.org/package/2006/relationships'
CT='http://schemas.openxmlformats.org/package/2006/content-types'
STYLE_NAMES=['plain','group','header','model']+[f'{r}{d}' for d in (2,3) for r in ('plain','best','second')]
def style_xml():
    fonts=''.join('<font>'+b+'<sz val="9"/><name val="Arial"/><color rgb="FF000000"/></font>' for b in ('','<b/>','<u/>'))
    borders='<border><left/><right/><top/><bottom/><diagonal/></border><border><left/><right/><top style="thin"><color rgb="FF000000"/></top><bottom style="thin"><color rgb="FF000000"/></bottom><diagonal/></border><border><left/><right/><top/><bottom style="thin"><color rgb="FF000000"/></bottom><diagonal/></border>'
    xfs=[]
    for name in STYLE_NAMES:
        fid=1 if name in ('group','header','model') or name.startswith('best') else 2 if name.startswith('second') else 0
        num=2 if name.endswith('2') else 164 if name.endswith('3') else 0
        border=1 if name=='group' else 2 if name=='header' else 0
        xfs.append(f'<xf numFmtId="{num}" fontId="{fid}" fillId="0" borderId="{border}" xfId="0" applyAlignment="1" applyNumberFormat="1" applyFont="1" applyBorder="1"><alignment horizontal="{"left" if name in ("plain","model") else "center"}" vertical="center" wrapText="1"/></xf>')
    return f'<styleSheet xmlns="{NS}"><numFmts count="1"><numFmt numFmtId="164" formatCode="0.000"/></numFmts><fonts count="3">{fonts}</fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills><borders count="3">{borders}</borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="{len(xfs)}">{"".join(xfs)}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
def sheet_xml(p):
    nr=len(p['data']); nc=len(p['widths']); out=[f'<worksheet xmlns="{NS}"><dimension ref="A1:{col(nc)}{nr}"/><sheetViews><sheetView showGridLines="0" workbookViewId="0"/></sheetViews><sheetFormatPr defaultRowHeight="18"/><cols>']
    out += [f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i,w in enumerate(p['widths'],1)]; out+=['</cols><sheetData>']
    for i,(row,styles) in enumerate(zip(p['data'],p['styles']),1):
        height=p['heights'].get(i,42 if p['name']=='Notes' else 18); out.append(f'<row r="{i}" ht="{height}" customHeight="1">')
        for j,(v,s) in enumerate(zip(row,styles),1):
            cell=f'<c r="{col(j)}{i}" s="{STYLE_NAMES.index(s)}"'
            if v is None: out.append(cell+'/>')
            elif isinstance(v,(int,float)): out.append(cell+f'><v>{v!r}</v></c>')
            else: out.append(cell+f' t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>')
        out.append('</row>')
    out.append('</sheetData>')
    if p['merges']: out.append(f'<mergeCells count="{len(p["merges"])}">'+''.join(f'<mergeCell ref="{r}"/>' for r in p['merges'])+'</mergeCells>')
    out.append('</worksheet>');return ''.join(out)
def portable(plans,path):
    n=len(plans); parts={
    '[Content_Types].xml':f'<Types xmlns="{CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'+''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1,n+1))+'</Types>',
    '_rels/.rels':f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
    'xl/workbook.xml':f'<workbook xmlns="{NS}" xmlns:r="{REL}"><bookViews><workbookView/></bookViews><sheets>'+''.join(f'<sheet name={quoteattr(p["name"])} sheetId="{i}" r:id="rId{i}"/>' for i,p in enumerate(plans,1))+'</sheets></workbook>',
    'xl/_rels/workbook.xml.rels':f'<Relationships xmlns="{PKG}">'+''.join(f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,n+1))+f'<Relationship Id="rId{n+1}" Type="{REL}/styles" Target="styles.xml"/></Relationships>',
    'xl/styles.xml':style_xml()}
    parts.update({f'xl/worksheets/sheet{i}.xml':sheet_xml(p) for i,p in enumerate(plans,1)})
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in parts.items(): z.writestr(k,'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+v)

def artifact(plans,path):
    from artifact_tool import Workbook, SpreadsheetFile
    wb=Workbook.create()
    for p in plans:
        sh=wb.worksheets.add(p['name']); rows=p['data']; nr=len(rows); nc=len(rows[0]); rr=sh.get_range(f'A1:{col(nc)}{nr}'); rr.values=rows
        rr.format.font.name='Arial'; rr.format.font.size=9; rr.format.vertical_alignment='center'
        for j,w in enumerate(p['widths'],1): sh.get_range(f'{col(j)}1:{col(j)}{nr}').format.column_width=w
        for i,h in p['heights'].items(): sh.get_range(f'A{i}:{col(nc)}{i}').format.row_height=h
        if p['name'].startswith('Table1'):
            for merge in p['merges']: sh.merge_cells(merge)
            head=sh.get_range(f'A1:{col(nc)}2'); head.format.font.bold=True; head.format.wrap_text=True; head.format.horizontal_alignment='center'
            sh.get_range('A3:A5').format.font.bold=True
            for j in range(1,nc):
                for i in range(2,5):
                    s=p['styles'][i][j]; cell=sh.get_cell(i,j); cell.set_number_format('0.00' if s.endswith('2') else '0.000'); cell.format.horizontal_alignment='center'; cell.format.font.bold=s.startswith('best');
                    if s.startswith('second'): cell.format.font={'underline':'single'}
        else:
            head=sh.get_range(f'A1:{col(nc)}1'); head.format.font.bold=True; head.format.wrap_text=True; head.format.fill='#E7EDF3'; sh.freeze_panes.freeze_rows(1)
            if p['name']=='Notes': rr.format.wrap_text=True; sh.get_range(f'A2:B{nr}').format.row_height=42
    print(wb.inspect({'kind':'table','range':'Table1_full!A1:L5','include':'values','table_max_rows':5,'table_max_cols':12}).ndjson)
    SpreadsheetFile.export_xlsx(wb).save(str(path)); return wb

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--stats',type=Path,default=ROOT/'outputs/bioinformatics_revision/benchmarkB_three_models/rosetta_interface_v1/rawqc_v1/full/cluster_statistics.csv'); ap.add_argument('--out',type=Path,default=ROOT/'outputs/bioinformatics_revision/table1_structure_v1'); ap.add_argument('--backend',choices=['portable','artifact'],default='portable'); ap.add_argument('--overwrite',action='store_true'); a=ap.parse_args()
    rows,by=load(a.stats); pp=plans(rows,by,a.stats); a.out.mkdir(parents=True,exist_ok=True); dest=a.out/'BenchmarkB_Table1.xlsx'; csvs=[a.out/(p['name']+'.csv') for p in pp]; audit=a.out/'PASS.json'
    need(a.overwrite or not any(x.exists() for x in [dest,audit]+csvs),'Output exists: choose a new --out (or --overwrite).')
    for p,f in zip(pp,csvs):
        with f.open('w',newline='',encoding='utf-8-sig') as fp: csv.writer(fp).writerows(p['data'])
    (artifact if a.backend=='artifact' else portable)(pp,dest)
    audit.write_text(json.dumps({'source':str(a.stats.resolve()),'source_sha256':hashlib.sha256(a.stats.read_bytes()).hexdigest(),'workbook_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'rows':len(rows),'targets':950,'clusters':511,'bootstrap':5000,'subset':'all','sheets':[p['name'] for p in pp],'backend':a.backend},indent=2)+'\n')
    print('[PASS]',dest);print('Rows:',len(rows),'all-subset statistics; no model computation')
if __name__=='__main__': main()
