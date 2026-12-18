#!/usr/bin/env python3
"""Write a relocated CSV manifest. The archived original is never edited."""
import argparse,csv,json,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--old-root',action='append',required=True,help='Original root prefix, repeat for historical servers')
    p.add_argument('--columns',nargs='+',required=True,help='Exact CSV columns containing file paths')
    p.add_argument('--allow-missing',action='store_true',help='Explicitly retain unresolved entries; not a passing portability test')
    a=p.parse_args();arc=a.archive.resolve();out=a.output.resolve();orig=a.input.resolve()
    if out.exists() or out==orig or out.is_relative_to(arc):raise SystemExit('Output must be a new file outside the immutable archive')
    roots=sorted({x.rstrip('/') for x in a.old_root},key=len,reverse=True)
    if not all(x.startswith('/') for x in roots):raise SystemExit('Use absolute old roots')
    missing=[];mapped=0;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_name(out.name+'.tmp')
    try:
        with orig.open(newline='',encoding='utf-8-sig') as f,tmp.open('w',newline='',encoding='utf-8') as o:
            r=csv.DictReader(f);w=csv.DictWriter(o,fieldnames=r.fieldnames)
            if not set(a.columns)<=set(r.fieldnames or []):raise ValueError('Requested column absent')
            w.writeheader()
            for i,row in enumerate(r,2):
                for col in a.columns:
                    x=row[col].strip()
                    if not x or x.lower() in ('nan','none','null'):continue
                    rel=None
                    for old in roots:
                        if x.startswith(old+'/'):rel=x[len(old)+1:];break
                    if rel is None and not Path(x).is_absolute():rel=x
                    q=(arc/rel).resolve() if rel is not None else None
                    if q is not None and q.is_relative_to(arc) and q.is_file():row[col]=str(q);mapped+=1
                    else:missing.append({'row':i,'column':col,'value':x})
                w.writerow(row)
        report=out.with_name(out.name+'.relocation.json');report.write_text(json.dumps({'mapped_fields':mapped,'unresolved_fields':missing,'status':'REVIEW' if missing else 'PASS'},indent=2)+'\n')
        if missing and not a.allow_missing:raise RuntimeError(f'{len(missing)} unresolved fields; see {report}')
        os.replace(tmp,out);print('[REBASE]',mapped,'mapped,',len(missing),'unresolved')
    finally:
        if tmp.exists():tmp.unlink()
if __name__=='__main__':main()
