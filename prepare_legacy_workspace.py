#!/usr/bin/env python3
"""Build a disposable legacy workflow workspace; no archive symlinks or writes."""
import argparse,csv,hashlib,json,re,shutil,subprocess
from pathlib import Path

REPO=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--old-root',action='append',required=True);p.add_argument('--include',action='append',default=[],help='Explicit archive-relative file/directory to COPY into workspace; repeat as needed')
    a=p.parse_args();arc=a.archive.resolve();work=a.workspace.resolve()
    if work.exists() or work.is_relative_to(arc) or work.is_relative_to(REPO):raise SystemExit('New independent workspace required')
    if not all(x.startswith('/') and x.rstrip('/') not in ('','/') for x in a.old_root):raise SystemExit('Use precise absolute original root prefixes')
    work.mkdir(parents=True);shutil.copytree(REPO/'scripts',work/'scripts',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for rel in a.include:
        src=(arc/rel).resolve();dest=(work/rel).resolve()
        if not src.is_relative_to(arc) or not dest.is_relative_to(work) or dest.exists() or not src.exists():raise ValueError('Unsafe/missing/colliding include: '+rel)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if src.is_dir():shutil.copytree(src,dest)
        else:shutil.copy2(src,dest)
    changes=[];remaining=[]
    for f in (work/'scripts').rglob('*'):
        if not f.is_file() or f.suffix.lower() not in ('.py','.sh','.json','.yaml','.yml','.toml','.cfg','.ini','.md','.txt'):continue
        try:old=f.read_text(encoding='utf-8')
        except UnicodeError:continue
        new=old
        for root in sorted(set(a.old_root),key=len,reverse=True):
            # Replace only the explicit original project prefix, not arbitrary absolute paths.
            new=new.replace(root.rstrip('/')+'/',str(work)+'/')
            new=re.sub(re.escape(root.rstrip('/'))+r'(?=[\s\"\'`;,):\]]|$)',lambda _:str(work),new)
        if new!=old:
            if f.suffix=='.py':compile(new,str(f),'exec')
            f.write_text(new,encoding='utf-8')
            if f.suffix=='.sh':subprocess.run(['bash','-n',str(f)],check=True)
            changes.append({'file':str(f.relative_to(work)),'before_sha256':hashlib.sha256(old.encode()).hexdigest(),'after_sha256':hashlib.sha256(new.encode()).hexdigest()})
        for i,line in enumerate(new.splitlines(),1):
            text=line.replace(str(work),'WORKSPACE')
            if re.search(r'/(?:data(?:1)?/|home/|workspace/|mnt/|root/)',text):remaining.append({'file':str(f.relative_to(work)),'line':i})
    (work/'portability_report.json').write_text(json.dumps({'modified_copies':changes,'remaining_absolute_path_lines':remaining,'note':'Review remaining paths, relocate input manifests with rebase_manifest.py, set explicit output paths, and smoke-test each legacy workflow. Archive originals are unchanged.'},indent=2)+'\n')
    print('[WORKSPACE]',work,'changed copies:',len(changes),'remaining path lines:',len(remaining))
if __name__=='__main__':main()
