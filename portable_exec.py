#!/usr/bin/env python3
"""Run a trusted local release script with Python-level path isolation."""
import json, os, runpy, sys
from pathlib import Path
script=Path(sys.argv[1]).resolve(strict=True);deny=[Path(x).resolve() for x in json.loads(sys.argv[2])];args=sys.argv[3:];repo=Path(__file__).resolve().parent
if not script.is_relative_to(repo):raise RuntimeError('Script must be in release tree')
def guard(event,args):
    if event not in ('open','os.listdir','os.scandir','os.chdir') or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
    try:p=Path(os.fsdecode(args[0])).resolve()
    except (ValueError,OSError):return
    if any(p.is_relative_to(x) for x in deny):raise PermissionError('Denied research path: '+str(p))
sys.addaudithook(guard);sys.path[:0]=[str(script.parent),str(repo/'scripts'),str(repo)];sys.argv=[str(script),*args];runpy.run_path(str(script),run_name='__main__')
