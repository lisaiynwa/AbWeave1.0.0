#!/usr/bin/env python3
"""Run the v9 all-atom postprocessor for an existing AbWeave structural CSV."""
import argparse, csv, hashlib, json, subprocess, sys
from pathlib import Path

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def read_rows(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write_rows(p,rows,columns=None):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns or list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def resolve_file(value,base):
    p=Path(value);p=(p if p.is_absolute() else base/p).resolve(strict=True)
    require(p.is_file(),f'Not a file: {p}');return p

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate-csv',type=Path,required=True)
    p.add_argument('--dataset-root',type=Path,required=True)
    p.add_argument('--template-map',type=Path,required=True,help='CSV sample_id,pdb_path; paths relative to CSV or absolute')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',default='test',choices=['train','val','test'])
    p.add_argument('--limit',type=int,default=0,help='First N rows for smoke test; zero processes all rows')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--platform',default='CPU',choices=['CPU','CUDA','Reference'])
    p.add_argument('--stage1-iters',type=int,default=20);p.add_argument('--stage2-iters',type=int,default=40)
    p.add_argument('--ph',type=float,default=7.0)
    p.add_argument('--deny-root',action='append',type=Path,default=[])
    a=p.parse_args();repo=Path(__file__).resolve().parent
    require(a.limit>=0 and a.workers>=1 and a.stage1_iters>0 and a.stage2_iters>0,'Invalid arguments')
    require(0<=a.ph<=14,'Invalid pH')
    out=a.out.resolve(); require(not out.exists(),'Output exists; use a new directory')
    denied=[x.resolve() for x in a.deny_root]
    def allowed(path):
        path=path.resolve();require(not any(path.is_relative_to(x) for x in denied),f'Original research path denied: {path}');return path
    ds=allowed(a.dataset_root); require((ds/a.split).is_dir(),'Dataset split missing')
    cf=allowed(a.candidate_csv); mf=allowed(a.template_map)
    candidates=read_rows(cf); require(bool(candidates),'Empty structural table')
    if a.limit:candidates=candidates[:a.limit]
    mapping={}
    for r in read_rows(mf):
        sid=r['sample_id'];require(sid and sid not in mapping,'Duplicate/empty template sample ID');mapping[sid]=allowed(resolve_file(r['pdb_path'],mf.parent))
    groups={}; seen=set();design_ids=set()
    for r in candidates:
        sid=r['sample_id'];key=r['backbone_key']; did=r['design_id']
        require(sid in mapping and (sid,key) not in seen,'Missing explicit map or duplicate candidate identity')
        require(did and Path(did).name==did and did not in ('.','..') and did not in design_ids,'Duplicate/unsafe design_id')
        require(key and sid,'Empty candidate identity');seen.add((sid,key));design_ids.add(did)
        require(Path(sid).name==sid and sid not in ('.','..'),'Unsafe sample ID')
        require(allowed(ds/a.split/f'{sid}.pt').is_file(),f'Exact graph missing: {sid}')
        shard=allowed(resolve_file(r['backbone_pred_pt'],cf.parent));groups.setdefault(shard,[]).append(r)
    import math, torch, openmm, pdbfixer
    import importlib.metadata as md
    from openmm.app import PDBFile,ForceField,NoCutoff
    out.mkdir(parents=True)
    localmap=out/'template_map_resolved.csv'
    write_rows(localmap,[{'sample_id':s,'pdb_path':str(mapping[s])} for s in sorted({r['sample_id'] for r in candidates})])
    engine=repo/'scripts/postprocess/allatom_engine_v9_portable.py'
    result=[]
    for i,(shard,rows) in enumerate(groups.items()):
        part=out/f'shard_{i:05d}';part.mkdir()
        c=part/'candidates.csv';write_rows(c,rows)
        cmd=[sys.executable,'-I',str(engine),'--dataset_root',str(ds),'--split',a.split,'--sample_csv',str(c),'--backbone_pred_pt',str(shard),'--template_pdb_map_csv',str(localmap),'--output_dir',str(part),'--openmm_platform',a.platform,'--openmm_temp_root',str(part/'tmp'),'--n_workers',str(a.workers),'--cpu_threads_per_worker','1','--stage1_iters',str(a.stage1_iters),'--stage2_iters',str(a.stage2_iters),'--ph',str(a.ph),'--unknown_aa_policy','fail','--force_ca_coordinate_mapping','--ca_mapping_max_dist','2.0','--min_antigen_residue_retention','0.90','--debug_traceback']
        print('[RUN]',part.name,len(rows),flush=True)
        with (part/'engine.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        result.extend(read_rows(part/'structure_pipeline_summary.csv'))
    require(bool(result),'No result records')
    write_rows(out/'structure_pipeline_summary.csv',result)
    require(len(result)==len(candidates) and {(r['sample_id'],r['backbone_key']) for r in result}==seen,'Output candidate identity mismatch')
    failed=[r for r in result if r['openmm_status']!='success']
    require(not failed,f'{len(failed)} candidate(s) failed; see structure_pipeline_summary.csv and engine logs')
    # Verify final PDB can be parameterized and has finite coordinates and energy.
    ff=ForceField('amber14-all.xml')
    for r in result:
        require(int(r['n_replaced_backbone_atoms'])>0 and int(r['n_design_residues_missing_in_pdb'])==0,'Incomplete candidate replacement')
        require(r.get('design_sequence_verified','').lower()=='true','Designed sequence verification missing')
        require(math.isfinite(float(r['openmm_energy'])),'Nonfinite potential energy')
        f=Path(r['openmm_pdb']);require(f.is_file() and f.stat().st_size>0,'Missing final PDB')
        pdb=PDBFile(str(f));ff.createSystem(pdb.topology,nonbondedMethod=NoCutoff,constraints=None)
        from openmm import unit
        require(all(math.isfinite(v) for xyz in pdb.positions.value_in_unit(unit.angstrom) for v in xyz),'Nonfinite final coordinates')
        require(Path(r['pdb_path']).resolve()==mapping[r['sample_id']],'Template mismatch')
    report={'status':'PASS_ALLATOM_SMOKE' if a.limit else 'PASS_ALLATOM_RUN','candidates':len(result),'platform':a.platform,'stage1_iters':a.stage1_iters,'stage2_iters':a.stage2_iters,'ph':a.ph,'openmm':getattr(openmm,'__version__','see environment manifest'),'pdbfixer':getattr(pdbfixer,'__version__','see environment manifest'),'torch':torch.__version__,'engine_sha256':hashlib.sha256(engine.read_bytes()).hexdigest(),'scope':'v9 candidate PDB reconstruction and minimization; not historical Level C replay or binding energy'}
    (out/'allatom_qc.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
