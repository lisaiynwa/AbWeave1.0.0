#!/usr/bin/env python3
"""Read-only old/replay PDB audit. Does NOT authorize Rosetta or manufacture X/S evidence."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

FIELDS=('candidate_id','heavy_seq','light_seq','candidate_seq')
TOL=.002
b=None

def init(pkg):
    global b
    sys.path.insert(0, str(pkg))
    import benchmark_b as b

def key(r): return r['sample_id'], int(r['candidate_index'])
def read(path):
    with open(path, newline='') as f: return list(csv.DictReader(f))
def index(path):
    rows=read(path); d={key(r):r for r in rows}
    if len(rows)!=len(d): raise ValueError(f'duplicate occurrence: {path}')
    return d

def require(ok,msg):
    if not ok: raise ValueError(msg)

def stats(x):
    v=np.asarray(x,float)
    return (float(np.sqrt(np.mean(v*v))),float(v.max())) if len(v) else (None,None)

def compare(task):
    k,r,s,pilot=task
    row=dict(sample_id=k[0],candidate_index=k[1],candidate_id=r['candidate_id'],pilot=int(pilot),sequence_equal=int(all(r[f]==s[f] for f in ('heavy_seq','light_seq','candidate_seq'))),candidate_id_equal=int(r['candidate_id']==s['candidate_id']),changed_fields=';'.join(f for f in FIELDS if r[f]!=s[f]),old_pdb=r['native_pdb'],replay_pdb=s['native_pdb'],status='error',error='',byte_equal=0,atom_inventory_equal=0,residue_identity_equal=0,core_complete=0,raw_all_atom_rmsd_A=None,raw_max_atom_delta_A=None,raw_ab_ca_rmsd_A=None,raw_ab_ca_max_A=None,raw_ag_ca_max_A=None,coordinate_gate=0)
    try:
        p,q=b.readpdb(r['native_pdb']),b.readpdb(s['native_pdb'])
        h,ag=b.roles(r,'pred'); h2,ag2=b.roles(s,'pred')
        require(h==h2 and ag==ag2,'chain roles changed')
        b.chaincheck(p,h+ag);b.chaincheck(q,h+ag)
        for z,m in [(p,r),(q,s)]:
            for c,f in zip(h,['heavy_seq','light_seq']):require(b.seq(z[c])==m[f],f'PDB sequence differs from its own manifest {c}/{f}')
        require(Path(r['native_pdb']).resolve()!=Path(s['native_pdb']).resolve(),'not independent files')
        row['byte_equal']=int(b.sha(r['native_pdb'])==b.sha(s['native_pdb']))
        identical=True;inventory=True;core=True;all_d=[];ab_ca=[];ag_ca=[]
        for c in h+ag:
            require(list(p[c])==list(q[c]),f'residue keys/order differ in {c}')
            identical &= b.seq(p[c])==b.seq(q[c])
            for rid,x in p[c].items():
                y=q[c][rid];ax,ay=x['atoms'],y['atoms']
                inventory &= set(ax)==set(ay)
                core &= {'N','CA','C'}<=set(ax) and {'N','CA','C'}<=set(ay)
                require('CA' in ax and 'CA' in ay,f'missing CA {c}/{rid}')
                (ab_ca if c in h else ag_ca).append(np.linalg.norm(ax['CA']-ay['CA']))
                all_d.extend(np.linalg.norm(ax[a]-ay[a]) for a in set(ax)&set(ay))
        row['atom_inventory_equal']=int(inventory);row['residue_identity_equal']=int(identical);row['core_complete']=int(core)
        row['raw_ab_ca_rmsd_A'],row['raw_ab_ca_max_A']=stats(ab_ca)
        _,row['raw_ag_ca_max_A']=stats(ag_ca)
        # All-heavy-atom differences are only interpretable for identical identities/inventories.
        if identical and inventory:
            row['raw_all_atom_rmsd_A'],row['raw_max_atom_delta_A']=stats(all_d)
        row['coordinate_gate']=int(row['candidate_id_equal'] and row['sequence_equal'] and identical and inventory and core and row['raw_max_atom_delta_A'] is not None and row['raw_max_atom_delta_A']<=TOL)
        row['status']='ok'
    except Exception as e: row['error']=f'{type(e).__name__}: {e}'
    return row

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for arg in ['original','replay','pilot','benchmark-pkg','out']:a.add_argument('--'+arg,required=True,type=Path)
    a.add_argument('--workers',type=int,default=4); a=a.parse_args()
    old=a.original.resolve();new=a.replay.resolve();out=a.out.resolve()
    require(not out.exists(),'choose a fresh diagnostic output directory')
    require(out!=old and old not in out.parents and out!=new and new not in out.parents,'output must not be inside either input cohort')
    old_rows=index(old/'dymean_native_structure_manifest.csv');new_rows=index(new/'dymean_native_structure_manifest.csv');pilot=index(a.pilot)
    require(len(old_rows)==len(new_rows)==9500 and set(old_rows)==set(new_rows),'expected identical 9500 occurrence keys')
    require(len({k[0] for k in old_rows})==950 and all({k[1] for k in old_rows if k[0]==sid}==set(range(10)) for sid in {k[0] for k in old_rows}),'expected 950 x 10')
    require(len(pilot)==100 and len({k[0] for k in pilot})==10 and set(pilot)<=set(old_rows),'expected frozen 100 pilot rows')
    for k,p in pilot.items():
        require(all(p[f]==old_rows[k][f] for f in ['candidate_id','heavy_seq','light_seq']),'pilot identity differs from original')
        require(Path(p['native_pdb']).resolve()==Path(old_rows[k]['native_pdb']).resolve(),'pilot file differs from original')
    out.mkdir(parents=True)
    tasks=[(k,old_rows[k],new_rows[k],k in pilot) for k in sorted(old_rows)]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.benchmark_pkg.resolve(),)) as ex:
        for i,r in enumerate(ex.map(compare,tasks,chunksize=8),1):
            rows.append(r)
            if i%1000==0: print(f'[COMPARE] {i}/9500',flush=True)
    def write(name, rr):
        with open(out/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rr)
    write('all_occurrences.csv',rows);write('sequence_mismatches.csv',[r for r in rows if not r['sequence_equal'] or not r['candidate_id_equal']]);write('pilot_coordinates.csv',[r for r in rows if r['pilot']]);write('coordinate_failures.csv',[r for r in rows if not r['coordinate_gate']])
    def summarize(rr):
        return dict(n=len(rr),sequence_equal=sum(r['sequence_equal'] for r in rr),candidate_id_equal=sum(r['candidate_id_equal'] for r in rr),byte_equal=sum(r['byte_equal'] for r in rr),coordinate_gate_le_0_002=sum(r['coordinate_gate'] for r in rr),parse_or_identity_errors=sum(r['status']!='ok' for r in rr),ab_ca_raw_rmsd_quantiles_A={str(p):float(np.quantile(v,p)) for p in [0,.5,.95,.99,1]} if (v:=[r['raw_ab_ca_rmsd_A'] for r in rr if r['raw_ab_ca_rmsd_A'] is not None]) else {})
    summary=dict(all=summarize(rows),same_sequence=summarize([r for r in rows if r['sequence_equal']]),pilot=summarize([r for r in rows if r['pilot']]),sequence_mismatch_targets=len({r['sample_id'] for r in rows if not r['sequence_equal']}),note='Original vs replay PDB diagnostic only. No independently captured X/S, no DYMEAN_PASS; neither input cohort changed.')
    (out/'comparison_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2,allow_nan=False));print('[DONE] Diagnostic only; not a Rosetta authorization.')

if __name__=='__main__':main()
