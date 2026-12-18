#!/usr/bin/env python3
"""Common950 direct10. Fail closed on residue mapping, preserve every occurrence."""
import argparse, ast, csv, hashlib, io, json, os, re, sys, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import OrderedDict
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

MODELS=['AbWeave','DiffAb','dyMEAN']
BB=('N','CA','C','O')
SC={'ALA':'CB','ARG':'CB CG CD NE CZ NH1 NH2','ASN':'CB CG OD1 ND2','ASP':'CB CG OD1 OD2','CYS':'CB SG','GLN':'CB CG CD OE1 NE2','GLU':'CB CG CD OE1 OE2','GLY':'','HIS':'CB CG ND1 CD2 CE1 NE2','ILE':'CB CG1 CG2 CD1','LEU':'CB CG CD1 CD2','LYS':'CB CG CD CE NZ','MET':'CB CG SD CE','PHE':'CB CG CD1 CD2 CE1 CE2 CZ','PRO':'CB CG CD','SER':'CB OG','THR':'CB OG1 CG2','TRP':'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2','TYR':'CB CG CD1 CD2 CE1 CE2 CZ OH','VAL':'CB CG1 CG2'}
AA=dict(zip(SC,'ARNDCQEGHILKMFPSTWYV'))
KEY=['model','sample_id','candidate_index']
COL=KEY+['candidate_id','native_pdb','reference_pdb','pred_heavy_chain','pred_light_chain','pred_antigen_chains','reference_heavy_chain','reference_light_chain','reference_antigen_chains','antigen_mapping_csv']

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def atomwrite(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');q.replace(p)
def csvwrite(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');pd.DataFrame(d).to_csv(q,index=False);q.replace(p)
def chains(s):
    s=str(s).strip()
    if s.startswith(('[' ,'(')):
        v=ast.literal_eval(s)
    elif re.search(r'[,;\s]',s):v=re.split(r'[,;\s]+',s)
    else:v=[s]
    need(isinstance(v,(list,tuple)) and v and all(isinstance(x,str) and len(x)==1 and x.strip() for x in v),f'unsupported chain syntax {s!r}')
    need(len(set(v))==len(v),f'duplicate chain {s}');return list(v)
def roles(r,prefix):
    h=r[prefix+'_heavy_chain'];l=r[prefix+'_light_chain'];ag=chains(r[prefix+'_antigen_chains'])
    need(len(h)==len(l)==1 and h.strip() and l.strip() and len(set([h,l]+ag))==2+len(ag),'invalid or overlapping chain roles')
    return [h,l],ag

def readpdb(path):
    """One PDB model; canonical protein residues, deterministic alternate selection.
    Reject unknown polymer residues in selected chains, nonfinite coords, duplicate atom records."""
    out=OrderedDict();chosen={};nmodel=0
    with open(path) as f:
        for line in f:
            rec=line[:6].strip()
            if rec=='MODEL':
                nmodel+=1;need(nmodel==1,f'multiple PDB models: {path}')
            if rec not in ('ATOM','HETATM'):continue
            rn=line[17:20].strip();ch=line[21:22];rid=(line[22:26].strip(),line[26:27].strip());an=line[12:16].strip();alt=line[16:17].strip()
            if rec=='HETATM' and rn not in SC:continue
            elem=line[76:78].strip().upper() or re.sub('[^A-Z]','',an.upper())[:1]
            if elem in ('H','D'):continue
            xyz=np.array([float(line[i:i+8]) for i in (30,38,46)],dtype=float);need(np.isfinite(xyz).all(),f'nonfinite coordinates {path}')
            res=out.setdefault(ch,OrderedDict()).setdefault(rid,{'name':rn,'atoms':{},'lines':{}})
            # Reject mixed residue identities even across alternate conformations.
            need(res['name']==rn,f'mixed residue identities {path} {ch} {rid}')
            occ=float(line[54:60].strip() or 0);need(np.isfinite(occ),'nonfinite occupancy')
            # Blank then A then maximum occupancy; no silent duplicate within an altloc.
            score=(alt=='',alt=='A',occ,alt);key=(ch,rid,an)
            if key in chosen:
                old=chosen[key];need(old[-1]!=alt,f'duplicate atom {path} {ch} {rid} {an}')
                if score<=old:continue
            chosen[key]=score;res['atoms'][an]=xyz;res['lines'][an]=line.rstrip('\n')
    need(out,f'empty protein PDB {path}');return out

def seq(rs):
    need(all(r['name'] in AA for r in rs.values()),'noncanonical selected residue')
    return ''.join(AA[r['name']] for r in rs.values())
def chaincheck(p,ids):
    for c in ids:
        need(c in p and len(p[c]),f'missing selected chain {c!r}');seq(p[c])
def inventory(p,ids,prefix):
    chaincheck(p,ids);rr=[r for c in ids for r in p[c].values()]
    bb=[set(BB)-set(r['atoms']) for r in rr];sc=[set(SC[r['name']].split())-set(r['atoms']) for r in rr]
    return {prefix+'_residues':len(rr),prefix+'_heavy_atoms':sum(len(r['atoms']) for r in rr),prefix+'_missing_bb_atoms':sum(map(len,bb)),prefix+'_missing_ca_residues':sum('CA' in x for x in bb),prefix+'_missing_sidechain_atoms':sum(map(len,sc)),prefix+'_complete_heavy_residues':sum(not b and not s for b,s in zip(bb,sc)),prefix+'_non_gly_cb_residues':sum(r['name']!='GLY' and 'CB' in r['atoms'] for r in rr),prefix+'_gly_residues':sum(r['name']=='GLY' for r in rr)}

def match_ag(p,pc,q,qc):
    need(len(pc)==len(qc),'antigen chain count differs')
    # Resolve identical chain labels first, then unique exact sequence.
    left=list(qc);mapping={}
    for c in pc:
        if c in left and seq(p[c])==seq(q[c]):mapping[c]=c;left.remove(c)
    for c in pc:
        if c in mapping:continue
        hits=[d for d in left if seq(p[c])==seq(q[d])]
        need(len(hits)==1,f'antigen chain {c}: nonunique/missing exact sequence match {hits}; explicit map required')
        mapping[c]=hits[0];left.remove(hits[0])
    return mapping

def resmap(p,pc,q,qc,kind,allow_pos=False):
    a,b=p[pc],q[qc];need(len(a)==len(b),f'{kind} length mismatch {pc}/{qc}: {len(a)}/{len(b)}')
    if kind!='antibody':need(seq(a)==seq(b),f'{kind} sequence mismatch {pc}/{qc}')
    if list(a)==list(b):return list(zip(a,b)),'exact_residue_ids'
    if kind=='antibody':need(allow_pos,f'antibody numbering differs {pc}/{qc}; explicit verified positional authorization required')
    return list(zip(a,b)),'ordered_equal_length'

def map_candidate(r,p,q,allow_pos):
    ph,pa=roles(r,'pred');qh,qa=roles(r,'reference');chaincheck(p,ph+pa);chaincheck(q,qh+qa)
    for c,col in zip(ph,['heavy_seq','light_seq']):
        if r.get(col,''):need(seq(p[c])==r[col].strip(),f'{col} differs from manifest')
    m={};methods=[]
    for c,d in zip(ph,qh):
        pairs,method=resmap(p,c,q,d,'antibody',allow_pos);methods.append(method)
        m.update({(c,x):(d,y) for x,y in pairs})
    # Explicit mapping is accepted only in the documented unambiguous schema.
    path=r.get('antigen_mapping_csv','').strip()
    if path:
        df=pd.read_csv(path,dtype=str,keep_default_na=False)
        cols=['pred_chain','pred_resseq','pred_icode','reference_chain','reference_resseq','reference_icode']
        need(set(cols)<=set(df),f'unsupported antigen mapping schema: {list(df)}; file={path}')
        am={}
        for row in df[cols].itertuples(index=False,name=None):
            c,x,i,d,y,j=map(str.strip,row);k=(c,(x,i));v=(d,(y,j));need(k not in am,'duplicate antigen map key');am[k]=v
        need(set(am)=={(c,x) for c in pa for x in p[c]} and set(am.values())=={(c,x) for c in qa for x in q[c]} and len(set(am.values()))==len(am),'antigen mapping is not complete bijection')
        need(all(p[c][x]['name']==q[d][y]['name'] for (c,x),(d,y) in am.items()),'explicit antigen map sequence mismatch')
        m.update(am);methods.append('explicit_antigen_mapping')
    else:
        for c,d in match_ag(p,pa,q,qa).items():
            pairs,method=resmap(p,c,q,d,'antigen');m.update({(c,x):(d,y) for x,y in pairs});methods.append(method)
    return m,';'.join(sorted(set(methods)))

def bbcoords(p,keys,atoms=BB):
    return np.array([p[c][r]['atoms'][a] for c,r in keys for a in atoms])
def fit(a,b):
    need(a.shape==b.shape and len(a)>=3,'insufficient aligned backbone atoms')
    x,y=a-a.mean(0),b-b.mean(0);u,s,v=np.linalg.svd(x.T@y);need(s[1]>1e-8,'degenerate alignment')
    sign=np.linalg.det(u@v);rot=u@np.diag([1,1,sign])@v;return rot,b.mean(0)-a.mean(0)@rot
def rms(a,b):return float(np.sqrt(np.mean(np.sum((a-b)**2,axis=1))))
def refmap(r,q,anchor,ref):
    h,ag=roles(r,'reference');ah,aag=roles(anchor,'reference');chaincheck(q,h+ag);chaincheck(ref,ah+aag)
    m={}
    for c,d in list(zip(h,ah))+list(match_ag(q,ag,ref,aag).items()):
        pairs,_=resmap(q,c,ref,d,'reference');m.update({(c,x):(d,y) for x,y in pairs})
    keys=list(m);a=bbcoords(q,keys);b=bbcoords(ref,[m[k] for k in keys]);R,T=fit(a,b);err=float(np.linalg.norm(a@R+T-b,axis=1).max())
    need(err<=0.05,f'reference backbone differs across models (max {err:.6g} A; limit 0.05 A)')
    return m,err

def flatten(p,keys,atoms=None):
    xx=[];kk=[];names=[]
    for c,r in keys:
        for a,x in p[c][r]['atoms'].items():
            if a=='OXT' or (atoms is not None and a not in atoms):continue
            xx.append(x);kk.append((c,r));names.append(a)
    return np.asarray(xx).reshape(-1,3),kk,names

def contacts(p,ab,ag,cut,atoms=None):
    x,k,_=flatten(p,ab,atoms);y,l,_=flatten(p,ag,atoms);need(len(x) and len(y),'empty contact atom set')
    near=cKDTree(x).query_ball_tree(cKDTree(y),cut)
    if cut==2.:near=[[j for j in js if np.linalg.norm(x[i]-y[j])<cut] for i,js in enumerate(near)]
    return {(k[i],l[j]) for i,js in enumerate(near) for j in js},sum(map(len,near))
def values(pred,ref):
    need(len(ref)>0,'no reference contacts');tp=len(pred&ref)
    return tp/len(ref),tp/len(pred) if pred else 0.,2*tp/(len(pred)+len(ref))
def mapped_contacts(p,ab,ag,m,cut,atoms=None):
    c,n=contacts(p,ab,ag,cut,atoms);return {(m[x],m[y]) for x,y in c},n

def audit_one(r,p,q,m,method):
    ph,pa=roles(r,'pred');qh,qa=roles(r,'reference')
    out=dict(mapping_method=method,pred_heavy_seq=seq(p[ph[0]]),pred_light_seq=seq(p[ph[1]]),ref_heavy_seq=seq(q[qh[0]]),ref_light_seq=seq(q[qh[1]]))
    for obj,ids,name in [(p,ph,'pred_ab'),(p,pa,'pred_ag'),(q,qh,'ref_ab'),(q,qa,'ref_ag')]:out.update(inventory(obj,ids,name))
    return out

def make_keys(p,ids):return [(c,r) for c in ids for r in p[c]]

def standardize(r,p,output,seed):
    """Rebuild antibody heavy sidechains only. Original backbone/antigen records retained.
    PDBFixer may internally optimize added atoms; no separate relaxation or docking."""
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile
    from openmm import unit
    import inspect
    ph,pa=roles(r,'pred');keys=make_keys(p,ph)
    need(all(set(BB)<=set(p[c][k]['atoms']) for c,k in keys),'missing antibody backbone; cannot complete without backbone changes')
    # Temporary sequential numbering and unique chains; avoid source insertion-code handling in PDBFixer.
    lines=[];lookup={};serial=1
    for j,c in enumerate(ph):
        nc='AB'[j]
        for n,(k,res) in enumerate(p[c].items(),1):
            lookup[nc,n]=(c,k)
            for a in BB:
                line=res['lines'][a].ljust(80);lines.append(f'ATOM  {serial:5d} '+line[12:16]+' '+line[17:20]+' '+nc+f'{n:4d} '+line[27:]);serial+=1
        lines.append('TER')
    fixer=PDBFixer(pdbfile=io.StringIO('\n'.join(lines)+'\nEND\n'));fixer.findMissingResidues();fixer.missingResidues={};fixer.findNonstandardResidues();need(not fixer.nonstandardResidues,'nonstandard antibody residues')
    fixer.findMissingAtoms();need('seed' in inspect.signature(fixer.addMissingAtoms).parameters,'installed PDBFixer lacks seed argument; use frozen standardizer or pin supported version')
    fixer.addMissingAtoms(seed=seed)
    xyz=fixer.positions.value_in_unit(unit.angstrom);new={};maxerr=0.
    for a in fixer.topology.atoms():
        c,k=lookup[a.residue.chain.id,int(a.residue.id)];res=p[c][k];name=a.name
        need(a.residue.name==res['name'],'PDBFixer residue identity changed');v=np.asarray(xyz[a.index]);need(np.isfinite(v).all(),'nonfinite reconstructed atom')
        if name in BB:maxerr=max(maxerr,float(np.linalg.norm(v-res['atoms'][name])))
        elif name in SC[res['name']].split():new.setdefault((c,k),{})[name]=v
    need(maxerr<=.001,f'PDBFixer backbone drift {maxerr} A')
    lines=[];serial=1
    for c in ph+pa:
        for k,res in p[c].items():
            if c in ph:
                source=[res['lines'][a] for a in BB];expected=set(SC[res['name']].split());actual=new.get((c,k),{});need(set(actual)==expected,f'incomplete rebuilt sidechain {c} {k}')
                for line in source:
                    lines.append(line[:6]+f'{serial:5d}'+line[11:16]+' '+line[17:]);serial+=1
                for a,v in actual.items():
                    # PDB fixed-width output, original residue key and chain restored.
                    need(all(-999.999<=float(x)<=9999.999 for x in v),'coordinate outside supported PDB format')
                    lines.append(f'ATOM  {serial:5d} {a:>4s} {res["name"]:3s} {c}{int(k[0]):4d}{k[1] or " ":1s}   {v[0]:8.3f}{v[1]:8.3f}{v[2]:8.3f}{1.:6.2f}{0.:6.2f}          {a[0]:>2s}');serial+=1
            else:
                for line in res['lines'].values():lines.append(line[:6]+f'{serial:5d}'+line[11:16]+' '+line[17:]);serial+=1
        lines.append('TER')
    need(serial<100000,'PDB serial overflow')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\nEND\n');s=readpdb(tmp)
    verify_standard(p,s,ph,pa);tmp.replace(output);return maxerr

def verify_standard(p,s,ph,pa):
    chaincheck(s,ph+pa)
    for c in ph+pa:
        need(list(p[c])==list(s[c]) and seq(p[c])==seq(s[c]),'standardization residue order/sequence changed')
        for k,res in p[c].items():
            z=s[c][k]['atoms'];a=res['atoms'];names=BB if c in ph else list(a)
            if c in pa:need(set(a)==set(z),'antigen atom inventory changed')
            else:need(set(BB)|set(SC[res['name']].split())<=set(z),'rebuilt antibody heavy atoms missing')
            need(all(n in a and n in z and np.linalg.norm(a[n]-z[n])<=.00100001 for n in names),'backbone/antigen coordinate drift')

def score_one(r,p,ref,m,s=None,cdr=None):
    ph,pa=roles(r,'pred');ab=make_keys(p,ph);ag=make_keys(p,pa);rab=[m[k] for k in ab];rag=[m[k] for k in ag]
    # Mapping is complete; reference partner ordering does not affect contact identity.
    rc,_=contacts(ref,rab,rag,8.,{'CA'});pc,_=mapped_contacts(p,ab,ag,m,8.,{'CA'});f,pr,f1=values(pc,rc)
    out={'ca8_fnat':f,'ca8_precision':pr,'ca8_contact_f1':f1,'ca8_pred_contacts':len(pc)}
    a,b=bbcoords(p,ag),bbcoords(ref,rag);R,T=fit(a,b);out['ab_bb_rmsd_ag_aligned_A']=rms(bbcoords(p,ab)@R+T,bbcoords(ref,rab))
    rc10,_=contacts(ref,rab,rag,10.);iface={k for pair in rc10 for k in pair};keys=[k for k in ab+ag if m[k] in iface];x,y=bbcoords(p,keys),bbcoords(ref,[m[k] for k in keys]);R,T=fit(x,y);out['irmsd_bb_A']=rms(x@R+T,y)
    # CDR membership is supplied in canonical reference residue IDs, never guessed from residue numbers.
    if cdr is not None:
        need(set(cdr)<=set(rab),'CDR map contains residues outside canonical antibody')
        need(set(cdr.values())=={'H1','H2','H3','L1','L2','L3'},'CDR map must contain six nonempty loops')
        framework=[k for k in ab if m[k] not in cdr];need(len(framework)>=3,'not enough framework residues')
        Rf,Tf=fit(bbcoords(p,framework),bbcoords(ref,[m[k] for k in framework]))
        for name,labels in [('all_cdr',set(cdr.values())),('hcdr3',{'H3'})]:
            kk=[k for k in ab if cdr.get(m[k]) in labels];x=bbcoords(p,kk);y=bbcoords(ref,[m[k] for k in kk]);out[name+'_bb_rmsd_framework_aligned_A']=rms(x@Rf+Tf,y)
    # Antigen-aligned antibody RMSD is explicitly defined, not automatic larger-partner LRMSD.
    if s is not None:
        rc,_=contacts(ref,rab,rag,5.);pc,_=mapped_contacts(s,ab,ag,m,5.);f,pr,f1=values(pc,rc);ep,er={x[1] for x in pc},{x[1] for x in rc};_,_,ef=values(ep,er)
        _,cl=contacts(s,ab,ag,2.);out.update(fnat_heavy5=f,contact_precision_heavy5=pr,contact_f1_heavy5=f1,epitope_f1_heavy5=ef,clash_atom_pairs_lt2A=cl,pred_contacts_heavy5=len(pc),native_contacts_heavy5=len(rc),dockq_ab_ag=(f+1/(1+(out['irmsd_bb_A']/1.5)**2)+1/(1+(out['ab_bb_rmsd_ag_aligned_A']/8.5)**2))/3)
    return out

def validate_manifest(path,n=950):
    d=pd.read_csv(path,dtype=str,keep_default_na=False);need(set(COL)<=set(d),f'missing manifest columns {set(COL)-set(d)}');need(set(d.model)==set(MODELS),'wrong model set');need(not d.duplicated(KEY).any(),'duplicate candidate index');need(not d.duplicated(['model','candidate_id']).any(),'duplicate candidate_id');need(len(d)==n*30 and d.sample_id.nunique()==n,'wrong manifest size');need(d.groupby(['model','sample_id']).size().eq(10).all() and d.groupby('sample_id').model.nunique().eq(3).all(),'wrong model/target budget');need(d.candidate_index.str.fullmatch(r'\d+').all(),'noninteger candidate index');need(not d.assign(idx=d.candidate_index.astype(int)).duplicated(['model','sample_id','idx']).any(),'duplicate numeric index');need(d.native_pdb.str.len().gt(0).all() and d.reference_pdb.str.len().gt(0).all(),'empty file path');need(d.sample_id.str.fullmatch(r'pdb_[A-Za-z0-9]+_[A-Za-z0-9]_[A-Za-z0-9]').all(),'unexpected sample_id format');d['candidate_index']=d.candidate_index.astype(int).astype(str);return d

def worker(job):
    sid,rows,opts=job;out=[];cache={};cdr=opts.get('cdr',{}).get(sid);stage=opts['stage'];dest=Path(opts['out']);allow=opts['allow_positional_antibody'];sm=opts.get('allatom',{})
    def get(p):
        if p not in cache:cache[p]=readpdb(p)
        return cache[p]
    # Anchor reference is fixed to the AbWeave row, never selected by scores.
    try:
        anchor=next(r for r in rows if r['model']=='AbWeave');ref=get(anchor['reference_pdb']);ah,aa=roles(anchor,'reference');chaincheck(ref,ah+aa);rkeys=make_keys(ref,ah+aa)
    except Exception as e:
        return [dict(**{k:r[k] for k in KEY+['candidate_id']},status='error',error=f'anchor reference: {e}') for r in rows]
    pending=[];ag_inventory=None;ag_issue=None
    for r in rows:
        o={k:r[k] for k in KEY+['candidate_id','native_pdb','reference_pdb']};o['pdb_id']=sid.split('_')[1];o['status']='ok';o['error']=''
        try:
            p=get(r['native_pdb']);q=get(r['reference_pdb']);o.update(audit_one(r,p,q,None,'not_verified'));local,method=map_candidate(r,p,q,allow);rm,err=refmap(r,q,anchor,ref);m={k:rm[v] for k,v in local.items()};need(set(m.values())==set(rkeys),'candidate does not cover full canonical reference');o['mapping_method']=method;o['ref_backbone_max_aligned_A']=err
            ph,pa=roles(r,'pred');ag=make_keys(p,pa)
            # Atom inventory of antigen must match for all occurrences before heavy-atom scoring.
            inv={(m[k],a) for k in ag for a in p[k[0]][k[1]]['atoms'] if a!='OXT'}
            if ag_inventory is None:ag_inventory=inv
            elif inv!=ag_inventory:ag_issue='predicted antigen heavy-atom inventories differ across candidates/models'
            # Same reference atom inventory for all predicted structures, ignoring optional OXT.
            expected={(k,a) for k in make_keys(ref,aa) for a in ref[k[0]][k[1]]['atoms'] if a!='OXT'}
            if inv!=expected:ag_issue='predicted antigen inventory differs from canonical reference'
            pending.append((r,o,p,m))
        except Exception as e:o.update(status='error',error=f'{type(e).__name__}: {e}')
        out.append(o)
    for r,o,p,m in pending:
        o['heavy_antigen_inventory_ok']=int(ag_issue is None);o['heavy_antigen_inventory_issue']=ag_issue or ''
        if stage=='audit':continue
        try:
            if stage=='native':o.update(score_one(r,p,ref,m,cdr=cdr))
            elif stage=='rebuild':
                need(ag_issue is None,ag_issue);target=dest/'allatom_pdb'/r['model']/sid/(str(int(r['candidate_index']))+'.pdb');need(target.resolve() not in {Path(r['native_pdb']).resolve(),Path(r['reference_pdb']).resolve()},'output overlaps original input');o['standardized_allatom_pdb']=str(target);o['rebuild_max_backbone_displacement_A']=standardize(r,p,target,opts['seed'])
            elif stage=='heavy':
                need(ag_issue is None,ag_issue);path=sm[(r['model'],sid,r['candidate_index'])];s=readpdb(path);ph,pa=roles(r,'pred');verify_standard(p,s,ph,pa);o.update(score_one(r,p,ref,m,s,cdr=cdr));o['standardized_allatom_pdb']=path
        except Exception as e:o.update(status='error',error=f'{type(e).__name__}: {e}')
    return out

def stage_run(a):
    d=validate_manifest(a.manifest,a.expected_targets);ids=sorted(d.sample_id.unique());n=len(ids)
    if a.max_per_model:
        need(0<a.max_per_model<=n*10 and a.max_per_model%10==0,'sample limit must include complete targets (multiple of 10)');ids=ids[:a.max_per_model//10]
    d=d[d.sample_id.isin(ids)];dest=Path(a.out).resolve();dest.mkdir(parents=True,exist_ok=True)
    opts={'stage':a.command,'out':str(dest),'allow_positional_antibody':a.allow_positional_antibody,'seed':a.seed}
    if a.command=='heavy':
        p=Path(a.allatom_manifest);x=pd.read_csv(p,dtype=str,keep_default_na=False);need(set(KEY+['standardized_allatom_pdb'])<=set(x),'allatom manifest lacks exact key/path');need(x.candidate_index.str.fullmatch(r'\d+').all(),'noninteger allatom candidate index');x['candidate_index']=x.candidate_index.astype(int).astype(str);need(not x.duplicated(KEY).any(),'duplicate allatom key');need(set(map(tuple,d[KEY].values))<=set(map(tuple,x[KEY].values)),'missing allatom occurrences');opts['allatom']={tuple(row[:3]):row[3] for row in x[KEY+['standardized_allatom_pdb']].itertuples(index=False,name=None)}
    if a.cdr_map:
        c=pd.read_csv(a.cdr_map,dtype=str,keep_default_na=False);cols=['sample_id','reference_chain','reference_resseq','reference_icode','cdr_label'];need(set(cols)<=set(c),'CDR map lacks documented columns');need(not c.duplicated(cols[:-1]).any(),'duplicate CDR residue');need(set(ids)<=set(c.sample_id),'CDR map missing targets');opts['cdr']={sid:{(r.reference_chain,(r.reference_resseq,r.reference_icode)):r.cdr_label for r in g.itertuples()} for sid,g in c.groupby('sample_id')}
    stage=dest/(a.command+('_sample'+str(a.max_per_model) if a.max_per_model else ''));stage.mkdir(exist_ok=True);marker=stage/'PASS.json';need(not marker.exists(),f'{marker} exists; use a new out directory or collect existing table')
    # Hash manifest + exact protocol + script; per-target source hashes prevent stale reuse.
    proto={k:v for k,v in opts.items() if k not in ('allatom','cdr')};proto.update(cdr_map_sha256=sha(a.cdr_map) if a.cdr_map else '');proto.update(manifest_sha256=sha(a.manifest),runner_sha256=sha(__file__),allatom_manifest_sha256=sha(a.allatom_manifest) if a.command=='heavy' else '',sample=a.max_per_model)
    jobs=[];results=[];shards=stage/'shards';shards.mkdir(exist_ok=True)
    for sid,g in d.groupby('sample_id',sort=True):
        rows=g.to_dict('records');paths={r[k] for r in rows for k in ['native_pdb','reference_pdb','antigen_mapping_csv'] if r.get(k)}
        if a.command=='heavy':paths.update(opts['allatom'][(r['model'],sid,r['candidate_index'])] for r in rows)
        fingerprints={p:sha(p) if Path(p).is_file() else 'MISSING' for p in sorted(paths)};sig=hashlib.sha256(json.dumps([proto,fingerprints],sort_keys=True).encode()).hexdigest();p=shards/(sid+'.json')
        if a.resume and p.exists():
            z=json.loads(p.read_text());need(z['signature']==sig,f'stale shard {p}; use new output');rr=z['rows'];need(len(rr)==30 and all(x['status']=='ok' for x in rr),'invalid shard')
            if a.command=='rebuild':need(all(Path(x['standardized_allatom_pdb']).is_file() and sha(x['standardized_allatom_pdb'])==x['standardized_sha256'] for x in rr),'stale reconstructed structure')
            results.extend(rr);continue
        jobs.append((sid,rows,opts,sig,p))
    print(f'[{a.command.upper()}] targets={len(ids)} of {n} resume={len(results)//30} pending={len(jobs)}',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for j,rr in zip(jobs,pool.map(worker,[(x[0],x[1],x[2]) for x in jobs],chunksize=1)):
            if a.command=='rebuild':
                for x in rr:
                    if x['status']=='ok':x['standardized_sha256']=sha(x['standardized_allatom_pdb'])
            results.extend(rr)
            if all(x['status']=='ok' for x in rr):atomwrite(j[4],{'signature':j[3],'rows':rr})
            if len(results)%300==0 or any(x['status']!='ok' for x in rr):print(f'[{a.command}] {len(results)//30}/{len(ids)} {j[0]} failures={sum(x["status"]!="ok" for x in rr)}',flush=True)
    table=pd.DataFrame(results).sort_values(KEY);need(len(table)==len(d),'lost candidate rows');csvwrite(stage/'candidate_results.csv',table);bad=table[table.status!='ok'];csvwrite(stage/'failures.csv',bad)
    if a.command=='audit':
        c=[x for x in table.columns if x.endswith(('_missing_bb_atoms','_missing_sidechain_atoms','_missing_ca_residues','_heavy_atoms','_complete_heavy_residues','_non_gly_cb_residues','_residues')) or x=='heavy_antigen_inventory_ok'];
        if c:csvwrite(stage/'atom_inventory_summary.csv',table.groupby('model')[c].agg(['min','median','max']).reset_index());print(table.groupby('model')[c].median().to_string())
        if 'heavy_antigen_inventory_ok' in table:print('[HEAVY INVENTORY] compatible rows:',int(table.heavy_antigen_inventory_ok.sum()),'/',len(table))
    need(bad.empty,f'{len(bad)} failures; see {stage}/failures.csv; no candidates dropped')
    atomwrite(marker,{'rows':len(table),'targets':len(ids),'protocol':proto,'table_sha256':sha(stage/'candidate_results.csv')});print('[PASS]',stage,flush=True)

def report(a):
    p=Path(a.scores);marker=p.parent/'PASS.json';need(marker.is_file(),'scoring PASS.json absent');z=json.loads(marker.read_text());need(z['table_sha256']==sha(p),'score table changed');d=pd.read_csv(p,dtype={'pdb_id':str,'sample_id':str});need(set(d.model)==set(MODELS) and len(d)==30*a.expected_targets and d.status.eq('ok').all(),'incomplete score table');need(d.groupby(['model','sample_id']).size().eq(10).all() and d.groupby('sample_id').model.nunique().eq(3).all() and d.sample_id.nunique()==a.expected_targets and not d.duplicated(KEY).any(),'invalid paired cohort');need(d.groupby('sample_id').pdb_id.nunique().eq(1).all(),'PDB ID mismatch')
    metrics=[m for m in ['ca8_fnat','ca8_precision','ca8_contact_f1','ab_bb_rmsd_ag_aligned_A','irmsd_bb_A','all_cdr_bb_rmsd_framework_aligned_A','hcdr3_bb_rmsd_framework_aligned_A','fnat_heavy5','contact_precision_heavy5','contact_f1_heavy5','epitope_f1_heavy5','clash_atom_pairs_lt2A','dockq_ab_ag','pred_contacts_heavy5'] if m in d];need(metrics,'no metrics');need(np.isfinite(d[metrics].to_numpy()).all(),'nonfinite metric');t=d.groupby(['model','sample_id','pdb_id'],as_index=False)[metrics].mean();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);need(not (out/'PASS.json').exists(),'report exists')
    clusters=sorted(t.pdb_id.unique());rng=np.random.default_rng(a.seed);draws=rng.integers(0,len(clusters),size=(a.bootstrap,len(clusters)));rows=[]
    def ci(x):
        g=x.groupby(level='pdb_id');s=g.sum().reindex(clusters).to_numpy();n=g.size().reindex(clusters).to_numpy();v=s[draws].sum(axis=1)/n[draws].sum(axis=1);return float(x.mean()),*map(float,np.quantile(v,[.025,.975]))
    for m in metrics:
        w=t.pivot(index=['sample_id','pdb_id'],columns='model',values=m);need(len(w)==a.expected_targets and not w.isna().any().any(),'incomplete target pairs')
        for label,x in [(model,w[model]) for model in MODELS]+[(f'AbWeave_minus_{model}',w.AbWeave-w[model]) for model in MODELS[1:]]:
            mean,lo,hi=ci(x);rows.append(dict(metric=m,contrast=label,mean=mean,ci95_low=lo,ci95_high=hi,n_targets=len(w),n_pdb_clusters=len(clusters),fraction_abweave_better=(float((x<0).mean()) if m.endswith('_A') or m=='clash_atom_pairs_lt2A' else float((x>0).mean())) if label.startswith('AbWeave_minus_') and m!='pred_contacts_heavy5' else np.nan, fraction_equal=float((x==0).mean()) if label.startswith('AbWeave_minus_') else np.nan))
    csvwrite(out/'target_means.csv',t);csvwrite(out/'paired_statistics.csv',rows)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    stats=pd.DataFrame(rows);fig,axes=plt.subplots(len(metrics),1,figsize=(7,1.5*len(metrics)),squeeze=False,layout='constrained')
    for ax,m in zip(axes[:,0],metrics):
        q=stats[(stats.metric==m)&stats.contrast.isin(MODELS)].set_index('contrast').loc[MODELS];y=np.arange(3);ax.errorbar(q['mean'],y,xerr=np.maximum(0,np.vstack([q['mean']-q.ci95_low,q.ci95_high-q['mean']])),fmt='o',color='#0072B2',capsize=2);ax.set_yticks(y,MODELS);ax.invert_yaxis();ax.set_xlabel(m,fontweight='bold')
    for fmt in ['pdf','svg','png']:fig.savefig(out/f'BenchmarkB_model_means.{fmt}',dpi=300);plt.close(fig) if fmt=='png' else None
    atomwrite(out/'PASS.json',{'targets':a.expected_targets,'clusters':len(clusters),'rows':len(d),'bootstrap':a.bootstrap,'seed':a.seed,'score_sha256':sha(p)});print(stats.to_string(index=False));print('[PASS] report',out)

def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='command',required=True)
    for c in ['audit','native','rebuild','heavy']:
        q=sp.add_parser(c);q.add_argument('--manifest',required=True);q.add_argument('--out',required=True);q.add_argument('--workers',type=int,default=4);q.add_argument('--expected-targets',type=int,default=950);q.add_argument('--max-per-model',type=int,default=0);q.add_argument('--resume',action='store_true');q.add_argument('--allow-positional-antibody',action='store_true');q.add_argument('--seed',type=int,default=2026);q.add_argument('--cdr-map')
        if c=='heavy':q.add_argument('--allatom-manifest',required=True)
    q=sp.add_parser('report');q.add_argument('--scores',required=True);q.add_argument('--out',required=True);q.add_argument('--expected-targets',type=int,default=950);q.add_argument('--bootstrap',type=int,default=5000);q.add_argument('--seed',type=int,default=2026)
    a=p.parse_args();report(a) if a.command=='report' else stage_run(a)
if __name__=='__main__':main()
