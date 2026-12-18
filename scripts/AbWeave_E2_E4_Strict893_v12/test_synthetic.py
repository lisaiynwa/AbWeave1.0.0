from pathlib import Path
import tempfile
import pandas as pd
from strict893 import check_e2, check_e4, E2RAW, E4SEL, E4RAW
with tempfile.TemporaryDirectory() as x:
    p=Path(x); ids={'t1','t2','t3'}
    r=[]
    for t in sorted(ids):
        for m in ['generated','fixed_sequence']:
            for c in ['true','decoy','none']:
                for i in range(5):r.append(dict(sample_id=t,pdb_id=t,mode=m,condition=c,candidate_index=i,native_epi_recall_ca=.3,intended_epi_recall_ca=.1,candidate_seq='ACD'))
    d=pd.DataFrame(r); d.to_csv(p/E2RAW,index=False); pd.DataFrame({'sample_id':sorted(ids)}).to_csv(p/'Table_E2_selected_decoy_patches.csv',index=False)
    assert len(check_e2(p,ids)[0])==90
    s=[]; r=[]
    for t in sorted(ids):
        for src in ['full','node_only']:
            for i in range(5):
                u=f'{t}_{src}_{i}'; s.append(dict(sample_id=t,seq_uid=u,source_variant=src,candidate_seq='ACD'))
                for mod in ['full','node_only','node_pair','recycle1']:r.append(dict(sample_id=t,seq_uid=u,structure_variant=mod,candidate_seq='ACD',cdr_ca_fnat=.5,cdr_ca_contact_f1=.4))
    pd.DataFrame(s).to_csv(p/E4SEL,index=False); pd.DataFrame(r).to_csv(p/E4RAW,index=False)
    assert len(check_e4(p,ids)[0])==120
    pd.DataFrame(r[:-1]).to_csv(p/E4RAW,index=False)
    try:check_e4(p,ids)
    except SystemExit:pass
    else:raise AssertionError('missing prediction not rejected')
print('[PASS] synthetic E2 90 rows / E4 120 rows / missing-row rejection; no real model inference')

# Exercise both the normal and a high-multiplicity 793-target cohort.
from strict893 import balanced_batches
for maximum in (7, 30):
    # Use exactly 793 rows and a group of the specified multiplicity.
    d=pd.DataFrame({'target_id':[f't{i:04}' for i in range(793)],'pdb_id':['large' if i<maximum else f'p{(i-maximum)//2:04}' for i in range(793)]})
    waves=balanced_batches(d,'target_id','pdb_id')
    assert all(20<=len(b)<=30 and b.pdb_id.is_unique for b in waves)
    assert pd.concat(waves).target_id.nunique()==793
    print('[PASS] balanced',len(waves),'batches; sizes',min(map(len,waves)),max(map(len,waves)),'max cluster',maximum)
# Reject infeasible partition rather than duplicate or drop a target.
d=pd.DataFrame({'target_id':[f't{i}' for i in range(793)],'pdb_id':['large' if i<40 else f'p{i}' for i in range(793)]})
try: balanced_batches(d,'target_id','pdb_id')
except SystemExit: print('[PASS] infeasible batch plan rejected')
else: raise AssertionError('infeasible plan accepted')

# Check original CLI contract from the actual server trace and grep.
from types import SimpleNamespace
from strict893 import build_batch_command
with tempfile.TemporaryDirectory() as x:
    p=Path(x)
    P=SimpleNamespace(**{k:p/k for k in ['root','out','e2','e4','dataset','ptmap','full','strict','cand','abl']})
    f=p/'000_strict.csv'; out=p/'batch'; tag='000'
    def val(cmd, key):return cmd[cmd.index(key)+1]
    for n in (29,30):
        cmd=build_batch_command(P,'e2',tag,f,out,n,n)
        assert val(cmd,'--strict-targets')==str(f)
        assert all(val(cmd,k)==str(n) for k in ['--expected-targets','--expected-clusters','--n-targets'])
        assert val(cmd,'--max-overlap')=='0.10' and val(cmd,'--min-centroid-separation')=='8.0'
        for kind in ('e4-preflight','e4'):
            cmd=build_batch_command(P,kind,tag,f,out,n,n)
            assert val(cmd,'--strict-targets')==str(P.strict)
            assert val(cmd,'--candidates')==str(P.cand)
            assert val(cmd,'--selected-targets')==str(P.out/'batches/000_selected.csv')
            assert val(cmd,'--n-targets')==str(n)
            assert '--expected-targets' not in cmd and '--expected-clusters' not in cmd
    print('[PASS] E2 loader expectations 29/29 and 30/30; E4 full strict893 inputs retained')
