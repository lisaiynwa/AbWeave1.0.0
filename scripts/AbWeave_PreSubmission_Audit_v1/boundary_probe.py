#!/usr/bin/env python3
"""Call an explicitly supplied adapter to the actual production scorer on synthetic sets.
The adapter must expose score(native_set,predicted_set)->dict(fnat,precision,f1).
Do not implement a second independent scorer in the adapter; wrap the original.
"""
import argparse,importlib.util,math,sys
from pathlib import Path
import pandas as pd
from audit import sha,jwrite

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--trusted-adapter',action='store_true');a=p.parse_args()
 if not a.trusted_adapter:p.error('explicit --trusted-adapter required for local source import')
 a.out.mkdir(parents=True,exist_ok=False);sp=importlib.util.spec_from_file_location('production_metric_adapter',a.adapter);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 native={(1,10),(2,11),(3,12),(4,13),(5,14)};other={(6,15),(7,16),(8,17),(9,18),(10,19)};cases=[('identical',native,native),('disjoint',native,other),('pred_empty',native,set()),('native_empty',set(),other),('both_empty',set(),set()),('partial',native,{(1,10),(2,11),(6,15)})];rows=[]
 for case,n,pred in cases:
  overlap=len(n&pred);a0,b0=len(n),len(pred);expected={'fnat':overlap/a0 if a0 else None,'precision':overlap/b0 if b0 else None,'f1':2*overlap/(a0+b0) if a0+b0 else None};r={'case':case,'n_native':a0,'n_pred':b0,'n_overlap':overlap}
  try:
   v=m.score(n,pred);bad=False
   for k,ref in expected.items():
    val=v.get(k);r[k]=val;r[k+'_defined_reference']=ref
    if ref is not None:
     try:bad|=not math.isclose(float(val),ref,abs_tol=1e-8,rel_tol=0)
     except (ValueError,TypeError):bad=True
   r['status']='FAIL' if bad else ('REVIEW' if any(v is None for v in expected.values()) else 'PASS')
  except Exception as e:r.update(status='REVIEW' if not a0 or not b0 else 'FAIL',error=repr(e))
  rows.append(r)
 pd.DataFrame(rows).to_csv(a.out/'production_boundary_cases.csv',index=False);jwrite(a.out/'input_sha256.json',{str(a.adapter):sha(a.adapter)});print(pd.DataFrame(rows).to_string(index=False));return 2 if any(r['status']=='FAIL' for r in rows) else 0
if __name__=='__main__':sys.exit(main())
