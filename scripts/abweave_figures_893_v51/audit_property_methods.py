#!/usr/bin/env python3
"""Source-code and numerical audit; does NOT prove that a paper's implementations match."""
from pathlib import Path
import argparse, re
import numpy as np
import pandas as pd

KEYWORDS=['FvNetCharge','FvCSP','FvChargeAsymmetry','HISum','hydrophobicity','Deamidation','N_Glycosylation','SequenceLiability','pH','pka','pKa','charge','thera_dev4','MHC','NetMHC','HER2']

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--original-source',required=True,help='Local score_designs_with_developability.py')
 p.add_argument('--thera-source',help='Local apply_thera_dev4_rerank.py')
 p.add_argument('--legacy-candidate',help='One 03_original_skempi_predictions.csv; for numeric sanity check')
 p.add_argument('--out',required=True)
 a=p.parse_args();lines=[]
 for path in [a.original_source,a.thera_source]:
  if not path:continue
  f=Path(path)
  lines.append('\n=== SOURCE === '+str(f))
  if not f.is_file():
   lines.append('NOT FOUND; cannot establish method equivalence')
   continue
  src=f.read_text(errors='replace').splitlines()
  match=[i for i,line in enumerate(src) if any(k.casefold() in line.casefold() for k in KEYWORDS)]
  spans=set()
  for i in match[:120]:spans.update(range(max(0,i-2),min(len(src),i+4)))
  for i in sorted(spans):lines.append(f'{i+1:04d}: {src[i]}')
  lines.append(f'[matches={len(match)}]')
 if a.legacy_candidate:
  d=pd.read_csv(a.legacy_candidate,low_memory=False,nrows=10000)
  lines.append('\n=== NUMERIC SANITY CHECK; observational, not proof ===')
  for col in ['FvNetCharge','VHNetCharge','VLNetCharge','FvCSP','HISum']:
   if col in d:
    s=pd.to_numeric(d[col],errors='coerce');lines.append(f'{col}: mean={s.mean():.5f}, median={s.median():.5f}, min={s.min():.5f}, max={s.max():.5f}')
  if all(c in d for c in ['VHNetCharge','VLNetCharge','FvNetCharge']):
   h=pd.to_numeric(d.VHNetCharge,errors='coerce');l=pd.to_numeric(d.VLNetCharge,errors='coerce');f=pd.to_numeric(d.FvNetCharge,errors='coerce')
   lines.append(f'max_abs[FvNetCharge-(VHNetCharge+VLNetCharge)]={np.nanmax(abs(f-h-l)):.8g}')
  if all(c in d for c in ['VHNetCharge','VLNetCharge','FvCSP']):
   h=pd.to_numeric(d.VHNetCharge,errors='coerce');l=pd.to_numeric(d.VLNetCharge,errors='coerce');f=pd.to_numeric(d.FvCSP,errors='coerce')
   lines.append(f'max_abs[FvCSP-(VHNetCharge*VLNetCharge)]={np.nanmax(abs(f-h*l)):.8g}')
 lines.append('\n=== LITERATURE DEFINITION CHECKLIST ===')
 lines.extend([
 'AB-Gen (2023): FvNetCharge = VH + VL net charges at pH 5.5 (Henderson-Hasselbalch).',
 'AB-Gen (2023): FvCSP = VH * VL net charges at pH 5.5.',
 'AB-Gen (2023): HISum = hydrophobicity index sums over CDRL1 + CDRL3 + CDRH3 using specified original HI scale.',
 'AB-Gen/DualGPT-AB: MHC II minPR uses NetMHCIIpan 34 HLA-II alleles and 15-mers. Missing in legacy AbWeave output.',
 'AB-Gen/DualGPT-AB HER2 specificity predictor is target-specific. Native Contact F1 is not the same measurement.',
 'Warning: Original AbWeave HISum mean around 36, whereas AB-Gen uses 0-4 desirable range. Do not transfer its cutoff.',
 'TAP structural surface patch metrics (PSH/PPC/PNC/SFvCSP) are not equal to these sequence-level approximations.',
 'Conclusion: Similar property *names* cannot establish formula equivalence. Inspect highlighted local source, pH, HI tables and original template/framework.'
 ])
 out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('[SAVED]',out,'lines=',len(lines))

if __name__=='__main__':main()
