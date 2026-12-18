#!/usr/bin/env python3
"""Synthetic role mapping only; does not test server PDB or actual AbNumber."""
import literature_metrics_v53 as m
orig=m.number_cdr
try:
    def fake_number(seq,expected):
        if seq=='HEAVY': result=('H1','H3','H')
        elif seq=='LIGHT': result=('L1','L3','K')
        elif seq=='HEAVY2': result=('H1','H3','H')
        else: raise ValueError('not antibody')
        if expected == 'H' and result[2] != 'H': raise ValueError('wrong type')
        if expected == 'L' and result[2] not in ['K','L']:raise ValueError('wrong type')
        return result
    m.number_cdr=fake_number
    p={'U':'HEAVY','V':'LIGHT','D':'ANTIGEN','F':'ANTIGEN'}
    for roles in ['U:V','V:U']:
        z=m.resolve_antibody_chains(p,roles)
        assert z[0]=='U' and z[1]=='V' and z[2:] == ('H1','H3','L1','L3','H','K'),(roles,z)
    assert m.resolve_antibody_chains({'H':'HEAVY','L':'LIGHT'},'H:L')[0:2]==('H','L')
    for roles in ['U:D','U:U','U']:
        try:m.resolve_antibody_chains(p,roles)
        except ValueError:pass
        else:raise AssertionError('should reject '+roles)
    try:m.resolve_antibody_chains({'U':'HEAVY','V':'HEAVY2'},'U:V')
    except ValueError:pass
    else:raise AssertionError('should reject two heavy chains')
    print('[PASS] role order-independent, H/L inferred from IMGT, antigen rejected, ambiguity rejected')
finally:m.number_cdr=orig
