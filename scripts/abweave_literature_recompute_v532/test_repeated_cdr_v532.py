#!/usr/bin/env python3
"""Regression: valid IMGT-derived CDR motif can occur more than once in VL."""
import math
import literature_metrics_v53 as m
h,l=m.HERCEPTIN_VH,m.HERCEPTIN_VL
h3,l1,l3='SRWGGDGFYAMDY','QDVNTA','QQHYTTPPT'
assert l.count(l1)==1
# A duplicated substring in VL must not invalidate IMGT-annotated CDRL1.
l_dup=l+l1
assert l_dup.count(l1)==2
ref=m.score_one(h,l,h3,l1,l3)
with_dup=m.score_one(h,l_dup,h3,l1,l3)
assert all(math.isfinite(x) for x in with_dup.values())
assert ref['lit_HIndex_L1']==with_dup['lit_HIndex_L1']
assert ref['lit_HISum']==with_dup['lit_HISum']
# Conversely a mismatched IMGT CDR must still be rejected.
try: m.score_one(h,l,h3,'WWWWWW',l3)
except ValueError as ex: assert 'absent' in str(ex)
else: raise AssertionError('missing CDR should have been rejected')
# Known zero-denominator should stop, not be imputed.
try: m.score_one(h,l+'FFFF',h3,'FFFF',l3)
except ValueError as ex: assert 'nonfinite' in str(ex)
else: raise AssertionError('zero Eisenberg denominator should be rejected')
print('[PASS] repeated L1 tolerated, missing CDR rejected, numerical results stable')
