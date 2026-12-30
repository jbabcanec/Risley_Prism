"""Choose the stronger of two independently derived second-face enclosures.

Both kernels cover the identical original scalar state domain. A rigorous
impossibility from either kernel suffices; otherwise either lower enclosure
is valid. The branch is only a computation strategy, never a native prior.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import later_partial_lower_v1 as legacy
import second_partial_Q2 as correlated
from native_direction_caps import ROOT,digest


def foundations(record,face=1,*,bits=80,target=F(10)):
    if face!=1 or F(target)!=10:raise ValueError('Second-face lower10 hybrid only')
    a=legacy.foundations(record,face,bits=bits,target=target)
    b=correlated.foundations(record,face,bits=bits,target=target)
    for field in ('original_prior','auxiliary_domain','output_strip_abs_upper'):
        if digest(a[field])!=digest(b[field]):raise ValueError('Different hybrid kernel domains')
    a['correlated_foundation_binding']=digest(b);a['source_hashes'].update(b['source_hashes'])
    a['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a['schema']='second_partial_lower10_hybrid_foundation.v1'
    return a


def enclosure(cell,face,R,*,bits=80):
    a=legacy.enclosure(cell,face,R,bits=bits)
    if a['kind']!='bounded' or a['partial_lower']>=10:return dict(a,kernel_route='legacy_inverse_first_ray')
    b=correlated.enclosure(cell,face,R,bits=bits)
    if b['kind']!='bounded' or b['partial_lower']>a['partial_lower']:return dict(b,kernel_route='correlated_Qbar2')
    return dict(a,kernel_route='legacy_inverse_first_ray')
