"""Exact monotone inverse enclosures from real amplitudes to native degrees.

The grid is only a library of proved angle endpoints. Unknown angles remain
continuous. A lower amplitude bound L/Q permits every angle a for which
sin(a)>=L/Q; choose a grid angle whose sine UPPER bound is <=L/Q. Upper
amplitude bounds use the sine LOWER bound. The original18degree endpoint is
always valid as an outer endpoint, including when ceil(Q*sin18)>Q*sin18.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json
import numpy as np
from native_direction_caps import ROOT,HERE,plain,digest
from risley_lattice.validated_arithmetic import DyadicContext
Q=2**30;DENOMINATOR=128;END=18*DENOMINATOR
_VERIFIED_GRIDS=set()


def grid():
    ctx=DyadicContext(128);rows=[]
    for k in range(END+1):
        if k==0:lo=hi=0
        else:
            interval=ctx.sincos_turns(F(k,360*DENOMINATOR))[0]
            lower=interval.lower*Q;upper=interval.upper*Q
            lo=lower.numerator//lower.denominator;hi=-((-upper.numerator)//upper.denominator)
        rows.append((lo,hi))
    if any(a[0]>b[0] or a[1]>b[1] for a,b in zip(rows,rows[1:])):raise ValueError('Sine grid monotonicity failed')
    return dict(schema='exact_native_amplitude_angle_grid.v2',degree_denominator=DENOMINATOR,maximum_native_degree=18,
        fixed_scale=Q,bits=128,sine_integer_enclosures=rows,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'risley_lattice/validated_arithmetic.py')},
        unknown_angles_are_continuous=True,global_recovery_proved=False)


def degree_indices(amplitude_lowers,amplitude_uppers,proof):
    for name,value in proof.get('source_hashes',{}).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:raise ValueError('Changed amplitude grid source')
    key=digest(proof)
    if key not in _VERIFIED_GRIDS:
        if not verify(proof):raise ValueError('Amplitude grid failed exact replay')
        _VERIFIED_GRIDS.add(key)
    if proof['schema']!='exact_native_amplitude_angle_grid.v2' or proof['degree_denominator']!=DENOMINATOR or proof['fixed_scale']!=Q:raise ValueError('Wrong amplitude grid contract')
    values=np.asarray(proof['sine_integer_enclosures'],dtype=np.int64)
    if values.shape!=(END+1,2) or np.any(values[:,0]>values[:,1]) or np.any(values[1:]<values[:-1]):raise ValueError('Malformed sine grid')
    lo=np.asarray(amplitude_lowers);hi=np.asarray(amplitude_uppers)
    if lo.dtype.kind not in 'iu' or hi.dtype.kind not in 'iu':raise ValueError('Integer amplitude endpoints required without truncation')
    if lo.shape!=hi.shape or np.any(lo<0) or np.any(lo>hi) or np.any(hi>values[-1,1]):raise ValueError('Invalid native amplitude interval')
    lo=lo.astype(np.int64);hi=hi.astype(np.int64)
    first=np.searchsorted(values[:,1],lo,side='right')-1
    last=np.minimum(END,np.searchsorted(values[:,0],hi,side='left'))
    if np.any(first<0) or np.any(first>last):raise ValueError('Invalid native angle enclosure')
    return first,last


def verify(proof):
    try:return digest(grid())==digest(proof)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    result=grid();out=HERE/'native_amplitude_angle_grid_v2.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps(dict(status='EXACT_GRID_CREATED',entries=END+1,sha256=hashlib.sha256(out.read_bytes()).hexdigest())))
