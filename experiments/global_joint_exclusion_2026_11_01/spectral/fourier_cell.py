"""Rigorous finite-record Fourier necessities on explicitly retained optical cells.

This is an exclusion test, never a fit, existence test, or full-prior recovery.
The optical cell restricts wedge-sine magnitudes and one beam sine; all other
native coordinates, signed wedges, phases, and physical order remain free.
The complement of a tested cell must be retained by a global solver.

Proof: scale all effective face sines by tau. The degree-j coefficient P_j
is homogeneous in the three rotor values. On their full cube its modulus is
at most C_j, as enclosed by exact dyadic Taylor algebra at tau=0. Hence its
torus Fourier coefficients have squared sum <= C_j^2, with support
|m|_1<=j and |m|_1=j mod2. The whole-homotopy derivative bound gives the
uniform degree-d remainder rho, including all optical branch guards.

For the normalized record DFT at nonzero bin ell, the constant is annihilated.
Each other Fourier column has response D_n(m.N-20ell/n). A speed CELL gives
an exact rational interval for m.N. The geometric sum and
|sin(pi*x)|>=2 dist(x,Z) imply |D_n(v)|<=min(1,10/(n dist(v,20Z))).
Cauchy-Schwarz and Parseval bound the jth projected contribution by
C_j sqrt(sum_m bound(D_n)^2); the independent sup bound C_j is also valid.
The observed DFT modulus lower bound must not exceed their sum +rho+eta.
All 200 errors share their actual pointwise eta; no statistical premise.

The optional periodic Hann weights are nonnegative and sum exactly to one.
Their response H_n(v)=D_n(v)-[D_n(v+20/n)+D_n(v-20/n)]/2 retains the
geometric-sum cancellation before absolute values, giving cubic off-band
decay. They annihilate a constant at bins other than0,+/-1. The same weights
at bin0 give the exact DC interval used for a sound iterative beam cut.
"""
from fractions import Fraction as F
from functools import lru_cache
from copy import deepcopy
from itertools import product
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.global_hardware_tail import _axis_with_margins, uniform_hardware_tail
from risley_lattice.validated_arithmetic import DyadicContext, _FormalSeries
from risley_lattice.exact_prior import export_prior


def q(x):
    if isinstance(x,bool) or not isinstance(x,(int,float,F)):
        raise ValueError('Finite stored scalar or exact rational required')
    return F(x)


def digest(value):
    def encode(x):
        if isinstance(x,F):return {'numerator':x.numerator,'denominator':x.denominator}
        raise TypeError('Unserializable contract value')
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
        default=encode).encode()).hexdigest()


def source_hashes():
    files=(Path(__file__),ROOT/'risley_lattice/global_hardware_tail.py',
           ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def record_contract(record):
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':
        raise ValueError('Independent-axis ideal k/20 record required')
    y=tuple(tuple(q(x) for x in row) for row in record['positions'])
    if len(y)<2 or any(len(row)!=2 for row in y):
        raise ValueError('At least two complete finite coordinate rows required')
    eta=q(record['eta'])
    if eta<0:raise ValueError('Nonnegative pointwise allowance required')
    return y,eta


@lru_cache(maxsize=128)
def _optical_envelope(wedge_sine_cap,beam_sine_lower=F(-43,100),
                     beam_sine_upper=F(43,100),degree=4,bits=96):
    a,blo,bhi=map(q,(wedge_sine_cap,beam_sine_lower,beam_sine_upper))
    if not 0<a<=F(1,3) or not -F(43,100)<=blo<=bhi<=F(43,100):
        raise ValueError('Invalid retained optical cell')
    if type(degree) is not int or not 1<=degree<=32:
        raise ValueError('Polynomial degree must be1..32')
    ctx=DyadicContext(bits);I=ctx.interval
    # Decimal1.3 is outward of the original stored lower endpoint; the actual
    # binary64 upper endpoint is preserved. Other intervals are native ones.
    shape=([I(-a,a)]*3+[I(F(13,10),F(1.8))]*3+
           [I(50,200),I(2,15)]+[I(-5,5)]*2+[I(blo,bhi)]*2)
    tail=uniform_hardware_tail(shape,polynomial_degree=degree)
    zero=_FormalSeries([I(0)]*(degree+1))
    tau=_FormalSeries([I(0),I(1)]+[I(0)]*(degree-1))
    margins={}
    value=_axis_with_margins([zero.constant(x) for x in shape],
        [zero.constant(I(-1,1)) for _ in range(3)],tau,0,margins)
    return dict(wedge_sine_cap=a,beam_sine_interval=(blo,bhi),degree=degree,bits=bits,
        coefficient_sup_caps=tuple(max(abs(c.lower),abs(c.upper)) for c in value.coefficients),
        remainder_upper=tail['maximum_remainder_upper'],
        whole_homotopy_margins=tail['physical_margins'],
        shape_outer_box=tuple((x.lower,x.upper) for x in shape),
        prior_profile='original_binary64',all_other_native_parameters_free=True,
        all_phases_and_wedge_signs_retained=True,
        applies_only_to_declared_optical_cell=True)


def optical_envelope(*args,**kwargs):
    # A returned certificate must not be able to poison cached proof state.
    return deepcopy(_optical_envelope(*args,**kwargs))


@lru_cache(maxsize=32)
def support(degree):
    return tuple(m for m in product(range(-degree,degree+1),repeat=3)
        if sum(map(abs,m))<=degree and (sum(map(abs,m))-degree)%2==0)


def frequency_interval(m,speed_cell):
    return (sum((c*(a if c>=0 else b) for c,(a,b) in zip(m,speed_cell)),F(0)),
            sum((c*(b if c>=0 else a) for c,(a,b) in zip(m,speed_cell)),F(0)))


def distance_to_alias_interval(lo,hi):
    """Exact distance of an interval from the lattice20Z."""
    k=(lo/F(20)).__ceil__()
    if 20*k<=hi:return F(0)
    return min(lo-20*(k-1),20*k-hi)


def dirichlet_cap(interval,bin_index,count,window='rectangular'):
    lo,hi=interval
    if window not in ('rectangular','hann'):raise ValueError('Unknown window')
    if lo==hi==0:
        if bin_index==0:return F(1)
        if window=='hann' and bin_index in (1,count-1):return F(1,2)
        return F(0)  # exact DC response on the finite periodic grid
    shift=F(20*bin_index,count)
    if window=='rectangular':
        dist=distance_to_alias_interval(lo-shift,hi-shift)
        return F(1) if dist==0 else min(F(1),F(10,count)/dist)
    # H=D(v)-[D(v+20/n)+D(v-20/n)]/2. Preserve cancellation:
    # bracket numerator=(1-cos(2pi/n))*z*(1+z). This gives
    # |H| <= pi^2/(n^3 prod |sin(pi*(v+s)/20)|), s=0,+/-20/n.
    distances=[distance_to_alias_interval(lo-shift+s,hi-shift+s)
               for s in (F(0),F(20,count),-F(20,count))]
    if min(distances)==0:return F(1)
    return min(F(1),F(1000)*F(22,7)**2/(count**3*distances[0]*distances[1]*distances[2]))


@lru_cache(maxsize=4096)
def trig(k,count,bin_index,bits):
    return DyadicContext(bits).sincos_turns(F(k*bin_index,count))


def observed_bin(y,axis,bin_index,bits=96,window='rectangular'):
    n=len(y)
    if type(axis) is not int or axis not in (0,1) or type(bin_index) is not int or not 0<=bin_index<n:
        raise ValueError('Valid axis and DFT bin required')
    if window not in ('rectangular','hann') or (window=='hann' and n<3):
        raise ValueError('Valid window with enough samples required')
    ctx=DyadicContext(bits);real=imag=ctx.interval(0)
    for k,row in enumerate(y):
        sn,cs=trig(k,n,bin_index,bits)
        weight=ctx.interval(1) if window=='rectangular' else 1-trig(k,n,1,bits)[1]
        real+=row[axis]*weight*cs;imag-=row[axis]*weight*sn
    real/=n;imag/=n
    def abs_lower(v):return F(0) if v.lower<=0<=v.upper else min(abs(v.lower),abs(v.upper))
    # Positive lower squares are exact; sqrt itself rounds outward.
    lower=ctx.interval(abs_lower(real)**2+abs_lower(imag)**2).sqrt().lower
    return dict(real=(real.lower,real.upper),imag=(imag.lower,imag.upper),modulus_lower=lower)


def polynomial_projection(env,cell,bin_index,count,window,bits):
    ctx=DyadicContext(bits);caps=[];projection_upper=F(0)
    for j,C in enumerate(env['coefficient_sup_caps'][1:],1):
        squared=sum((dirichlet_cap(frequency_interval(m,cell),bin_index,count,window)**2
                     for m in support(j)),F(0))
        multiplier=min(F(1),ctx.interval(squared).sqrt().upper)
        bound=C*multiplier;projection_upper+=bound
        caps.append(dict(degree=j,support_count=len(support(j)),dirichlet_squared_sum=squared,
                         multiplier_upper=multiplier,contribution_upper=bound))
    return projection_upper,caps


def certify(record,speed_cell,*,wedge_sine_cap,beam_sine_interval=(F(-43,100),F(43,100)),
            axis=0,bin_index=2,degree=4,bits=96,window='hann',mean_iterations=0):
    y,eta=record_contract(record)
    cell=tuple(tuple(map(q,p)) for p in speed_cell)
    if len(cell)!=3 or any(len(p)!=2 or not F(-7,2)<=p[0]<=p[1]<=F(7,2) for p in cell):
        raise ValueError('Three ordered original-prior speed intervals required')
    if len(beam_sine_interval)!=2:raise ValueError('One beam sine interval required')
    if bin_index==0 or (window=='hann' and bin_index in (1,len(y)-1)):
        raise ValueError('Selected projection must annihilate the unknown constant exactly')
    if type(mean_iterations) is not int or not 0<=mean_iterations<=16:
        raise ValueError('Mean contraction iteration budget must be0..16')
    initial_beam=tuple(map(q,beam_sine_interval));retained=initial_beam
    mean=observed_bin(y,axis,0,bits,window);history=[]
    # At flat wedges C0=p+s*L(s), with L(s)>=(6+2g+d)+9/n_max.
    # Thus C0>=-5+Lmin*s for s>=0, and <=5+Lmin*s for s<=0.
    # Weighted means of every other homogeneous order have proved envelopes.
    lever_min=F(60)+9/F(1.8)
    for iteration in range(mean_iterations):
        env=optical_envelope(q(wedge_sine_cap),*retained,degree,bits)
        nuisance,_=polynomial_projection(env,cell,0,len(y),window,bits)
        error=nuisance+env['remainder_upper']+eta
        allowed=(max(retained[0],min(F(0),(mean['real'][0]-error-5)/lever_min)),
                 min(retained[1],max(F(0),(mean['real'][1]+error+5)/lever_min)))
        history.append(dict(input_beam_sine_interval=retained,mean_remainder_upper=error,
                            output_beam_sine_interval=allowed))
        if allowed[0]>allowed[1]:raise ArithmeticError('Mean proved empty optical cell')
        if allowed==retained:break
        # Outward dyadic32 avoids iterative rational denominator growth.
        c=DyadicContext(32).interval(*allowed);retained=(max(retained[0],c.lower),min(retained[1],c.upper))
    env=optical_envelope(q(wedge_sine_cap),*retained,degree,bits)
    data=observed_bin(y,axis,bin_index,bits,window)
    projection_upper,caps=polynomial_projection(env,cell,bin_index,len(y),window,bits)
    upper=projection_upper+env['remainder_upper']+eta
    gap=data['modulus_lower']-upper
    return dict(schema='conditional_optical_fourier_cell.v1',
        status='excluded' if gap>0 else 'unresolved',strict_gap=gap,
        speed_cell=cell,optical_envelope=env,axis=axis,bin_index=bin_index,
        initial_beam_sine_interval=initial_beam,window=window,mean_iterations=mean_iterations,
        mean_contraction_history=history,weighted_observed_mean=mean,flat_lever_lower=lever_min,
        sample_count=len(y),pointwise_allowance=eta,observed_projection=data,
        projected_polynomial_upper=projection_upper,compatible_projection_upper=upper,
        degree_contributions=caps,record_binding=digest(dict(y=y,eta=eta)),
        source_hashes=source_hashes(),original_prior_binding=digest(export_prior()),
        full_original_prior_excluded=False,global_recovery_proved=False,
        exact_clock='k/20',sampling_noise='per-coordinate deterministic sup',
        complement_status='retained unresolved; optical cell restrictions are necessary scope')


def verify(record,certificate):
    try:
        e=certificate['optical_envelope']
        rebuilt=certify(record,certificate['speed_cell'],wedge_sine_cap=e['wedge_sine_cap'],
            beam_sine_interval=certificate['initial_beam_sine_interval'],axis=certificate['axis'],
            bin_index=certificate['bin_index'],degree=e['degree'],bits=e['bits'],
            window=certificate['window'],mean_iterations=certificate['mean_iterations'])
        return digest(rebuilt)==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False
