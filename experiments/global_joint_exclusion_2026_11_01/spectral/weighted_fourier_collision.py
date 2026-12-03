"""Conditional Fourier exclusions of signed near-collision speed regions.

All eight physical-order sign patterns are retained. Let Omega=s0*N0 and
|sj*Nj-Omega|<=delta,j=1,2, with Omega in a declared interval. A homogeneous
order-j Taylor polynomial has Fourier support |m|1<=j with matching parity.
Exact frequency intervals follow this correlated region without replacing
it by three independent speed intervals.

The finite Hann geometric numerator is retained: its old envelope is
multiplied by an upper bound on |sin(pi*n*v/20)|. This is valid before the
min(1,...) clipping, and only when no denominator pole is in the interval.
The whole-torus Taylor remainder is bounded using exact homotopy segments
and their integral-kernel masses. All complementary native regions remain.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib,sys

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import fourier_cell as fc
import sampled_sign_cones as sc
import anisotropic_torus_probe as probe
import anisotropic_weighted_tail as weighted
from risley_lattice.validated_arithmetic import DyadicContext


def hann_cap(interval,bin_index,count):
    lo,hi=map(fc.q,interval)
    if lo>hi or type(count) is not int or count<3 or type(bin_index) is not int or not 0<=bin_index<count:
        raise ValueError('Ordered frequency interval and valid finite Hann grid required')
    step=F(20,count);shift=step*bin_index
    distances=[fc.distance_to_alias_interval(lo-shift+s,hi-shift+s) for s in (F(0),step,-step)]
    if min(distances)==0:return F(1)
    middle=(lo+hi)/2;k=(middle/step).__floor__()
    radius=min(max(abs(lo-index*step),abs(hi-index*step)) for index in (k,k+1))
    numerator=min(F(1),F(22,7)*count*radius/20)
    raw=F(1000)*F(22,7)**2/(count**3*distances[0]*distances[1]*distances[2])
    return min(F(1),raw*numerator)


def frequency(m,signs,common,delta):
    coefficient=sum(a*b for a,b in zip(m,signs))
    radius=delta*(abs(m[1])+abs(m[2]))
    lo,hi=common
    return (coefficient*(lo if coefficient>=0 else hi)-radius,
            coefficient*(hi if coefficient>=0 else lo)+radius)


def certify(record,*,wedge_caps=(F(6),)*3,beam_sine_interval=(F(-1,10),F(1,10)),
            common_interval=(F(3,5),F(7,2)),delta=F(1,100),degree=8,segments=8,axis=0,bin_index=2,bits=96):
    y,eta=fc.record_contract(record)
    original_contract=sc.derive(record)
    caps=tuple(map(fc.q,wedge_caps));beam=tuple(map(fc.q,beam_sine_interval));common=tuple(map(fc.q,common_interval));delta=fc.q(delta)
    if len(caps)!=3 or any(not 0<a<=18 for a in caps):raise ValueError('Three positive native wedge caps<=18 required')
    if len(beam)!=2 or not -F(43,100)<=beam[0]<=beam[1]<=F(43,100):raise ValueError('Ordered outer native beam sine interval required')
    if len(common)!=2 or not 0<common[0]<=common[1]<=F(7,2) or not 0<=delta<=F(1,2):raise ValueError('Valid common-speed/deviation region required')
    if type(axis) is not int or axis not in (0,1) or type(bin_index) is not int or not 1<bin_index<len(y)-1:raise ValueError('Nonconstant Hann bin and axis required')
    if type(degree) is not int or not 1<=degree<=12 or type(segments) is not int or not 1<=segments<=32 or type(bits) is not int or not 64<=bits<=256:
        raise ValueError('Bounded degree, segment count and exact dyadic precision required')
    env=probe.envelope(caps,beam,degree,bits)
    tail=weighted.bound(caps,beam,degree,segments,bits)
    ctx=DyadicContext(bits);patterns=[]
    for signs in product((-1,1),repeat=3):
        rows=[];total=F(0)
        for j,C in enumerate(env['coefficient_sup_caps'][1:],1):
            square=sum((hann_cap(frequency(m,signs,common,delta),bin_index,len(y))**2 for m in fc.support(j)),F(0))
            factor=min(F(1),ctx.interval(square).sqrt().upper);term=C*factor;total+=term
            rows.append(dict(degree=j,coefficient_sup=C,squared_response_sum=square,
                multiplier_upper=factor,contribution_upper=term))
        patterns.append(dict(signs=signs,projected_polynomial_upper=total,contributions=rows))
    # Symmetry of the support was checked by explicit enumeration, rather
    # than assuming prism permutations are symmetries of the physical model.
    assert all(p['projected_polynomial_upper']==patterns[0]['projected_polynomial_upper'] for p in patterns)
    data=fc.observed_bin(y,axis,bin_index,bits,'hann')
    upper=max(p['projected_polynomial_upper'] for p in patterns)+tail['whole_torus_weighted_remainder_upper']+eta
    gap=data['modulus_lower']-upper
    files=(Path(__file__),Path(probe.__file__),Path(weighted.__file__),Path(fc.__file__),Path(sc.__file__),
        fc.ROOT/'risley_lattice/global_hardware_tail.py',fc.ROOT/'risley_lattice/validated_arithmetic.py',fc.ROOT/'risley_lattice/exact_prior.py')
    return dict(schema='weighted_fourier_signed_collision_region.v1',status='excluded' if gap>0 else 'unresolved',
        source_hashes={str(p.relative_to(fc.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        original_record_contract_binding=fc.digest(original_contract),
        record_binding=fc.digest(dict(y=y,eta=eta)),native_wedge_caps=caps,axis=axis,native_beam_index=14+axis,
        beam_sine_interval=beam,common_interval=common,signed_speed_deviation=delta,
        region='Intersection with original native prior: |axj|<=caps[j]; beam sine in declared interval; for some listed signs, Omega=s0*N0 in common interval and |sj*Nj-Omega|<=delta,j=1,2',
        sign_patterns=patterns,degree=degree,bits=bits,segments=segments,bin_index=bin_index,
        coefficient_envelope=env,weighted_tail=tail,observed_projection=data,pointwise_allowance=eta,
        compatible_projection_upper=upper,strict_exclusion_gap=gap,
        all_phases_glasses_geometry_source_ranges_retained=True,other_axis_beam_unrestricted=True,
        whole_torus_physicality_proved_for_declared_optical_cell=True,
        all_complementary_native_regions_retained=True,full_original_prior_excluded=False,
        candidate_or_generator_read=False,global_recovery_proved=False)


def verify(record,certificate):
    try:
        fresh=certify(record,wedge_caps=certificate['native_wedge_caps'],beam_sine_interval=certificate['beam_sine_interval'],
            common_interval=certificate['common_interval'],delta=certificate['signed_speed_deviation'],
            degree=certificate['degree'],segments=certificate['segments'],axis=certificate['axis'],
            bin_index=certificate['bin_index'],bits=certificate['bits'])
        return fc.digest(fresh)==fc.digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False
