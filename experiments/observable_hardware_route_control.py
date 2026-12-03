"""Exact algebra controls only: no optical observations or recovery fits."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fractions import Fraction as F
from math import isqrt,comb
from itertools import product
import sympy as S
from risley_lattice.observable_hardware_route import (
    hardware_observables,hardware_from_observables,source_and_wedge_prior_flags,
    last_pure_coefficients,GAIN_LOWER,TANGENT_OUTER,FLAT_UPSTREAM_POSITION_UPPER,
    enclose_hardware_from_observable_boxes,isolate_last_beam_tangent,last_quadratic_ratio,
    five_coordinate_hardware_enclosure,last_cubic_ratio)
from risley_lattice.constructive_preseed_release import _RationalJet as J
from risley_lattice.validated_arithmetic import DyadicContext


def sqrtq(x):
    x=F(x);a,b=isqrt(x.numerator),isqrt(x.denominator)
    assert a*a==x.numerator and b*b==x.denominator
    return F(a,b)


def exact_cubic(shape,axis):
    """Independent coefficient recurrence, with rational square-root bases."""
    v=[J.constant(x,3) for x in shape]
    air=v[10+axis];position=v[8+axis]+6*air/(1-air*air).sqrt()
    for i,(n,ell) in enumerate(zip(v[3:6],(v[7],v[7],v[6]))):
        sine=v[i]*J({tuple(int(j==i) for j in range(3)):1},3)
        cosine=(1-sine*sine).sqrt();B=(n*n-air*air).sqrt()
        tg=air/B;q=air*cosine+B*sine
        outgoing=air+(n*n-1)*sine/(B*cosine-air*sine+(1-q*q).sqrt())
        tout=outgoing/(1-outgoing*outgoing).sqrt();slope=sine/cosine
        position=(position+3*tg)*(1-slope*tout)/(1-slope*tg)+ell*tout
        air=outgoing
    return position.c


def symbolic_last_minor():
    a,n,d,x,y=S.symbols('a n d Cx Cy',real=True)
    c=n-1;K=n*n-n+1
    rows=[]
    for C,axis in ((x,0),(y,1)):
        values=(a*c*d,-a*a*c*C,a**3*c*d*K/2)
        beam=(-a*c*C/n,a*a*c*d*(3*n+1)/2,
              -a**3*c*C*(3*n-1+3/n)/2)
        rows.extend([[S.diff(value,z) for z in (a,n,d)]+
                     ([b,0] if axis==0 else [0,b])
                     for value,b in zip(values,beam)])
    matrix=S.Matrix(rows)
    determinant=S.factor(matrix[[0,1,3,4,5],:].det())
    target=-a**8*d*d*(x-y)*(x+y)*(n-2)*(n-1)**4*(3*n+1)/2
    assert S.cancel(determinant-target)==0
    return str(determinant)


def symbolic_last_snell_trace():
    """Generic univariate symbolic Snell trace, not a list of fixtures."""
    s,k,t,d,C=S.symbols('s k t d C');H=1+t*t
    def poly(v):return S.Poly(v,s)
    def mul(a,b):
        return poly(sum(S.cancel(a.nth(i)*b.nth(j))*s**(i+j)
                        for i in range(4) for j in range(4-i)))
    def inverse(a):
        values=[1/a.nth(0)]
        for j in range(1,4):
            values.append(S.cancel(-sum(a.nth(i)*values[j-i] for i in range(1,j+1))/a.nth(0)))
        return poly(sum(v*s**i for i,v in enumerate(values)))
    def root_one(a):
        assert a.nth(0)==1
        u=a-poly(1);u2=mul(u,u)
        return poly(1)+u/2-u2/8+mul(u2,u)/16
    cosine=poly(1-s*s/2)
    q=t*cosine+k*poly(s)
    root=root_one(poly(H)-mul(q,q))
    outgoing=poly(t)+mul(poly((k*k-1)*s),inverse(k*cosine-t*poly(s)+root))
    tangent=mul(outgoing,inverse(root_one(poly(H)-mul(outgoing,outgoing))))
    slope=poly(s+s**3/2)
    factor=mul(poly(1)-mul(slope,tangent),inverse(poly(1)-slope*t/k))
    position=(C-d*t)*factor+d*tangent
    expected=last_pure_coefficients(S.Integer(1),k,d,t,C)
    assert S.cancel(position.nth(0)-C)==0
    assert all(S.cancel(position.nth(i)-want)==0 for i,want in enumerate(expected,1))
    return dict(generic_last_interface_symbolic_trace_verified=True,
                formal_degree=3,independent_parameters=('k','t','d','C'),
                wedge_coefficient_homogeneity='Order j coefficient multiplies A3^j')


def beam_monotonicity_control():
    k,t,w=S.symbols('k t w');x,y,z=S.symbols('x y z')
    H=1+t*t
    f=(t*H*(3*k-1)/2-w*(H+t*t/k**2))/((k-1)*(H-w*t/k)**2)
    kp=(k*k-1)*t/(k*H)
    derivative=S.factor(S.diff(f,t)+S.diff(f,k)*kp-S.diff(f,w))
    numerator,denominator=S.fraction(derivative)
    expected_denominator=2*k*(k-1)*H*(k*H-t*w)**3
    assert S.cancel(denominator-expected_denominator)==0
    nw,dw=S.fraction(S.factor(S.diff(f,w)))
    assert S.cancel(dw-(k-1)*(k*H-t*w)**3)==0
    def bernstein(poly):
        p=S.Poly(S.expand(poly.subs({k:S.Rational(13,10)+S.Rational(7,10)*x,
                      t:S.Rational(7,15)*y,w:z-S.Rational(1,2)})),x,y,z)
        degree=tuple(p.degree(v) for v in (x,y,z))
        coefficients=[sum(c*S.prod(S.Rational(comb(i,j),comb(dd,j))
                         for i,j,dd in zip(ijk,power,degree))
                         for power,c in p.terms() if all(j<=i for i,j in zip(ijk,power)))
                      for ijk in product(*(range(d+1) for d in degree))]
        assert min(coefficients)>0
        return dict(degree=degree,coefficient_count=len(coefficients),
                    minimum_coefficient=F(min(coefficients)))
    assert S.cancel(derivative.subs({t:-t,w:-w})-derivative)==0
    assert S.cancel(S.diff(f,w).subs({t:-t,w:-w})-S.diff(f,w))==0
    slope=bernstein(numerator-S.Rational(3,20)*denominator)
    constant_negative=bernstein(-nw)
    constant_lower=bernstein(5*dw+nw)
    g=(H*(k*k-k+1+t*t*k*(5*k-3))-w*t*(H*(3*k-1)+(2*H+1)/k+2*t*t/k**3))/(
                2*(k-1)**2*(H-w*t/k)**3)
    gt=S.diff(g,t)+S.diff(g,k)*kp-S.diff(g,w)
    K=S.factor((2*g+(w+t)*S.diff(g,w))*derivative-gt*(f+(w+t)*S.diff(f,w)))
    nk,dk=S.fraction(K)
    assert S.cancel(dk-4*k*(k-1)**3*H*(k*H-t*w)**6)==0
    distance_positive=bernstein(nk)
    n2,d2=S.fraction(S.factor(K-2*derivative))
    assert S.cancel(d2-dk)==0
    distance_slope=bernstein(n2)
    assert S.cancel(K.subs({t:-t,w:-w})-K)==0
    assert F(181,100)**2+(F(181,100)**2-1)*TANGENT_OUTER**2<4
    assert F(13,10)-F(1,2)*TANGENT_OUTER>0
    return dict(slope_times_distance_strict_lower=F(3,20),
                slope_full_prior_lower=F(3,4000),
                negative_constant_derivative_times_distance_squared_strict_upper=F(5),
                slope_bernstein=slope,constant_negative_bernstein=constant_negative,
                constant_lower_bernstein=constant_lower,
                distance_along_fixed_ratio_positive_bernstein=distance_positive,
                distance_along_fixed_ratio_slope_bernstein=distance_slope,
                negative_cubic_ratio_distance_slope_times_distance_cubed_strict_lower=F(2),
                connectedness_of_admissible_distance_root_branch_proved=False,
                reduced_domain=dict(k=(F(13,10),F(2)),t=(F(0),F(7,15)),w=(-F(1,2),F(1,2))),
                negative_t_domain_by_exact_simultaneous_sign_symmetry=True)


def main():
    ctx=DyadicContext(128)
    sine,cosine=ctx.sincos_turns(F(25,360))
    assert (sine/cosine).upper<TANGENT_OUTER
    wedge_sine,_=ctx.sincos_turns(F(18,360))
    assert wedge_sine.upper<F(31,100)
    ratio_squared=F(4900,41406)
    assert ratio_squared<F(69,200)**2
    assert F(5)+36*TANGENT_OUTER+9*F(69,200)==FLAT_UPSTREAM_POSITION_UPPER<25
    assert F(3,10)*(50-F(25)*TANGENT_OUTER/F(13,10))==GAIN_LOWER

    sigma=F(5,13)
    glasses=tuple((r*r+sigma*sigma)/(2*r) for r in (F(11,4),F(3),F(13,4)))
    assert all(F(13,10)<=n<=F(18,10) for n in glasses)
    fixtures=[]
    full_free_prior=[(F(13,10),F(181,100))]*3+[(F(50),F(200)),(F(2),F(15))]+[(-TANGENT_OUTER,TANGENT_OUTER)]*2
    for index,(d,g,px,py,bx,by,A) in enumerate((
        (50,2,-5,5,sigma,-sigma,(F(1,4),F(-1,5),F(3,10))),
        (200,15,5,-5,-sigma,sigma,(F(-3,10),F(1,4),F(1,5))),
        (100,6,0,0,sigma,F(0),(F(1,5),F(2,9),F(-1,7))),
        (50,15,5,5,F(0),sigma,(F(0),F(1,5),F(-1,4))),
        (200,2,-5,-5,F(0),F(0),(F(1,4),F(0),F(0))),
        (100,6,2,3,F(0),F(0),(F(1,5),F(2,9),F(-1,7))),
        (100,6,2,-2,sigma,sigma,(F(0),F(0),F(0))),
    )):
        shape=tuple(map(F,A+glasses+(d,g,px,py,bx,by)))
        obs=hardware_observables(shape,sqrt=sqrtq)
        reconstructed=hardware_from_observables(obs['constants'],obs['linears'][0],
                                               obs['free_coordinates'],sqrt=sqrtq)
        assert reconstructed['shape']==shape
        assert reconstructed['predicted_linears_y']==obs['linears'][1]
        enclosure=enclose_hardware_from_observable_boxes(
            [(v-F(1,10**5),v+F(1,10**5)) for v in obs['constants']],
            [(v-F(1,10**5),v+F(1,10**5)) for v in obs['linears'][0]],
            full_free_prior)
        assert enclosure['feasible_possible']
        assert all(lo<=v<=hi for v,(lo,hi) in zip(shape,enclosure['shape_intervals']))
        flags=source_and_wedge_prior_flags(reconstructed)
        assert all(flags[k] for k in ('in_source_geometry_beam_outer_prior',
                   'wedge_sines_in_native_outer_enlargement','every_gain_at_least_global_lower'))
        last_values=[]
        for axis in range(2):
            poly=exact_cubic(shape,axis)
            assert poly.get((0,0,0),F(0))==obs['constants'][axis]
            for i in range(3):
                power=tuple(int(j==i) for j in range(3))
                assert poly.get(power,F(0))==obs['linears'][axis][i]
            k=reconstructed['axes'][axis]['effective_indices'][2]
            last=last_pure_coefficients(shape[2],k,shape[6],
                        obs['free_coordinates'][5+axis],obs['constants'][axis])
            assert last==tuple(poly.get((0,0,j),F(0)) for j in (1,2,3))
            last_values.append(last)
            if shape[2]:
                ratio=last[1]/(last[0]*last[0]);true_t=obs['free_coordinates'][5+axis]
                assert last_quadratic_ratio(shape[5],shape[6],true_t,
                                            obs['constants'][axis],sqrt=sqrtq)==ratio
                assert last_cubic_ratio(shape[5],shape[6],true_t,
                                            obs['constants'][axis],sqrt=sqrtq)==last[2]/last[0]**3
                isolated=isolate_last_beam_tangent(shape[5],shape[6],obs['constants'][axis],ratio)
                assert isolated['root_possible'] and isolated['width_target_met']
                assert isolated['existence_certified'] and isolated['unique_if_exists']
                assert isolated['root_interval'][0]<=true_t<=isolated['root_interval'][1]
        if shape[2]:
            five=five_coordinate_hardware_enclosure(obs['constants'],obs['linears'][0],
                obs['linears'][1][2],[value[1] for value in last_values],obs['free_coordinates'][:5])
            assert five['feasible_possible']
            assert all(lo<=v<=hi for v,(lo,hi) in zip(shape,five['enclosure']['shape_intervals']))
        fixtures.append(dict(index=index,shape=shape,roundtrip_exact=True,
                             exact_cubic_identities=True,zero_wedges=sum(a==0 for a in A),
                             full_prior_interval_fiber_contains_truth=True,
                             coefficient_interval_radius=F(1,10**5)))

    exclusion=enclose_hardware_from_observable_boxes([(F(1000),F(1001))]*2,
                        [(F(1),F(2))]*3,full_free_prior)
    assert not exclusion['feasible_possible']

    output=dict(scope='Exact flat Taylor observable chart over original hardware prior',
                free_dimension=7,eliminated_dimension=5,global_gain_lower=GAIN_LOWER,
                tangent_outer=TANGENT_OUTER,upstream_position_outer=FLAT_UPSTREAM_POSITION_UPPER,
                exact_fixtures=fixtures,last_pure_normal_rank5_minor=symbolic_last_minor(),
                interval_fiber_uses_no_local_center=True,impossible_constant_box_excluded=True,
                global_beam_monotonicity=beam_monotonicity_control(),
                symbolic_snell_last_coefficients=symbolic_last_snell_trace(),
                nonzero_last_wedge_beam_roots_isolated_without_local_start=True,
                nonzero_last_wedge_remaining_free_dimension=5,
                rank5_requires='A3 nonzero and Cx squared unequal Cy squared; normal beam',
                finite_record_coefficient_extraction_proved=False,
                broad_noisy_compatibility_solver_proved=False,optical_record_evaluations=0)
    files=('risley_lattice/observable_hardware_route.py',
           'experiments/observable_hardware_route_control.py')
    output['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    out=ROOT/'experiments/results/observable_hardware_route_2026_09_22/control.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(output,indent=2,default=lambda x:str(x) if isinstance(x,F) else x)+'\n')
    print(json.dumps(dict(passed=True,exact_fixtures=len(fixtures),gain_lower=float(GAIN_LOWER),
                          free_dimension=7,optical_record_evaluations=0)))


if __name__=='__main__':main()
