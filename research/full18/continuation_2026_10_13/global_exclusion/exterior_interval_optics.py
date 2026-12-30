"""Arbitrary native boxes for one exterior exclusion, using the exact circuit.

The October 12 engine remains unchanged. This module reuses only its interval
and AD primitives and output flattener, then explicitly instantiates the same
coupled Snell/traversal circuit at a different exact-dyadic center.

The closed box is (center + [-1/1000,1/1000]^18) intersected with the original
closed native prior. Rational comparisons establish prior containment even
at boundary faces; outward optical input enclosures may extend a few ulps.
Derivatives are always with respect to x in F(center+x/1000).
"""
from fractions import Fraction
from pathlib import Path
import sys
import time
import numpy as np
import mpmath as mp

ROOT=Path(__file__).resolve().parent
CERT=ROOT.parent.parent/'continuation_2026_10_12'/'curvature_certificate'
sys.path.insert(0,str(CERT))
from interval_optics import Interval,Jet,_flatten,COORDINATES,SAMPLES

PRIOR=[('-3.5','3.5')]*3+[('-18','18')]*6+[('1.3','1.8')]*3
PRIOR += [('-25','25')]*2+[('-5','5')]*2+[('2','15'),('50','200')]


def fraction_record(value):
    return {'numerator':value.numerator,'denominator':value.denominator}


def rational_interval(low,high):
    a=Interval.mp(mp.iv.mpf(low.numerator)/low.denominator)
    b=Interval.mp(mp.iv.mpf(high.numerator)/high.denominator)
    return Interval(a.lo,b.hi)


def exact_box(theta,radius=Fraction(1,1000)):
    radius=Fraction(radius)
    if radius<0:raise ValueError('negative radius')
    centers=[Fraction(float(v)) for v in theta]
    if len(centers)!=18:raise ValueError('expected eighteen native coordinates')
    endpoints=[];records=[]
    for coord,c,(low,high) in zip(COORDINATES,centers,PRIOR):
        low,high=Fraction(low),Fraction(high)
        if not low<=c<=high:raise ValueError(f'center outside original prior: {coord}')
        left,right=max(c-radius,low),min(c+radius,high)
        assert left<=c<=right and low<=left<=right<=high
        endpoints.append((left,right))
        records.append({'coordinate':coord,'center':fraction_record(c),
                        'lower':fraction_record(left),'upper':fraction_record(right),
                        'prior_lower':fraction_record(low),'prior_upper':fraction_record(high),
                        'clipped_lower':left!=c-radius,'clipped_upper':right!=c+radius})
    return centers,endpoints,records


def evaluate_exterior(theta,radius=Fraction(1,1000)):
    started=time.perf_counter();mp.iv.dps=70
    centers,endpoints,records=exact_box(theta,radius)
    boxes=[rational_interval(lo,hi) for lo,hi in endpoints]
    scale=Interval.mp(mp.iv.mpf(1)/1000)
    params=[Jet.variable(v,i,scale) for i,v in enumerate(boxes)]
    deg=Interval.mp(mp.iv.pi/180);pi2=Interval.mp(2*mp.iv.pi)
    timebounds=[Interval.mp(mp.iv.mpf(k)/20) for k in range(SAMPLES)]
    times=Interval(np.array([v.lo for v in timebounds]),np.array([v.hi for v in timebounds]))
    N,wedges,phi,n=params[:3],params[3:6],params[6:9],params[9:12]
    t=[(v*deg).tan() for v in params[12:14]]
    b,g,d=params[14:16],params[16],params[17]
    rho=t[0].square()+t[1].square();Q=1+rho;nsq=[v.square() for v in n]
    X=t[:];p=[b[a]+6*t[a] for a in range(2)]
    incoming_Z=Jet.constant(1);guards={}
    def guard(name,value,prism):
        vals=value.value if isinstance(value,Jet) else value
        index=int(np.argmin(vals.lo));low=float(vals.lo[index])
        if not low>0:raise ArithmeticError(f'guard {name} fails at sample{index},prism{prism}: {low}')
        if name not in guards or low<guards[name]['lower']:
            guards[name]={'lower':low,'sample':index,'prism':prism}
    for j in range(3):
        angle=N[j]*pi2*times+phi[j]*deg;tilt=(wedges[j]*deg).tan()
        u=[tilt*angle.cos(),tilt*angle.sin()];Dj=1+tilt.square()
        rad=nsq[j]+(nsq[j]-1)*rho if j==0 else nsq[j]*Q-X[0].square()-X[1].square()
        guard('glass_radicand_scaled',rad,j+1)
        H=rad.sqrt();P=H-u[0]*X[0]-u[1]*X[1]
        guard('incoming_normal_scaled_numerator',P,j+1)
        Delta=P.square()-Dj*(nsq[j]-1)*Q
        guard('exit_discriminant_scaled',Delta,j+1)
        E=Delta.sqrt();c=(nsq[j]-1)*Q/(P+E);Z=H-c
        Xn=[X[a]+u[a]*c for a in range(2)]
        A=3+u[0]*p[0]+u[1]*p[1]
        pe=[p[a]+X[a]*A/P for a in range(2)]
        ell=g if j<2 else d;ext=ell-u[0]*pe[0]-u[1]*pe[1]
        q,dj,nn=Q.value,Dj.value,n[j].value
        values={
            'wedge_sqrt_radicand':1/dj,
            'incoming_air_axial_scaled':incoming_Z.value,
            'glass_radicand_unit_incident':rad.value/q,
            'incoming_glass_unit_normal_projection':P.value/(nn*(q*dj).sqrt()),
            'exit_discriminant_unit_ray_unnormalized_normal':Delta.value/q,
            'exit_snell_unit_normal_radicand':Delta.value/(q*dj),
            'outgoing_axial_scaled':Z.value,'outgoing_axial_unit':Z.value/q.sqrt(),
            'outgoing_normal_scaled_numerator':E.value,
            'outgoing_unit_ray_unnormalized_normal':E.value/q.sqrt(),
            'outgoing_unit_normal_projection':E.value/(q*dj).sqrt(),
            'internal_traversal_numerator':A.value,
            'internal_axial_travel':H.value*A.value/P.value,
            'external_axial_travel':ext.value,'exit_intersection_denominator':P.value/H.value,
        }
        for key,value in values.items():guard(key,value,j+1)
        p=[pe[a]+Xn[a]*ext/Z for a in range(2)];X,incoming_Z=Xn,Z
    result={name:_flatten(p,name) for name in ('value','jac','hess')}
    for name in ('value','jac','hess'):
        a=result[name]
        assert np.all(np.isfinite(a.lo)) and np.all(np.isfinite(a.hi))
        assert np.all(a.lo<=a.hi)
    assert np.all(result['hess'].lo[:,14:,14:]==0)
    assert np.all(result['hess'].hi[:,14:,14:]==0)
    result.update(guards=guards,native_box=records,prior_containment_exact=True,
                  normalized_derivative_scale='exact 1/1000',elapsed_seconds=time.perf_counter()-started)
    return result
