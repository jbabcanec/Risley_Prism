"""Outward compact symmetric fourth optical jets at the unchanged center.

Raw derivatives, not Taylor coefficients; each sorted quartet occurs once.
The first three derivatives reuse interval_third.Jet3, and fourth derivatives
follow the complete set-partition product/composition rules.  No finite
differences, altered box, or recovery experiment enters these enclosures.
"""
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import time

import mpmath as mp
import numpy as np
from interval_optics import Interval, exact_inputs, COORDINATES, D, SAMPLES
from interval_third import Jet3, TRIPLES

QUARTETS = np.array(list(combinations_with_replacement(range(D), 4)), dtype=int)
N4 = len(QUARTETS)
TRIPLE_LOOKUP = {tuple(t): i for i,t in enumerate(TRIPLES)}
OMIT_T = [np.array([TRIPLE_LOOKUP[tuple(np.delete(q, i))] for q in QUARTETS]) for i in range(4)]
PAIRS = list(combinations(range(4), 2))
MATCHINGS = [((0,1),(2,3)), ((0,2),(1,3)), ((0,3),(1,2))]
MULTIPLICITY = np.array([math.factorial(4)//math.prod(math.factorial(v) for v in Counter(q).values())
                         for q in QUARTETS])


@dataclass(frozen=True)
class Jet4(Jet3):
    fourth: Interval

    @staticmethod
    def constant(value):
        a = Jet3.constant(value)
        return Jet4(a.value,a.jac,a.hess,a.third,Interval.point(np.zeros((SAMPLES,N4))))

    @staticmethod
    def variable(value,axis,scale):
        a=Jet3.variable(value,axis,scale)
        return Jet4(a.value,a.jac,a.hess,a.third,Interval.point(np.zeros((SAMPLES,N4))))

    @staticmethod
    def coerce(other):
        return other if isinstance(other,Jet4) else Jet4.constant(other)

    @staticmethod
    def wrap(base,fourth):
        return Jet4(base.value,base.jac,base.hess,base.third,fourth)

    def __neg__(self):
        return self.wrap(Jet3.__neg__(self),-self.fourth)

    def __add__(self,other):
        other=Jet4.coerce(other)
        return self.wrap(Jet3.__add__(self,other),self.fourth+other.fourth)

    __radd__=__add__

    def __sub__(self,other):
        return self+-Jet4.coerce(other)

    def __rsub__(self,other):
        return Jet4.coerce(other)+-self

    def __mul__(self,other):
        other=Jet4.coerce(other)
        fourth=self.fourth*other.value[:,None]+other.fourth*self.value[:,None]
        for i in range(4):
            j=QUARTETS[:,i]
            fourth=fourth+self.third[:,OMIT_T[i]]*other.jac[:,j]+other.third[:,OMIT_T[i]]*self.jac[:,j]
        for left,right in MATCHINGS:
            i,j=QUARTETS[:,left[0]],QUARTETS[:,left[1]]
            k,l=QUARTETS[:,right[0]],QUARTETS[:,right[1]]
            fourth=fourth+self.hess[:,i,j]*other.hess[:,k,l]+other.hess[:,i,j]*self.hess[:,k,l]
        return self.wrap(Jet3.__mul__(self,other),fourth)

    __rmul__=__mul__

    def unary(self,value,first,second,third,fourth):
        s31=Interval.point(np.zeros((SAMPLES,N4)))
        s22=Interval.point(np.zeros((SAMPLES,N4)))
        s211=Interval.point(np.zeros((SAMPLES,N4)))
        for i in range(4):
            s31=s31+self.third[:,OMIT_T[i]]*self.jac[:,QUARTETS[:,i]]
        for left,right in MATCHINGS:
            i,j=QUARTETS[:,left[0]],QUARTETS[:,left[1]]
            k,l=QUARTETS[:,right[0]],QUARTETS[:,right[1]]
            s22=s22+self.hess[:,i,j]*self.hess[:,k,l]
        for left in PAIRS:
            right=[i for i in range(4) if i not in left]
            i,j=QUARTETS[:,left[0]],QUARTETS[:,left[1]]
            k,l=QUARTETS[:,right[0]],QUARTETS[:,right[1]]
            s211=s211+self.hess[:,i,j]*self.jac[:,k]*self.jac[:,l]
        a,b,c,d=QUARTETS.T
        out=(first[:,None]*self.fourth+second[:,None]*(s31+s22)
             +third[:,None]*s211+fourth[:,None]*self.jac[:,a]*self.jac[:,b]*self.jac[:,c]*self.jac[:,d])
        return self.wrap(Jet3.unary(self,value,first,second,third),out)

    def reciprocal(self):
        v=self.value.reciprocal();sq=v.square()
        return self.unary(v,-sq,2*sq*v,-6*sq.square(),24*sq.square()*v)

    def __truediv__(self,other):
        return self*Jet4.coerce(other).reciprocal()

    def __rtruediv__(self,other):
        return Jet4.coerce(other)*self.reciprocal()

    def square(self):
        zero=Interval.point(np.zeros(SAMPLES))
        return self.unary(self.value.square(),2*self.value,Interval.point(np.full(SAMPLES,2.0)),zero,zero)

    def sqrt(self):
        v=self.value.sqrt();sq=self.value.square()
        return self.unary(v,1/(2*v),-1/(4*self.value*v),3/(8*sq*v),-15/(16*sq*self.value*v))

    def sin(self):
        s,c=self.value.trig('sin'),self.value.trig('cos')
        return self.unary(s,c,-s,-c,s)

    def cos(self):
        s,c=self.value.trig('sin'),self.value.trig('cos')
        return self.unary(c,-s,-c,s,c)

    def tan(self):
        t=self.value.trig('tan');sq=t.square();first=1+sq
        return self.unary(t,first,2*t*first,2*first*(1+3*sq),8*t*first*(2+3*sq))


def evaluate_fourth():
    started=time.perf_counter()
    center,box,scale_mp=exact_inputs(0)
    scale=Interval.mp(scale_mp)
    pars=[Jet4.variable(Interval.mp(v),i,scale) for i,v in enumerate(box)]
    deg,pi2=Interval.mp(mp.iv.pi/180),Interval.mp(2*mp.iv.pi)
    times=Interval(np.array([Interval.mp(mp.iv.mpf(k)/20).lo for k in range(SAMPLES)]),
                   np.array([Interval.mp(mp.iv.mpf(k)/20).hi for k in range(SAMPLES)]))
    N,wedge,phi,n=pars[:3],pars[3:6],pars[6:9],pars[9:12]
    t=[(v*deg).tan() for v in pars[12:14]]
    b,g,d=pars[14:16],pars[16],pars[17]
    rho=t[0].square()+t[1].square()
    Q,nsq=1+rho,[v.square() for v in n]
    X,p=t[:],[b[a]+6*t[a] for a in range(2)]
    for j in range(3):
        angle=N[j]*pi2*times+phi[j]*deg
        tilt=(wedge[j]*deg).tan()
        u=[tilt*angle.cos(),tilt*angle.sin()]
        Dj=1+tilt.square()
        rad=nsq[j]+(nsq[j]-1)*rho if j==0 else nsq[j]*Q-X[0].square()-X[1].square()
        H=rad.sqrt();P=H-u[0]*X[0]-u[1]*X[1]
        E=(P.square()-Dj*(nsq[j]-1)*Q).sqrt()
        c=(nsq[j]-1)*Q/(P+E)
        Z,Xn=H-c,[X[a]+u[a]*c for a in range(2)]
        A=3+u[0]*p[0]+u[1]*p[1]
        pe=[p[a]+X[a]*A/P for a in range(2)]
        ell=g if j<2 else d
        ext=ell-u[0]*pe[0]-u[1]*pe[1]
        p=[pe[a]+Xn[a]*ext/Z for a in range(2)];X=Xn
        print(f'fourth center prism {j+1} elapsed {time.perf_counter()-started:.3f}s',flush=True)
    out={}
    for name in ('value','jac','hess','third','fourth'):
        vals=[getattr(v,name) for v in p]
        for side in ('lo','hi'):
            ar=np.stack([getattr(v,side) for v in vals],axis=1)
            out[name+'_'+('lower' if side=='lo' else 'upper')]=ar.reshape((-1,)+ar.shape[2:])
        assert np.all(np.isfinite(out[name+'_lower'])) and np.all(np.isfinite(out[name+'_upper']))
        assert np.all(out[name+'_lower']<=out[name+'_upper'])
    assert np.all(out['fourth_lower'][:,QUARTETS[:,2]>=14]==0)
    assert np.all(out['fourth_upper'][:,QUARTETS[:,2]>=14]==0)
    out.update(quartets=QUARTETS,multiplicity=MULTIPLICITY,triples=TRIPLES,
               coordinates=np.array(COORDINATES),elapsed_seconds=time.perf_counter()-started)
    return out


def formula_audit():
    import sympy as sp
    x=sp.symbols('x',positive=True)
    checks={
        'reciprocal_fourth':sp.diff(1/x,x,4)-24/x**5,
        'sqrt_fourth':sp.diff(sp.sqrt(x),x,4)+15/(16*x**sp.Rational(7,2)),
        'tan_fourth':sp.diff(sp.tan(x),x,4)-8*sp.tan(x)*(1+sp.tan(x)**2)*(2+3*sp.tan(x)**2),
    }
    vs=sp.symbols('s t u v');z=sp.symbols('z')
    a,b=sp.Function('a')(*vs),sp.Function('b')(*vs);f=sp.Function('f')
    def der(expr,idx):return sp.diff(expr,*[vs[i] for i in idx])
    allidx=range(4)
    product=der(a,allidx)*b+a*der(b,allidx)
    s31=s22=s211=0
    for i in allidx:
        rest=[j for j in allidx if j!=i]
        product+=der(a,rest)*der(b,[i])+der(b,rest)*der(a,[i])
        s31+=der(a,rest)*der(a,[i])
    for left,right in MATCHINGS:
        product+=der(a,left)*der(b,right)+der(b,left)*der(a,right)
        s22+=der(a,left)*der(a,right)
    for left in PAIRS:
        right=[j for j in allidx if j not in left]
        s211+=der(a,left)*der(a,[right[0]])*der(a,[right[1]])
    fds=[sp.diff(f(z),z,n).subs(z,a) for n in range(1,5)]
    composed=fds[0]*der(a,allidx)+fds[1]*(s31+s22)+fds[2]*s211+fds[3]*sp.prod(der(a,[i]) for i in allidx)
    checks.update(product_rule=der(a*b,allidx)-product,unary_rule=der(f(a),allidx)-composed)
    passed={k:sp.simplify(v)==0 for k,v in checks.items()}
    assert all(passed.values()),passed
    return passed


if __name__=='__main__':
    audit=formula_audit()
    result=evaluate_fourth();here=Path(__file__).resolve().parent
    target=here/'center_fourth_enclosures.npz'
    np.savez_compressed(target,**result)
    summary={'kind':'outward interval center fourth derivatives','schema':'compact-symmetric-D4-v1',
             'sample_order':'sample0.x,sample0.y,...','coordinate_order':COORDINATES,
             'normalized_scale':'exact 1/1000','fourth_convention':'raw derivative, no factorial',
             'quartet_count':N4,'ordered_multiplicity_total':int(MULTIPLICITY.sum()),
             'two_geometry_derivatives_zero':True,'primitive_symbolic_audit':audit,
             'elapsed_seconds':float(result['elapsed_seconds']),
             'max_fourth_interval_width':float(np.max(result['fourth_upper']-result['fourth_lower'])),
             'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'third_engine_sha256':hashlib.sha256((here/'interval_third.py').read_bytes()).hexdigest(),
             'interval_engine_sha256':hashlib.sha256((here/'interval_optics.py').read_bytes()).hexdigest(),
             'enclosures_sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    (here/'center_fourth_enclosures.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
