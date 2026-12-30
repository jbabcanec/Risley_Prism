"""Directional fourth/fifth-derivative remainder on the unchanged native box.

Taylor coefficients in a scalar radial parameter contain second-order jets
in an independent normalized perturbation z. At an arbitrary base theta in
the saved native box, this encloses

    F(theta + S*z + tau*S*delta),  S=(1/1000)I.

The base theta and delta are independently intervalized. Consequently this
includes every point theta0+t*S*x, direction delta=x, |x|<=1, 0<=t<=1.
Coefficient 2 of the z-Hessian encloses

    (1/2) D^4 F(theta)[S*., S*., S*delta, S*delta].

Its absolute upper endpoints are valid entrywise remainders in

    D_x^2 f(x) = D_x^2 f(0) + D_x^3 f(0)[x] + R(x).

No numerical finite differences or parameter samples enter this enclosure.
The arithmetic contract is inherited from interval_optics.py. The interval
coefficient dependence is deliberately an enclosure, not an equality claim.
Order 3 analogously gives c3_hess=(1/6)D^5F[S*.,S*.,S*delta,S*delta,S*delta],
the remainder after the center Hessian, third, and quadratic fourth terms.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import time
import numpy as np
import mpmath as mp

from interval_optics import (Interval, Jet, D, SAMPLES, COORDINATES,
                             exact_inputs, _flatten)


def _plus(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a+b


def _times(a, b):
    if a is None or b is None:
        return None
    return a*b


def _negative(a):
    return None if a is None else -a


@dataclass(frozen=True)
class RadialJet:
    """Coefficients c[k] = derivative(tau,k)/k!, each itself a z Jet.

    None is structural exact zero; it avoids expensive zero AD operations.
    """
    c: tuple

    @staticmethod
    def coerce(other, order):
        if isinstance(other, RadialJet):
            if len(other.c) != order+1:
                raise ValueError("inconsistent radial orders")
            return other
        return RadialJet((Jet.coerce(other),) + (None,)*order)

    @property
    def order(self):
        return len(self.c)-1

    def __neg__(self):
        return RadialJet(tuple(_negative(a) for a in self.c))

    def __add__(self, other):
        other = RadialJet.coerce(other, self.order)
        return RadialJet(tuple(_plus(a,b) for a,b in zip(self.c,other.c)))

    __radd__ = __add__

    def __sub__(self, other):
        return self + -RadialJet.coerce(other, self.order)

    def __rsub__(self, other):
        return RadialJet.coerce(other, self.order) + -self

    def __mul__(self, other):
        other = RadialJet.coerce(other, self.order)
        values=[]
        for k in range(self.order+1):
            acc = None
            for i in range(k+1):
                acc = _plus(acc, _times(self.c[i],other.c[k-i]))
            values.append(acc)
        return RadialJet(tuple(values))

    __rmul__ = __mul__

    def square(self):
        values = [self.c[0].square()]
        if self.order >= 1:
            values.append(_times(2*self.c[0],self.c[1]))
        if self.order >= 2:
            term = None if self.c[1] is None else self.c[1].square()
            values.append(_plus(_times(2*self.c[0],self.c[2]),term))
        if self.order >= 3:
            mixed=_times(self.c[1],self.c[2])
            values.append(_plus(_times(2*self.c[0],self.c[3]),
                                None if mixed is None else 2*mixed))
        return RadialJet(tuple(values))

    def reciprocal(self):
        value = self.c[0].reciprocal()
        values=[value]
        if self.order >= 1:
            values.append(_negative(_times(value.square(),self.c[1])))
        if self.order >= 2:
            term = None if self.c[1] is None else self.c[1].square()*value
            values.append(_times(value.square(), _plus(term,_negative(self.c[2]))))
        if self.order >= 3:
            convolution=None
            for i in range(1,4):
                convolution=_plus(convolution,_times(self.c[i],values[3-i]))
            values.append(_negative(_times(value,convolution)))
        return RadialJet(tuple(values))

    def __truediv__(self, other):
        return self*RadialJet.coerce(other,self.order).reciprocal()

    def __rtruediv__(self, other):
        return RadialJet.coerce(other,self.order)*self.reciprocal()

    def sqrt(self):
        s0=self.c[0].sqrt()
        values=[s0]
        if self.order >= 1:
            values.append(None if self.c[1] is None else self.c[1]/(2*s0))
        if self.order >= 2:
            sq = None if values[1] is None else values[1].square()
            numer = _plus(self.c[2],_negative(sq))
            values.append(None if numer is None else numer/(2*s0))
        if self.order >= 3:
            mixed=_times(values[1],values[2])
            numer=_plus(self.c[3],None if mixed is None else -2*mixed)
            values.append(None if numer is None else numer/(2*s0))
        return RadialJet(tuple(values))

    def sin(self):
        s, c = self.c[0].sin(), self.c[0].cos()
        values=[s]
        if self.order >= 1:
            values.append(_times(c,self.c[1]))
        if self.order >= 2:
            term = None if self.c[1] is None else -(s*self.c[1].square()/2)
            values.append(_plus(_times(c,self.c[2]),term))
        if self.order >= 3:
            mixed=_times(self.c[1],self.c[2])
            cubic=None if self.c[1] is None else self.c[1].square()*self.c[1]
            values.append(_plus(_plus(_times(c,self.c[3]),_negative(_times(s,mixed))),
                                None if cubic is None else -(c*cubic/6)))
        return RadialJet(tuple(values))

    def cos(self):
        s, c = self.c[0].sin(), self.c[0].cos()
        values=[c]
        if self.order >= 1:
            values.append(_negative(_times(s,self.c[1])))
        if self.order >= 2:
            term = None if self.c[1] is None else -(c*self.c[1].square()/2)
            values.append(_plus(_negative(_times(s,self.c[2])),term))
        if self.order >= 3:
            mixed=_times(self.c[1],self.c[2])
            cubic=None if self.c[1] is None else self.c[1].square()*self.c[1]
            values.append(_plus(_plus(_negative(_times(s,self.c[3])),_negative(_times(c,mixed))),
                                None if cubic is None else s*cubic/6))
        return RadialJet(tuple(values))

    def tan(self):
        t = self.c[0].tan()
        first=1+t.square()
        values=[t]
        if self.order >= 1:
            values.append(_times(first,self.c[1]))
        if self.order >= 2:
            term = None if self.c[1] is None else t*first*self.c[1].square()
            values.append(_plus(_times(first,self.c[2]),term))
        if self.order >= 3:
            mixed=_times(self.c[1],self.c[2])
            cubic=None if self.c[1] is None else self.c[1].square()*self.c[1]
            values.append(_plus(_plus(_times(first,self.c[3]),_times(2*t*first,mixed)),
                                None if cubic is None else first*(1+3*t.square())*cubic/3))
        return RadialJet(tuple(values))


def evaluate_radial(radius=1.0, direction=None, order=2, offset=None):
    """Return radial Taylor coefficients with value/J/H Interval fields.

    ``direction=None`` means every normalized delta in [-1,1]^18.
    Otherwise direction is an Interval with 18 endpoints or an exact binary
    18-vector. ``radius=0, direction=e_j, order=1`` encloses the center's
    third tensor slice T[:,:,j] as coefficient 1 of the returned Hessian.
    Radius/offset controls the base box only; it does not rescale derivatives.
    """
    if order not in (0,1,2,3):
        raise ValueError("radial order must be 0, 1, 2, or 3")
    started=time.perf_counter()
    center, box, scale_mp=exact_inputs(radius, offset)
    scale=Interval.mp(scale_mp)
    if direction is None:
        delta=Interval(-np.ones(D),np.ones(D))
    else:
        delta=Interval.coerce(direction)
        delta=Interval(np.broadcast_to(delta.lo,(D,)),np.broadcast_to(delta.hi,(D,)))
    if not (np.isfinite(delta.lo).all() and np.isfinite(delta.hi).all()
            and np.all(delta.lo<=delta.hi)):
        raise ValueError("invalid direction interval")
    params=[]
    for axis,native in enumerate(box):
        coeffs=[Jet.variable(Interval.mp(native),axis,scale)]
        if order>=1:
            slope=delta[axis]*scale
            coeffs.append(None if float(slope.lo)==0 and float(slope.hi)==0 else Jet.constant(slope))
        if order>=2:
            coeffs.extend([None]*(order-1))
        params.append(RadialJet(tuple(coeffs)))
    deg=Interval.mp(mp.iv.pi/180)
    pi2=Interval.mp(2*mp.iv.pi)
    times=Interval(np.array([Interval.mp(mp.iv.mpf(k)/20).lo for k in range(SAMPLES)]),
                   np.array([Interval.mp(mp.iv.mpf(k)/20).hi for k in range(SAMPLES)]))
    N,wedges,phi,n=params[:3],params[3:6],params[6:9],params[9:12]
    t=[(v*deg).tan() for v in params[12:14]]
    b,g,d=params[14:16],params[16],params[17]
    rho=t[0].square()+t[1].square()
    Q=1+rho
    nsq=[v.square() for v in n]
    X=t[:]
    p=[b[a]+6*t[a] for a in range(2)]
    for j in range(3):
        angle=N[j]*pi2*times+phi[j]*deg
        tilt=(wedges[j]*deg).tan()
        u=[tilt*angle.cos(),tilt*angle.sin()]
        Dj=1+tilt.square()
        rad=nsq[j]+(nsq[j]-1)*rho if j==0 else nsq[j]*Q-X[0].square()-X[1].square()
        H=rad.sqrt()
        P=H-u[0]*X[0]-u[1]*X[1]
        Delta=P.square()-Dj*(nsq[j]-1)*Q
        E=Delta.sqrt()
        c=(nsq[j]-1)*Q/(P+E)
        Z=H-c
        Xn=[X[a]+u[a]*c for a in range(2)]
        A=3+u[0]*p[0]+u[1]*p[1]
        pe=[p[a]+X[a]*A/P for a in range(2)]
        ell=g if j<2 else d
        ext=ell-u[0]*pe[0]-u[1]*pe[1]
        p=[pe[a]+Xn[a]*ext/Z for a in range(2)]
        X=Xn
    coefficients=[]
    for k in range(order+1):
        jets=[v.c[k] if v.c[k] is not None else Jet.constant(0) for v in p]
        row={field:_flatten(jets,field) for field in ("value","jac","hess")}
        for field,iv in row.items():
            if not (np.isfinite(iv.lo).all() and np.isfinite(iv.hi).all() and np.all(iv.lo<=iv.hi)):
                raise ArithmeticError(f"nonfinite/reversed endpoint: coefficient {k} {field}")
        if not np.all(row["hess"].lo[:,14:,14:]==0) or not np.all(row["hess"].hi[:,14:,14:]==0):
            raise ArithmeticError("affine geometry Hessian must remain structural zero")
        coefficients.append(row)
    return {"coefficients":coefficients,"coordinates":COORDINATES,
            "radius":np.asarray(radius).tolist(),
            "offset":None if offset is None else np.asarray(offset).tolist(),
            "direction_lower":delta.lo.tolist(),"direction_upper":delta.hi.tolist(),
            "order":order,"elapsed_seconds":time.perf_counter()-started}


def save_radial(path,order=2):
    result=evaluate_radial(order=order)
    arrays={}
    for k,coefficient in enumerate(result["coefficients"]):
        for field,value in coefficient.items():
            arrays[f"c{k}_{field}_lo"]=value.lo
            arrays[f"c{k}_{field}_hi"]=value.hi
    metadata={key:value for key,value in result.items() if key!="coefficients"}
    metadata["remainder_convention"]=f"c{order}_hess encloses D^{order+2}F with {order} normalized radial directions and two free normalized directions, divided by {order}!; abs_upper bounds remainder after Hessian Taylor degree {order-1}"
    arrays["metadata_json"]=np.asarray(json.dumps(metadata,sort_keys=True))
    np.savez_compressed(path,**arrays)
    print({"elapsed_seconds":result["elapsed_seconds"],
           "radial_order":order,
           "max_hessian_remainder_entry":float(np.max(result["coefficients"][order]["hess"].abs_upper())),
           "geometry_hessian_exact_zero":True},flush=True)
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("radial_optics_enclosures.npz"))
    parser.add_argument("--order",type=int,choices=(1,2,3),default=2)
    args=parser.parse_args()
    save_radial(args.output,order=args.order)
    print("Saved",args.output,flush=True)
