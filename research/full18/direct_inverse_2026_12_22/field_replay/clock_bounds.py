"""Certified Snell distances with a smooth periodic perturbation of each motor.

For normalized time s in [0,1] and i=0,1 the angle in turns is

    x[6+i] + x[i]*s + sum_j A[i,j]*sin(2*pi*(j+1)*s) + B[i,j]*cos(2*pi*(j+1)*s).

Slot three has constant speed. The mean turns x[:3] must be integers. Each
nonstationary motor must retain its direction. The duration is one possible
choice compatible with the speed limit, not an experimental timing estimate.

As in field.measure all distances are in model mm. The optional extended
layout admits distances up to 1000 mm and gaps up to 25 mm. Pass already
scaled points and translation for that geometry. The same December angular,
index, source, and plate thickness assumptions still apply. This module
reuses the project's dyadic interval kernel, Snell acceleration propagation,
and exact polyline distance implementation. Neither fitting nor sampled
nearest-neighbor scores enter the certificate.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import ceil, nextafter, inf
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from research.full18.geometric_inverse_2026_12_22 import field
from research.full18.geometric_2026_12_22.pathproof import _global
from research.full18.realizability_2026_12_22.engine.bounds import (
    arithmetic, in_prior, Impossible, Wide, Rays,
)
from research.full18.realizability_2026_12_22.engine.problem import number, encode


def _coeff(A, B):
    def mat(m):
        return tuple(tuple(map(number, row)) for row in m)
    if A is None and B is None:
        return ((), ()), ((), ())
    a = mat(A if A is not None else B)
    b = mat(B if B is not None else A)
    if len(a) != 2 or len(b) != 2 or len({len(row) for row in a+b}) != 1:
        raise ValueError("need 2 x K sine and cosine coefficients")
    zeros = ((Q(0),)*len(a[0]),)*2
    return (a if A is not None else zeros), (b if B is not None else zeros)


def _out(lo, hi):
    return [nextafter(float(lo), -inf) if lo else 0.,
            nextafter(float(hi), inf) if hi else 0.]


class _Clock:
    def __init__(self, ctx, x, a, b):
        self.ctx, self.x = ctx, x
        self.K = len(a[0])
        self.terms = []
        self.acc = []
        self.jerk = []
        self.amp = []
        for A, B in zip(a+((),), b+((),)):
            acc = jerk = amp = ctx.iv(0)
            rows = []
            for j, (u, v) in enumerate(zip(A, B), 1):
                if not (u or v):
                    continue
                U, V, w = ctx.iv(u), ctx.iv(v), ctx.pi*(2*j)
                rows.append((j-1, U, V, U*w, V*w))
                h = (U.sq()+V.sq()).root()
                amp = amp+h
                acc = acc+h*w*w
                jerk = jerk+h*w*w*w
            self.terms.append(rows)
            self.acc.append(acc)
            self.jerk.append(jerk)
            self.amp.append(amp)
        self.speeds = self._speeds()
        self.vmax = [max(abs(l), abs(h)) for l,h in self.speeds]

    def _harmonics(self, t):
        """Powers of a unit phasor by outward interval multiplication."""
        if not self.K:
            return ()
        c, s = self.ctx.rotation(t)
        out = [(c,s)]
        # Doubled frequencies are cheap. For odd ones add the first harmonic.
        for k in range(2,self.K+1):
            if k % 2:
                u,v = out[-1]
                a,b = c,s
            else:
                u,v = a,b = out[k//2-1]
            out.append((u*a-v*b, u*b+v*a))
        return out

    def _speeds(self):
        """Enclose the range of each signed rate by linear interpolation.

        On bins of length 1/n the error in the chord of the speed is at
        most max|phase'''|/(8*n*n). Endpoints 0 and 1 have equal speed.
        """
        if not any(self.terms):
            return [(v,v) for v in self.x[:3]]
        ctx = self.ctx
        n = max(128,32*self.K)
        for _ in range(6):
            lo = [ctx.iv(v).l for v in self.x[:3]]
            hi = [ctx.iv(v).h for v in self.x[:3]]
            for j in range(n):
                cs = self._harmonics(Q(j,n))
                for i,rows in enumerate(self.terms):
                    if not rows:
                        continue
                    v = ctx.iv(self.x[i])
                    for k,_,_,U,V in rows:
                        c,s = cs[k]
                        v = v+U*c-V*s
                    lo[i] = min(lo[i], v.l)
                    hi[i] = max(hi[i], v.h)
            bounds = []
            for i,m in enumerate(self.x[:3]):
                pad = -(-self.jerk[i].h//(8*n*n))
                l,h = Q(lo[i]-pad,ctx.S), Q(hi[i]+pad,ctx.S)
                if m == 0 and self.terms[i]:
                    raise ValueError("zero mean speed with nonconstant rotation")
                bounds.append((l,h))
            if all(m == 0 or min(m*l,m*h)>0 for m,(l,h) in zip(self.x,bounds)):
                return bounds
            if any((m>0 and hi_<=0) or (m<0 and lo_>=0)
                   for m,(lo_,hi_) in zip(self.x,bounds)):
                break
            n *= 2
        raise ValueError("strict signed monotonicity was not certified")

    def orientations(self,t,dt=Q(0)):
        cs = self._harmonics(t)
        for i,rows in enumerate(self.terms):
            center = self.x[6+i]+self.x[i]*t
            radius = self.vmax[i]*dt
            if rows:
                offset = self.ctx.iv(0)
                for k,U,V,_,_ in rows:
                    c,s = cs[k]
                    offset = offset+U*s+V*c
                center += Q(offset.l+offset.h, 2*self.ctx.S)
                radius += Q(offset.h-offset.l, 2*self.ctx.S)
            yield self.ctx.rotation(center,radius)

    def majorants(self):
        """Rates used *only* in the optical acceleration majorant.

        A rotating vector of length r has speed <= r*tau*v and second
        derivative norm <= r*(tau^2*v^2+tau*acc). Replacing v by
        sqrt(v^2+acc/tau) in _global therefore bounds both even under
        nonuniform rotation. The h, k and z bounds in _global depend on
        the optical parameters but not on the derivatives.
        """
        ctx = self.ctx
        return [Q((ctx.iv(v).sq()+acc/(2*ctx.pi)).root().h,ctx.S)
                for v,acc in zip(self.vmax,self.acc)]


def _polyline(ray,clock,tol,max_edges):
    ctx = ray.ctx
    cap = int(tol*ctx.S)//2-8
    if cap<16:
        raise ValueError("insufficient precision")
    try:
        acc,uniform = _global(ray,clock.majorants())
    except (Impossible, Wide):
        acc,uniform = None,False
    n = max(1,field._ceil_sqrt(acc,8*(cap-4))) if acc is not None else 64
    if n>max_edges:
        raise ValueError("increase tolerance or max_edges")

    def end(t):
        box = ray.trace(clock.orientations(t),strict=True)
        p = tuple((u.l+u.h)//2 for u in box)
        return p,field._ceil_sqrt(sum(max(u.h-v,v-u.l)**2 for u,v in zip(box,p)))

    prev = end(Q(0))
    path = [prev[0]]
    worst = 0

    def add(a,b,start,finish,depth):
        nonlocal worst
        if depth>36 or len(path)>max_edges:
            raise ValueError("inadequate subdivision budget")
        mid = (a+b)/2
        ok = uniform
        if not ok:
            try:
                box = ray.trace(clock.orientations(mid,(b-a)/2),strict=True)
                ok = True
            except Wide:
                pass
        if ok:
            if acc is None:
                # Every time in this bin maps into box. Each endpoint of
                # the computed chord has this distance bound to the whole
                # box, which by convexity extends to every chord point.
                pad = max(field._ceil_sqrt(sum(max(u.h-v,v-u.l)**2
                          for v,u in zip(p,box))) for p in (start[0],finish[0]))
            else:
                pad = max(start[1],finish[1])+ceil(acc*(b-a)**2/8)
            if pad<=cap:
                path.append(finish[0])
                worst=max(worst,pad)
                return
        m = end(mid)
        add(a,mid,start,m,depth+1)
        add(mid,b,m,finish,depth+1)

    for j in range(1,n+1):
        t = Q(j,n)
        last = end(t)
        add(Q(j-1,n),t,prev,last,0)
        prev = last
    return path,worst,uniform


def measure(points,x,shift=(0,0),A=None,B=None,tol=".001",*,bits=88,max_edges=200000,
            extended=False):
    """Certify the two directed maxima, their maximum, and point-to-curve RMS."""
    cloud = tuple(sorted(set(tuple(map(number,p)) for p in points)))
    x,shift,tol = tuple(map(number,x)),tuple(map(number,shift)),number(tol)
    if not cloud or any(len(p)!=2 for p in cloud) or len(x)!=18 or len(shift)!=2 or tol<=0:
        raise ValueError("need planar points, 18 settings, shift and positive tolerance")
    if any(v.denominator!=1 for v in x[:3]):
        raise ValueError("signed mean turns must be integral")
    a,b = _coeff(A,B)
    ctx = arithmetic(bits)
    clock = _Clock(ctx,x,a,b)
    T = max(1,ceil(max(clock.vmax)*Q(2,7)))
    setting = tuple(v/T for v in x[:3])+x[3:]
    guard = list(setting)
    if extended:
        if x[12]>1000 or x[13]>25:
            raise ValueError("extended layout exceeds 1 m screen or 25 mm gap")
        guard[12],guard[13] = min(x[12],200),min(x[13],15)
    if not in_prior(guard,"december",ctx):
        raise ValueError("outside December angular, source, rate or layout limits")
    ray = Rays([(v,v) for v in setting],"december",ctx)
    path,worst,uniform = _polyline(ray,clock,tol,max_edges)
    xy = [tuple(int((v-u)*ctx.S) for v,u in zip(p,shift)) for p in cloud]
    f,r,rms = field._distances(path,xy)
    pad = worst+4
    def matrix(a):
        return [list(map(str,row)) for row in a]
    data = [matrix(cloud),list(map(str,x)),list(map(str,shift)),matrix(a),matrix(b),
            str(tol),bits,extended]
    result = dict(kind="continuous_snell_fourier_v1",
                  input_sha256=sha256(encode(data).encode()).hexdigest(),
                  tol_mm=str(tol),bits=bits,unique_points=len(cloud),duration_s=str(T),
                  settings=list(map(str,setting)),translation_mm=list(map(str,shift)),
                  sine_turns=matrix(a),cosine_turns=matrix(b),extended=extended,
                  all_phase_travel_bound=uniform,segments=len(path)-1,
                  speed_turns_per_cycle=[_out(l,h) for l,h in clock.speeds],
                  speed_turns_per_second=[_out(l/T,h/T) for l,h in clock.speeds],
                  relative_speed=[_out(min(l/m,h/m),max(l/m,h/m)) if m else None
                                  for m,(l,h) in zip(x,clock.speeds)],
                  phase_perturbation_turns_hi=[_out(0,Q(v.h,ctx.S))[1] for v in clock.amp],
                  curve_to_points_mm=field._interval(f,pad,ctx.S),
                  points_to_curve_mm=field._interval(r,pad,ctx.S),
                  hausdorff_mm=field._interval(max(f,r),pad,ctx.S),
                  rms_points_mm=field._interval(rms,pad,ctx.S))
    for name in ("curve_to_points_mm","points_to_curve_mm","hausdorff_mm","rms_points_mm"):
        l,h = result[name]
        if Q(h)-Q(l)>tol:
            raise ValueError("increase precision or loosen metric tolerance")
    return result


def verify(points,x,shift,A,B,result):
    try:
        again = measure(points,x,shift,A,B,tol=result["tol_mm"],bits=result["bits"],
                        max_edges=result["segments"],extended=result["extended"])
        return encode(again)==encode(result)
    except (ValueError, KeyError, TypeError, ArithmeticError, Impossible, Wide):
        return False
