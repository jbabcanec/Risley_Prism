"""Certified symmetric third optical jets at the unchanged exact center.

Third derivatives are stored once per sorted triple, without factorial scaling.
``multiplicity`` counts ordered triples (1, 3, or 6). Arithmetic is the outward
binary64 Interval engine; transcendental constants use mpmath.iv at 70 dps.
This computes derivatives, not recovery trials, and leaves imported evidence
unchanged.  All derivatives use x=1000*(theta-theta0).
"""
from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path
import hashlib
import json
import time

import mpmath as mp
import numpy as np
from interval_optics import Interval, exact_inputs, COORDINATES, D, SAMPLES

TRIPLES = np.array(list(combinations_with_replacement(range(D), 3)), dtype=int)
II, JJ, KK = TRIPLES.T
MULTIPLICITY = np.where(II == KK, 1, np.where((II == JJ) | (JJ == KK), 3, 6))
NT = len(TRIPLES)


@dataclass(frozen=True)
class Jet3:
    value: Interval
    jac: Interval
    hess: Interval
    third: Interval

    @staticmethod
    def constant(value):
        value = Interval.coerce(value)
        val = Interval(np.broadcast_to(value.lo, (SAMPLES,)), np.broadcast_to(value.hi, (SAMPLES,)))
        return Jet3(val, Interval.point(np.zeros((SAMPLES, D))),
                    Interval.point(np.zeros((SAMPLES, D, D))),
                    Interval.point(np.zeros((SAMPLES, NT))))

    @staticmethod
    def variable(value, axis, scale):
        out = Jet3.constant(value)
        jl, ju = out.jac.lo.copy(), out.jac.hi.copy()
        jl[:, axis], ju[:, axis] = scale.lo, scale.hi
        return Jet3(out.value, Interval(jl, ju), out.hess, out.third)

    @staticmethod
    def coerce(other):
        return other if isinstance(other, Jet3) else Jet3.constant(other)

    def __neg__(self):
        return Jet3(-self.value, -self.jac, -self.hess, -self.third)

    def __add__(self, other):
        other = Jet3.coerce(other)
        return Jet3(self.value+other.value, self.jac+other.jac,
                    self.hess+other.hess, self.third+other.third)

    __radd__ = __add__

    def __sub__(self, other):
        return self + -Jet3.coerce(other)

    def __rsub__(self, other):
        return Jet3.coerce(other) + -self

    @staticmethod
    def hj(h, j):
        """Three ordered partitions of a symmetric second/first product."""
        return (h[:, II, JJ]*j[:, KK] + h[:, II, KK]*j[:, JJ]
                + h[:, JJ, KK]*j[:, II])

    def __mul__(self, other):
        other = Jet3.coerce(other)
        a, b = self.value, other.value
        j = self.jac*b[:, None]+other.jac*a[:, None]
        h = (self.hess*b[:, None, None]+other.hess*a[:, None, None]
             + self.jac[:, :, None]*other.jac[:, None, :]
             + other.jac[:, :, None]*self.jac[:, None, :])
        t = (self.third*b[:, None]+other.third*a[:, None]
             + self.hj(self.hess, other.jac)+self.hj(other.hess, self.jac))
        return Jet3(a*b, j, h, t)

    __rmul__ = __mul__

    def unary(self, value, first, second, third):
        j = first[:, None]*self.jac
        h = (first[:, None, None]*self.hess
             + second[:, None, None]*self.jac[:, :, None]*self.jac[:, None, :])
        t = (first[:, None]*self.third+second[:, None]*self.hj(self.hess, self.jac)
             + third[:, None]*self.jac[:, II]*self.jac[:, JJ]*self.jac[:, KK])
        return Jet3(value, j, h, t)

    def reciprocal(self):
        value = self.value.reciprocal()
        sq = value.square()
        return self.unary(value, -sq, 2*sq*value, -6*sq.square())

    def __truediv__(self, other):
        return self*Jet3.coerce(other).reciprocal()

    def __rtruediv__(self, other):
        return Jet3.coerce(other)*self.reciprocal()

    def square(self):
        return self.unary(self.value.square(), 2*self.value,
                          Interval.point(np.full(SAMPLES, 2.0)),
                          Interval.point(np.zeros(SAMPLES)))

    def sqrt(self):
        value = self.value.sqrt()
        return self.unary(value, 1/(2*value), -1/(4*self.value*value),
                          3/(8*self.value.square()*value))

    def sin(self):
        s, c = self.value.trig("sin"), self.value.trig("cos")
        return self.unary(s, c, -s, -c)

    def cos(self):
        s, c = self.value.trig("sin"), self.value.trig("cos")
        return self.unary(c, -s, -c, s)

    def tan(self):
        t = self.value.trig("tan")
        sq = t.square()
        first = 1+sq
        return self.unary(t, first, 2*t*first, 2*first*(1+3*sq))


def evaluate_third():
    """One exact saved center, ideal k/20 times, same native scaling."""
    started = time.perf_counter()
    center, box, scale_mp = exact_inputs(0)
    scale = Interval.mp(scale_mp)
    pars = [Jet3.variable(Interval.mp(v), i, scale) for i, v in enumerate(box)]
    deg, pi2 = Interval.mp(mp.iv.pi/180), Interval.mp(2*mp.iv.pi)
    times = Interval(np.array([Interval.mp(mp.iv.mpf(k)/20).lo for k in range(SAMPLES)]),
                     np.array([Interval.mp(mp.iv.mpf(k)/20).hi for k in range(SAMPLES)]))
    N, wedge, phi, n = pars[:3], pars[3:6], pars[6:9], pars[9:12]
    t = [(v*deg).tan() for v in pars[12:14]]
    b, g, d = pars[14:16], pars[16], pars[17]
    rho = t[0].square()+t[1].square()
    Q, nsq = 1+rho, [v.square() for v in n]
    X, p = t[:], [b[a]+6*t[a] for a in range(2)]
    for j in range(3):
        angle = N[j]*pi2*times+phi[j]*deg
        tilt = (wedge[j]*deg).tan()
        u = [tilt*angle.cos(), tilt*angle.sin()]
        Dj = 1+tilt.square()
        rad = nsq[j]+(nsq[j]-1)*rho if j == 0 else nsq[j]*Q-X[0].square()-X[1].square()
        H = rad.sqrt()
        P = H-u[0]*X[0]-u[1]*X[1]
        Delta = P.square()-Dj*(nsq[j]-1)*Q
        E = Delta.sqrt()
        c = (nsq[j]-1)*Q/(P+E)
        Z, Xn = H-c, [X[a]+u[a]*c for a in range(2)]
        A = 3+u[0]*p[0]+u[1]*p[1]
        pe = [p[a]+X[a]*A/P for a in range(2)]
        ell = g if j < 2 else d
        ext = ell-u[0]*pe[0]-u[1]*pe[1]
        p = [pe[a]+Xn[a]*ext/Z for a in range(2)]
        X = Xn
        print(f"third center prism {j+1} elapsed {time.perf_counter()-started:.3f}s", flush=True)
    out = {}
    for name in ("value", "jac", "hess", "third"):
        vals = [getattr(v, name) for v in p]
        for side in ("lo", "hi"):
            ar = np.stack([getattr(v, side) for v in vals], axis=1)
            out[name+"_"+("lower" if side == "lo" else "upper")] = ar.reshape((-1,)+ar.shape[2:])
        assert np.all(np.isfinite(out[name+"_lower"]))
        assert np.all(np.isfinite(out[name+"_upper"]))
        assert np.all(out[name+"_lower"] <= out[name+"_upper"])
    # With >=2 affine geometry derivatives, the result is identically zero.
    geom = JJ >= 14
    assert np.all(out["third_lower"][:, geom] == 0)
    assert np.all(out["third_upper"][:, geom] == 0)
    out.update(triples=TRIPLES, multiplicity=MULTIPLICITY,
               coordinates=np.array(COORDINATES), elapsed_seconds=time.perf_counter()-started)
    return out


def formula_audit():
    """Exact symbolic differentiation independently verifies primitive rules."""
    import sympy as sp
    x = sp.symbols("x", positive=True)
    checks = {
        "reciprocal_third": sp.diff(1/x, x, 3)+6/x**4,
        "sqrt_third": sp.diff(sp.sqrt(x), x, 3)-3/(8*x**sp.Rational(5, 2)),
        "tan_third": sp.diff(sp.tan(x), x, 3)-2*(1+sp.tan(x)**2)*(1+3*sp.tan(x)**2),
    }
    s,t,u = sp.symbols("s t u")
    a = sp.Function("a")(s,t,u)
    b = sp.Function("b")(s,t,u)
    f = sp.Function("f")
    prod = sp.diff(a,s,t,u)-(sp.diff(a,s,t,u))
    prod = sp.diff(a*b,s,t,u)-(
        sp.diff(a,s,t,u)*b+a*sp.diff(b,s,t,u)
        +sp.diff(a,s,t)*sp.diff(b,u)+sp.diff(a,s,u)*sp.diff(b,t)+sp.diff(a,t,u)*sp.diff(b,s)
        +sp.diff(b,s,t)*sp.diff(a,u)+sp.diff(b,s,u)*sp.diff(a,t)+sp.diff(b,t,u)*sp.diff(a,s))
    z=sp.symbols("z")
    f1=sp.diff(f(z),z).subs(z,a); f2=sp.diff(f(z),z,2).subs(z,a); f3=sp.diff(f(z),z,3).subs(z,a)
    comp=sp.diff(f(a),s,t,u)-(f1*sp.diff(a,s,t,u)+f2*(sp.diff(a,s,t)*sp.diff(a,u)
         +sp.diff(a,s,u)*sp.diff(a,t)+sp.diff(a,t,u)*sp.diff(a,s))+f3*sp.diff(a,s)*sp.diff(a,t)*sp.diff(a,u))
    checks.update(product_rule=prod, unary_rule=comp)
    passed={k:sp.simplify(v)==0 for k,v in checks.items()}
    assert all(passed.values()), passed
    return passed


if __name__ == "__main__":
    audit = formula_audit()
    result = evaluate_third()
    here = Path(__file__).resolve().parent
    target = here/"center_third_enclosures.npz"
    np.savez_compressed(target, **result)
    summary = {"kind":"outward interval center third derivatives", "schema":"compact-symmetric-D3-v1",
               "sample_order":"sample0.x,sample0.y,...", "coordinate_order":COORDINATES,
               "normalized_scale":"exact 1/1000", "third_convention":"raw derivative, no factorial",
               "triple_count":NT, "ordered_multiplicity_total":int(MULTIPLICITY.sum()),
               "pure_geometry_second_and_third_zero":True,
               "primitive_symbolic_audit":audit, "elapsed_seconds":float(result["elapsed_seconds"]),
               "max_third_interval_width":float(np.max(result["third_upper"]-result["third_lower"])),
               "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "interval_engine_sha256":hashlib.sha256((here/"interval_optics.py").read_bytes()).hexdigest(),
               "enclosures_sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
    (here/"center_third_enclosures.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
