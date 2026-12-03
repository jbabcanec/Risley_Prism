"""Outward interval AD for the one saved coupled full-vector optical box.

Only this continuation is executable evidence; imported sources are unchanged.
``evaluate_optics(radius=1)`` encloses F, D_x F and D_x^2 F on
theta = theta0 + x/1000, |x| <= radius.  ``radius=0`` gives center enclosures.
The returned row order is (sample 0 x, sample 0 y, ..., sample 199 y).
The coordinate order is the saved guard file's order (see COORDINATES).

Arithmetic contract: NumPy binary64 elementary +,-,*,/,sqrt use IEEE-754
round-to-nearest with gradual underflow; every elementary result is expanded
one representable number in the appropriate direction. No floating reduction
is used for interval sums. All trigonometry and exact nonbinary input constants
are enclosed using mpmath.iv at 70 decimal digits, then expanded on conversion
to binary64. This is executable validated numerics, not a formal verification
of NumPy, mpmath, or this Python implementation.

The circuit is the Q-scaled rationalized Snell circuit in the preserved
theory/proof_checks/native_box_guards_chord_center.py. On this certified
angle box tan(a) = sin(a)/sqrt(1-sin(a)^2), which removes redundant dependency.
Geometry is kept exactly affine at AD level (zero geometry Hessians).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import json
import math
import time
import numpy as np
import mpmath as mp

COORDINATES = ["N1_Hz", "N2_Hz", "N3_Hz", "a1_deg", "a2_deg", "a3_deg",
               "phi1_deg", "phi2_deg", "phi3_deg", "n1", "n2", "n3",
               "beta_x_deg", "beta_y_deg", "b_x", "b_y", "g", "d"]
D = 18
SAMPLES = 200


def down(a):
    return np.nextafter(a, -np.inf)


def up(a):
    return np.nextafter(a, np.inf)


@dataclass(frozen=True)
class Interval:
    lo: np.ndarray
    hi: np.ndarray

    @staticmethod
    def point(value):
        value = np.asarray(value, dtype=np.float64)
        return Interval(value, value)

    @staticmethod
    def mp(value):
        return Interval(np.asarray(math.nextafter(float(value.a), -math.inf)),
                        np.asarray(math.nextafter(float(value.b), math.inf)))

    @staticmethod
    def coerce(value):
        return value if isinstance(value, Interval) else Interval.point(value)

    def __getitem__(self, key):
        return Interval(self.lo[key], self.hi[key])

    def reshape(self, *shape):
        return Interval(self.lo.reshape(*shape), self.hi.reshape(*shape))

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        other = Interval.coerce(other)
        low, high = down(self.lo + other.lo), up(self.hi + other.hi)
        # Exact zeros retain the affine geometry block rather than acquiring
        # subnormal artificial dependencies. x+0 is exactly x.
        az, bz = (self.lo == 0) & (self.hi == 0), (other.lo == 0) & (other.hi == 0)
        low = np.where(az, other.lo, np.where(bz, self.lo, low))
        high = np.where(az, other.hi, np.where(bz, self.hi, high))
        return Interval(low, high)

    __radd__ = __add__

    def __sub__(self, other):
        return self + -Interval.coerce(other)

    def __rsub__(self, other):
        return Interval.coerce(other) + -self

    def __mul__(self, other):
        other = Interval.coerce(other)
        p = [self.lo * other.lo, self.lo * other.hi,
             self.hi * other.lo, self.hi * other.hi]
        low, high = down(np.minimum.reduce(p)), up(np.maximum.reduce(p))
        zero = ((self.lo == 0) & (self.hi == 0)) | ((other.lo == 0) & (other.hi == 0))
        return Interval(np.where(zero, 0.0, low), np.where(zero, 0.0, high))

    __rmul__ = __mul__

    def reciprocal(self):
        if np.any((self.lo <= 0) & (self.hi >= 0)):
            raise ArithmeticError("reciprocal interval contains zero")
        return Interval(down(1.0 / self.hi), up(1.0 / self.lo))

    def __truediv__(self, other):
        return self * Interval.coerce(other).reciprocal()

    def __rtruediv__(self, other):
        return Interval.coerce(other) * self.reciprocal()

    def square(self):
        a, b = self.lo * self.lo, self.hi * self.hi
        low = np.where((self.lo <= 0) & (self.hi >= 0), 0.0, down(np.minimum(a, b)))
        high = up(np.maximum(a, b))
        zero = (self.lo == 0) & (self.hi == 0)
        return Interval(np.where(zero, 0.0, low), np.where(zero, 0.0, high))

    def sqrt(self):
        if np.any(self.lo < 0):
            raise ArithmeticError("negative square-root lower endpoint")
        return Interval(np.maximum(0.0, down(np.sqrt(self.lo))), up(np.sqrt(self.hi)))

    def trig(self, name):
        # mpmath.iv accepts each binary input endpoint exactly at this precision.
        shape = np.broadcast_shapes(self.lo.shape, self.hi.shape)
        lows, highs = np.broadcast_to(self.lo, shape), np.broadcast_to(self.hi, shape)
        outlo, outhi = np.empty(shape), np.empty(shape)
        fn = getattr(mp.iv, name)
        for k in np.ndindex(shape):
            value = fn(mp.iv.mpf([float(lows[k]), float(highs[k])]))
            outlo[k] = math.nextafter(float(value.a), -math.inf)
            outhi[k] = math.nextafter(float(value.b), math.inf)
        return Interval(outlo, outhi)

    def abs_upper(self):
        return np.maximum(np.abs(self.lo), np.abs(self.hi))


@dataclass(frozen=True)
class Jet:
    value: Interval
    jac: Interval
    hess: Interval

    @staticmethod
    def constant(value):
        value = Interval.coerce(value)
        val = Interval(np.broadcast_to(value.lo, (SAMPLES,)), np.broadcast_to(value.hi, (SAMPLES,)))
        return Jet(val, Interval.point(np.zeros((SAMPLES, D))),
                   Interval.point(np.zeros((SAMPLES, D, D))))

    @staticmethod
    def variable(value, axis, scale):
        out = Jet.constant(value)
        jl, ju = out.jac.lo.copy(), out.jac.hi.copy()
        jl[:, axis], ju[:, axis] = scale.lo, scale.hi
        return Jet(out.value, Interval(jl, ju), out.hess)

    @staticmethod
    def coerce(other):
        return other if isinstance(other, Jet) else Jet.constant(other)

    def __neg__(self):
        return Jet(-self.value, -self.jac, -self.hess)

    def __add__(self, other):
        other = Jet.coerce(other)
        return Jet(self.value + other.value, self.jac + other.jac, self.hess + other.hess)

    __radd__ = __add__

    def __sub__(self, other):
        return self + -Jet.coerce(other)

    def __rsub__(self, other):
        return Jet.coerce(other) + -self

    def __mul__(self, other):
        other = Jet.coerce(other)
        a, b = self.value, other.value
        j = self.jac * b[:, None] + other.jac * a[:, None]
        h = (self.hess * b[:, None, None] + other.hess * a[:, None, None]
             + self.jac[:, :, None] * other.jac[:, None, :]
             + other.jac[:, :, None] * self.jac[:, None, :])
        return Jet(a * b, j, h)

    __rmul__ = __mul__

    def unary(self, value, first, second):
        return Jet(value, first[:, None] * self.jac,
                   first[:, None, None] * self.hess
                   + second[:, None, None] * self.jac[:, :, None] * self.jac[:, None, :])

    def reciprocal(self):
        value = self.value.reciprocal()
        sq = value.square()
        return self.unary(value, -sq, 2 * sq * value)

    def __truediv__(self, other):
        return self * Jet.coerce(other).reciprocal()

    def __rtruediv__(self, other):
        return Jet.coerce(other) * self.reciprocal()

    def square(self):
        return self.unary(self.value.square(), 2 * self.value,
                          Interval.point(np.full(SAMPLES, 2.0)))

    def sqrt(self):
        value = self.value.sqrt()
        first = 1 / (2 * value)
        second = -1 / (4 * self.value * value)
        return self.unary(value, first, second)

    def sin(self):
        value = self.value.trig("sin")
        return self.unary(value, self.value.trig("cos"), -value)

    def cos(self):
        value = self.value.trig("cos")
        return self.unary(value, -self.value.trig("sin"), -value)

    def tan(self):
        value = self.value.trig("tan")
        first = 1 + value.square()
        return self.unary(value, first, 2 * value * first)


def exact_inputs(radius=1.0, offset=None):
    """mpmath enclosures of exact witness and its closed native box.

    Radius and offset may be scalars or 18-vectors of exact binary numbers;
    the native box is theta0+(offset+[-radius,radius])/1000. Scaling of all
    derivatives is always exactly 1/1000, independent of radius. Any subbox
    covering is the caller's obligation; this function verifies containment.
    """
    radii = np.broadcast_to(np.asarray(radius, dtype=float), (D,))
    offsets = np.zeros(D) if offset is None else np.broadcast_to(np.asarray(offset, dtype=float), (D,))
    for rad, off in zip(radii, offsets):
        if not math.isfinite(rad) or not math.isfinite(off) or rad < 0:
            raise ValueError("nonfinite or negative normalized radius")
        if abs(Fraction(float(off))) + Fraction(float(rad)) > 1:
            raise ValueError("this engine supports subboxes of the saved radius only")
    mp.iv.dps = 70
    iv = mp.iv
    I = iv.mpf
    scale = I(1) / 1000
    wedge = 180 / iv.pi * iv.atan2(I(1)/10, iv.sqrt(I(99)/100))
    beta = 180 / iv.pi * iv.atan2(I(1), I(3))
    center = [I(1)/20, I(7)/20, I(49)/20] + [wedge]*3 + [I(0)]*3
    center += [iv.sqrt(I(17)/8), iv.sqrt(I(233)/125), iv.sqrt(I(13)/5)]
    center += [beta, I(0), I(1), I(2), I(3), I(100)]
    box = [x + (I(float(off)) + I([-float(rad), float(rad)])) * scale
           for x, off, rad in zip(center, offsets, radii)]
    return center, box, scale


def _flatten(jets, field):
    vals = [getattr(j, field) for j in jets]
    lo = np.stack([v.lo for v in vals], axis=1)
    hi = np.stack([v.hi for v in vals], axis=1)
    return Interval(lo.reshape((-1,) + lo.shape[2:]), hi.reshape((-1,) + hi.shape[2:]))


def evaluate_optics(radius=1.0, offset=None):
    """Return dictionary: value, jac, hess (Interval), guards, native_box.

    All derivatives are with respect to normalized x, not native theta.
    Guard minima are certified lower endpoints over the entire supplied box,
    every ideal sample time, and all three physical prisms. Nonpositive guards
    raise ArithmeticError; there is no silent clipping or fallback branch.
    """
    started = time.perf_counter()
    center, box, scale_mp = exact_inputs(radius, offset)
    scale = Interval.mp(scale_mp)
    params = [Jet.variable(Interval.mp(v), i, scale) for i, v in enumerate(box)]
    deg = Interval.mp(mp.iv.pi / 180)
    pi2 = Interval.mp(2 * mp.iv.pi)
    times = Interval(np.array([Interval.mp(mp.iv.mpf(k)/20).lo for k in range(SAMPLES)]),
                     np.array([Interval.mp(mp.iv.mpf(k)/20).hi for k in range(SAMPLES)]))
    N, wedges, phi, n = params[:3], params[3:6], params[6:9], params[9:12]
    t = [(v * deg).tan() for v in params[12:14]]
    b, g, d = params[14:16], params[16], params[17]
    rho = t[0].square() + t[1].square()
    Q = 1 + rho
    nsq = [v.square() for v in n]
    X = t[:]
    p = [b[a] + 6 * t[a] for a in range(2)]
    incoming_Z = Jet.constant(1)
    guards = {}

    def guard(name, value, prism):
        vals = value.value if isinstance(value, Jet) else value
        index = int(np.argmin(vals.lo))
        low = float(vals.lo[index])
        if not low > 0:
            raise ArithmeticError(f"guard {name} fails at sample {index}, prism {prism}: {low}")
        if name not in guards or low < guards[name]["lower"]:
            guards[name] = {"lower": low, "sample": index, "prism": prism}

    # Positive original-prior margins, using exact decimal prior endpoints.
    priors = [(-3.5, 3.5)]*3 + [(-18, 18)]*6 + [(1.3, 1.8)]*3
    priors += [(-25, 25)]*2 + [(-5, 5)]*2 + [(2, 15), (50, 200)]
    for coord, value, (low, high) in zip(COORDINATES, params, priors):
        guard("prior_lower:" + coord, value - Interval.mp(mp.iv.mpf(str(low))), 0)
        guard("prior_upper:" + coord, Jet.constant(Interval.mp(mp.iv.mpf(str(high)))) - value, 0)

    for j in range(3):
        angle = N[j] * pi2 * times + phi[j] * deg
        tilt = (wedges[j] * deg).tan()
        u = [tilt * angle.cos(), tilt * angle.sin()]
        Dj = 1 + tilt.square()
        rad = nsq[j] + (nsq[j] - 1)*rho if j == 0 else nsq[j]*Q - X[0].square() - X[1].square()
        guard("glass_radicand_scaled", rad, j+1)
        H = rad.sqrt()
        P = H - u[0]*X[0] - u[1]*X[1]
        guard("incoming_normal_scaled_numerator", P, j+1)
        Delta = P.square() - Dj*(nsq[j]-1)*Q
        guard("exit_discriminant_scaled", Delta, j+1)
        E = Delta.sqrt()
        c = (nsq[j]-1)*Q/(P+E)
        Z = H-c
        Xn = [X[a]+u[a]*c for a in range(2)]
        A = 3+u[0]*p[0]+u[1]*p[1]
        pe = [p[a]+X[a]*A/P for a in range(2)]
        ell = g if j < 2 else d
        ext = ell-u[0]*pe[0]-u[1]*pe[1]
        # The guard values need no derivatives; keeping them at value level
        # avoids spending AD work on quantities not used in F.
        q, dj, nn = Q.value, Dj.value, n[j].value
        guard_values = {
            "wedge_sqrt_radicand": 1/dj,
            "incoming_air_axial_scaled": incoming_Z.value,
            "glass_radicand_unit_incident": rad.value/q,
            "incoming_glass_unit_normal_projection": P.value/(nn*(q*dj).sqrt()),
            "exit_discriminant_unit_ray_unnormalized_normal": Delta.value/q,
            "exit_snell_unit_normal_radicand": Delta.value/(q*dj),
            "outgoing_axial_scaled": Z.value,
            "outgoing_axial_unit": Z.value/q.sqrt(),
            "outgoing_normal_scaled_numerator": E.value,
            "outgoing_unit_ray_unnormalized_normal": E.value/q.sqrt(),
            "outgoing_unit_normal_projection": E.value/(q*dj).sqrt(),
            "internal_traversal_numerator": A.value,
            "internal_axial_travel": H.value*A.value/P.value,
            "external_axial_travel": ext.value,
            "exit_intersection_denominator": P.value/H.value,
        }
        for name, value in guard_values.items():
            guard(name, value, j+1)
        p = [pe[a]+Xn[a]*ext/Z for a in range(2)]
        X, incoming_Z = Xn, Z

    result = {"value": _flatten(p, "value"), "jac": _flatten(p, "jac"),
              "hess": _flatten(p, "hess"), "guards": guards,
              "native_center": [Interval.mp(v) for v in center],
              "native_box": [Interval.mp(v) for v in box],
              "coordinates": COORDINATES, "radius": np.asarray(radius).tolist(),
              "offset": None if offset is None else np.asarray(offset).tolist(),
              "elapsed_seconds": time.perf_counter() - started}
    for name in ["value", "jac", "hess"]:
        value = result[name]
        if not np.isfinite(value.lo).all() or not np.isfinite(value.hi).all():
            raise ArithmeticError(f"nonfinite endpoint in {name}")
        if not np.all(value.lo <= value.hi):
            raise ArithmeticError(f"reversed interval in {name}")
    if not np.all(result["hess"].lo[:, 14:, 14:] == 0) or not np.all(result["hess"].hi[:, 14:, 14:] == 0):
        raise ArithmeticError("affine geometry Hessian block is not structural zero")
    return result


def save_enclosures(path):
    """Compute center/full-box endpoints and save one compressed NPZ cache."""
    arrays, metadata = {}, {}
    for label, radius in (("center", 0.0), ("box", 1.0)):
        result = evaluate_optics(radius)
        for field in ("value", "jac", "hess"):
            for side in ("lo", "hi"):
                arrays[f"{label}_{field}_{side}"] = getattr(result[field], side)
        metadata[label] = {key: result[key] for key in
                           ["coordinates", "radius", "offset", "elapsed_seconds", "guards"]}
        metadata[label]["native_box"] = [[float(v.lo), float(v.hi)] for v in result["native_box"]]
        print({"radius": radius, "elapsed_seconds": result["elapsed_seconds"],
               "value_max_width": float(np.max(result["value"].hi-result["value"].lo)),
               "jac_max_width": float(np.max(result["jac"].hi-result["jac"].lo)),
               "hess_max_width": float(np.max(result["hess"].hi-result["hess"].lo)),
               "min_exit_discriminant": result["guards"]["exit_discriminant_scaled"],
               "geometry_hessian_exact_zero": True}, flush=True)
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
    np.savez_compressed(path, **arrays)
    return metadata


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("interval_optics_enclosures.npz"))
    arguments = parser.parse_args()
    save_enclosures(arguments.output)
    print("Saved", arguments.output, flush=True)
