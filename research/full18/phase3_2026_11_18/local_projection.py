"""Sparse workpiece projections with Taylor bounds on optics and exact affine geometry.

The proof covers the supplied optical cell crossed with the whole geometry prior.
"""

from fractions import Fraction as Q
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
sys.path[:0] = [str(FULL18 / "practical_2026_11_18"), str(FULL18 / "feasibility_2026_11_18")]
from timed_trace import DyadicContext, timed_rotors

NAMES = tuple(f"{k}{i}" for k in ("v", "r", "p", "n") for i in (1, 2, 3)) + ("tx", "ty")
GEOMETRY = ((0, 5), (0, 5), (Q(17, 2), Q(13, 2)), (125, 75))  # centers and radii
CTX = DyadicContext(104)
S = CTX.scale
ZERO = (0,) * len(NAMES)


def ceildiv(a, b):
    return -((-a) // b)


class Form:
    """Enclose c + g dot z plus an unsigned error e, with z in [-1,1]^14."""

    __slots__ = ("c", "g", "e", "rad")

    def __init__(self, c, g=ZERO, e=0):
        self.c, self.g, self.e = c, g, e
        self.rad = sum(map(abs, g)) + e

    @classmethod
    def constant(cls, value):
        value = CTX.interval(value)
        c = (value.lo + value.hi) // 2
        return cls(c, ZERO, max(c - value.lo, value.hi - c))

    def __add__(self, other):
        if not isinstance(other, Form):
            other = Form.constant(other)
        return Form(
            self.c + other.c, tuple(a + b for a, b in zip(self.g, other.g)), self.e + other.e
        )

    __radd__ = __add__

    def __neg__(self):
        return Form(-self.c, tuple(-a for a in self.g), self.e)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, Form):
            other = Form.constant(other)
        g = tuple((self.c * b + other.c * a) // S for a, b in zip(self.g, other.g))
        error = abs(self.c) * other.e + abs(other.c) * self.e + self.rad * other.rad
        return Form(self.c * other.c // S, g, ceildiv(error, S) + 1 + len(g))

    __rmul__ = __mul__

    def unary(self, kind):
        if self.c - self.rad <= 0:
            raise ArithmeticError("box crosses an optical denominator or root")
        center = CTX.interval(Q(self.c, S))
        lower = CTX.interval(Q(self.c - self.rad, S))
        if kind == "sqrt":
            val = center.sqrt()
            der = 1 / (2 * val)
            lo = lower.sqrt()
            curvature = 1 / (8 * lo * lo * lo)
        else:
            val = 1 / center
            der = -val * val
            curvature = 1 / (lower * lower * lower)
        c = (val.lo + val.hi) // 2
        d = (der.lo + der.hi) // 2
        g = tuple(d * a // S for a in self.g)
        rounding = max(c - val.lo, val.hi - c) + len(g)
        derivative_error = abs(d) * self.e + max(d - der.lo, der.hi - d) * self.rad
        nonlinear = ceildiv(curvature.hi * self.rad * self.rad, S * S)
        return Form(c, g, rounding + ceildiv(derivative_error, S) + nonlinear)

    def __truediv__(self, other):
        return self * other.unary("reciprocal")


def coordinate(center, radius, j):
    val, rad = Form.constant(center), Form.constant(radius)
    g = list(ZERO)
    g[j] = rad.c
    return Form(val.c, tuple(g), val.e + rad.e)


def rotor(center, radii, prism, ks):
    p, v = center[f"p{prism}"], center[f"v{prism}"]
    rp, rv = radii[f"p{prism}"], radii[f"v{prism}"]
    pj, vj = NAMES.index(f"p{prism}"), NAMES.index(f"v{prism}")
    base = timed_rotors(CTX, p, v, [Q(k, 20) for k in ks])
    rows = []
    for k, (c, s) in zip(ks, base):
        # |atan''| <= 1 everywhere; |sin''|, |cos''| <= 1.
        extra = rp * rp + k * rv * rv + (2 * rp + 2 * k * rv) ** 2 / 2
        extra = CTX.interval(extra).hi
        pair = []
        for value, derivative in ((c, -s), (s, c)):
            mid = (value.lo + value.hi) // 2
            e = max(mid - value.lo, value.hi - mid) + extra
            g = list(ZERO)
            for j, amount in ((pj, 2 * rp / (1 + p * p)), (vj, 2 * k * rv / (1 + v * v))):
                part = derivative * CTX.interval(amount)
                g[j] = (part.lo + part.hi) // 2
                e += max(g[j] - part.lo, part.hi - g[j])
            pair.append(Form(mid, tuple(g), e))
        rows.append(pair)
    return rows


def affine(index=None, offset=0):
    values = [Form.constant(offset)] + [Form.constant(0) for _ in GEOMETRY]
    if index is not None:
        c, r = GEOMETRY[index]
        values[0] += c
        values[1 + index] += r
    return values


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def scale(v, a):
    return [v * x for x in a]


def row_forms(center, radii, ks):
    """The same four normalized geometry parameters occur in every returned row."""
    u = [rotor(center, radii, j, ks) for j in (1, 2, 3)]
    box = {k: coordinate(center[k], radii[k], i) for i, k in enumerate(NAMES)}
    tx, ty = box["tx"], box["ty"]
    beam = (1 + tx * tx + ty * ty).unary("sqrt").unary("reciprocal")
    q0 = (tx * beam, ty * beam)
    first = [affine(0), affine(1)]
    first[0][0] += 6 * tx
    first[1][0] += 6 * ty
    for row, k in enumerate(ks):
        x, y = first
        qx, qy = q0
        for j in range(3):
            wedge, n = box[f"r{j+1}"], box[f"n{j+1}"]
            ux, uy = (wedge * a for a in u[j][row])
            n2 = n * n
            h = (n2 - qx * qx - qy * qy).unary("sqrt")
            incoming = h - ux * qx - uy * qy
            root = (incoming * incoming - (1 + wedge * wedge) * (n2 - 1)).unary("sqrt")
            kick = (n2 - 1) / (incoming + root)
            iz = (h - kick).unary("reciprocal")
            denom = incoming.unary("reciprocal")
            internal = add(affine(offset=3), add(scale(ux, x), scale(uy, y)))
            x, y = add(x, scale(qx * denom, internal)), add(y, scale(qy * denom, internal))
            air = add(affine(3 if j == 2 else 2), add(scale(-ux, x), scale(-uy, y)))
            qx, qy = qx + kick * ux, qy + kick * uy
            x, y = add(x, scale(qx * iz, air)), add(y, scale(qy * iz, air))
        yield k, (x, y)


def weighted_forms(center, radii, weights):
    weighted = affine()
    ks = sorted({index // 2 for index in weights})
    for k, row in row_forms(center, radii, ks):
        for axis, coeffs in enumerate(row):
            if 2 * k + axis in weights:
                weighted = add(weighted, scale(Form.constant(weights[2 * k + axis]), coeffs))
    return weighted


def bound(pairs, center, radii, weights):
    center = {k: Q(center[k]) for k in NAMES}
    radii = {k: Q(radii[k]) for k in NAMES}
    weights = {int(i): Q(v) for i, v in weights.items()}
    if (
        len(pairs) != 200
        or min(radii.values()) < 0
        or not weights
        or min(weights) < 0
        or max(weights) >= 400
        or not any(weights.values())
    ):
        raise ValueError("invalid 200-row cell or support")
    f = weighted_forms(center, radii, weights)
    # Exact vertex maximization for the shared affine geometry. Optical and
    # Taylor remainders within each vertex are enclosed by a box support.
    from itertools import product

    upper = None
    for signs in product((-1, 1), repeat=4):
        value = f[0]
        for sign, a in zip(signs, f[1:]):
            value = value + a if sign == 1 else value - a
        vertex = Q(value.c + value.rad, S)
        upper = vertex if upper is None else max(upper, vertex)
    target = sum(w * Q(pairs[i // 2][i % 2]) for i, w in weights.items())
    norm = sum(map(abs, weights.values()))
    return (target - upper) / norm


def propose_box_weights(pairs, center, radii):
    """Relax products of uncertain optics and geometry to common bounded coordinates."""
    import numpy as np
    from scipy.optimize import linprog

    center = {k: Q(center[k]) for k in NAMES}
    radii = {k: Q(radii[k]) for k in NAMES}
    matrix, delta, errors = [], [], []
    for k, row in row_forms(center, radii, range(200)):
        for axis, forms in enumerate(row):
            main, *geo = forms
            # Lift u_j*z_l to independent variables only in the proposal LP.
            columns = [f.c for f in geo] + list(main.g)
            columns.extend(coef for f in geo for coef in f.g)
            matrix.append([float(Q(a, S)) for a in columns])
            delta.append(float(Q(pairs[k][axis]) - Q(main.c, S)))
            errors.append(float(Q(sum(f.e for f in forms), S)))
    matrix = np.asarray(matrix)
    delta = np.asarray(delta)
    errors = np.asarray(errors)
    # Scale the objective in microunits so the LP resolves ordinary optical bands.
    inequalities = np.c_[np.r_[matrix, -matrix] * 1e6, -np.ones(800)]
    num_features = matrix.shape[1]
    fit = linprog(
        np.r_[np.zeros(num_features), 1],
        A_ub=inequalities,
        b_ub=np.r_[delta + errors, -delta + errors] * 1e6,
        bounds=[(-1, 1)] * num_features + [(0, None)],
        method="highs-ds",
    )
    if not fit.success:
        raise ArithmeticError(fit.message)
    marginals = fit.ineqlin.marginals
    weights = marginals[:400] - marginals[400:]
    return {i: Q(round(float(w) * 2**50), 2**50) for i, w in enumerate(weights) if abs(w) > 1e-12}
