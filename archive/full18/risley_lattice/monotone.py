"""Monotone exact-range evaluator for the reduced per-axis Risley model.

Per axis the exact model (core.fast_forward / fmodel) is a chain of three
prism deviations, each a flat entry face followed by a tilted exit face,

    a   = arcsin(sin(theta_in) / n)          (entry face, air -> glass)
    c   = arcsin(n sin(a + phi))             (exit face, glass -> air)
    theta_out = c - phi,

where phi is the exit-face tilt seen by that axis, sin(phi) = sin(ax) cos(g)
for the x axis and sin(ax) sin(g) for the y axis, g = ay + 2 pi N t.  The
workpiece position is then affine in (beam position, gap, d_W).

Monotonicity lemma (direct differentiation; b = a + phi):
    d theta_out / d theta_in = cos(b) cos(theta_in) / (cos(c) cos(a)) > 0,
    d theta_out / d phi      = n cos(b) / cos(c) - 1 > 0    iff  n > 1,
    d theta_out / d n        = sin(phi) / (cos(a) cos(c)),  sign = sign(phi),
valid wherever the branch guards hold (|n sin b| < 1, |theta_out| < pi/2;
|a + phi| < 68 deg on the prior so cos b > 0).  The exit direction of the
whole chain is therefore increasing in the beam angle and in every tilt,
and monotone in each n_i with the sign of that prism's tilt; the branch
guard quantities q_i = n_i sin(a_i + phi_i) share the same structure.  Over
a product box in (beam angle, s_1..s_3, n_1..n_3), s_i = sin(phi_i), the
range of every direction and guard is attained at two explicit corners.
The tilt s_i over a box in (ax_i, ay_i, N_i) at sample k is an exact
interval product, so the direction range over a native parameter box is
exact.  When a corner violates the TIR guard, the admissible supremum is
bounded instead by theta_out < pi/2 - phi_min (and > -pi/2 - phi_max),
valid for every admissible point of the box.

Positions are affine in (beam_p, gap, d_W) with coefficients that are
short rational expressions in the directions and tilt slopes; those are
evaluated in outward interval arithmetic from the exact direction ranges.

Validation (experiments/t5_monotone_search.py, mode validate): point parity
with core.fast_forward 7e-10 over the standard battery; zero containment
violations over 36,000 random box/point tests at box fractions 1e-3..1.
"""
import numpy as np

DEG = np.pi / 180.0
TWO_PI = 2.0 * np.pi
from .model import T_PTS, T_OBS, SRC, THK  # noqa: E402

DT = T_OBS / T_PTS
OMEGA_K = TWO_PI * DT  # phase advance per sample per Hz
CLIP_ANG = np.pi / 2 - 1e-9


# ----------------------------------------------------------------- intervals
def cos_range(lo, hi):
    """Exact range of cos over [lo, hi] (arrays)."""
    w = hi - lo
    full = w >= TWO_PI
    clo, chi = np.cos(lo), np.cos(hi)
    mn = np.minimum(clo, chi)
    mx = np.maximum(clo, chi)
    # max = 1 if a multiple of 2 pi is inside; min = -1 if odd multiple of pi
    k_max = np.ceil(lo / TWO_PI)
    has_max = (k_max * TWO_PI <= hi)
    k_min = np.ceil((lo - np.pi) / TWO_PI)
    has_min = (k_min * TWO_PI + np.pi <= hi)
    mx = np.where(has_max | full, 1.0, mx)
    mn = np.where(has_min | full, -1.0, mn)
    return mn, mx


def sin_range(lo, hi):
    return cos_range(lo - np.pi / 2, hi - np.pi / 2)


def mul_range(alo, ahi, blo, bhi):
    p = np.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi])
    return p.min(0), p.max(0)


# ---------------------------------------------------------------- the chain
def chain(theta0, s, n, s_other=None, side=0):
    """Direction chain for one axis.  theta0: beam angle (rad, scalar or
    array), s: list of 3 arrays of tilt sines, n: list of 3 (scalar/array).
    side = 0: point evaluation.  side = +1 / -1: this is the max / min corner
    of a box; s_other gives the opposite corner's tilts so that when a stage
    hits TIR the stage output is replaced by the admissible supremum bound
    theta_out < pi/2 - phi_min  (resp. > -pi/2 - phi_max), which is valid for
    every admissible point of the box.  Returns dict with slopes t1..t6,
    tilt slopes m1..m3, guard quantities q and a clip flag marking samples
    whose bound is not attained (box straddles a branch boundary)."""
    out = {'clip': np.zeros(np.broadcast(theta0, s[0]).shape, bool)}
    th = np.broadcast_to(np.asarray(theta0, float), out['clip'].shape).copy()
    guards = []
    for i in range(3):
        si = np.clip(s[i], -1.0, 1.0)
        phi = np.arcsin(si)
        m = si / np.sqrt(1.0 - si * si)
        a = np.arcsin(np.sin(th) / n[i])
        q = n[i] * np.sin(a + phi)
        clipq = np.abs(q) >= 1.0
        qc = np.clip(q, -1.0, 1.0)
        c = np.arcsin(qc)
        tho = c - phi
        if side != 0:
            phi_o = np.arcsin(np.clip(s_other[i], -1.0, 1.0))
            if side > 0:
                bound = np.pi / 2 - np.minimum(phi, phi_o)
                tho = np.where(q >= 1.0, np.minimum(bound, CLIP_ANG), tho)
            else:
                bound = -np.pi / 2 - np.maximum(phi, phi_o)
                tho = np.where(q <= -1.0, np.maximum(bound, -CLIP_ANG), tho)
        clipt = np.abs(tho) >= CLIP_ANG
        tho = np.clip(tho, -CLIP_ANG, CLIP_ANG)
        out['clip'] |= clipq | clipt
        out['t%d' % (2 * i + 1)] = np.tan(a)
        out['t%d' % (2 * i + 2)] = np.tan(tho)
        out['m%d' % (i + 1)] = m
        guards.append(q)
        th = tho
    out['q'] = guards
    out['theta_out'] = th
    return out


def tilt_ranges(box, axis, k):
    """Exact ranges of s_i(k) over the box for axis 'x' (cos) or 'y' (sin).
    box: (lo, hi) 18-vectors. k: int array. Returns lists of (lo, hi)."""
    lo, hi = box
    res = []
    for i in range(3):
        sax_lo, sax_hi = np.sin(lo[3 + i] * DEG), np.sin(hi[3 + i] * DEG)
        g_lo = lo[6 + i] * DEG + OMEGA_K * k * lo[i]
        g_hi = hi[6 + i] * DEG + OMEGA_K * k * hi[i]
        if axis == 'x':
            c_lo, c_hi = cos_range(g_lo, g_hi)
        else:
            c_lo, c_hi = sin_range(g_lo, g_hi)
        res.append(mul_range(sax_lo, sax_hi, c_lo, c_hi))
    return res


def direction_ranges(box, axis, k):
    """Exact ranges over the box of the direction chain for one axis at
    samples k.  Returns (lo_chain, hi_chain, tilt ranges)."""
    lo, hi = box
    ib = 14 if axis == 'x' else 15
    th_lo, th_hi = lo[ib] * DEG, hi[ib] * DEG
    sr = tilt_ranges(box, axis, k)
    s_lo = [r[0] for r in sr]
    s_hi = [r[1] for r in sr]
    # n corner: at the min corner tilt = s_lo; d/dn has sign(s_lo)
    n_min = [np.where(s_lo[i] < 0, hi[9 + i], lo[9 + i]) for i in range(3)]
    n_max = [np.where(s_hi[i] > 0, hi[9 + i], lo[9 + i]) for i in range(3)]
    cl = chain(th_lo, s_lo, n_min, s_other=s_hi, side=-1)
    ch = chain(th_hi, s_hi, n_max, s_other=s_lo, side=+1)
    return cl, ch, sr


# ------------------------------------------------- interval position transfer
class Iv:
    """Minimal outward-rounded interval arithmetic on arrays."""
    EPS = 4.0 * np.finfo(float).eps

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, float)
        self.hi = np.asarray(hi, float)

    @staticmethod
    def _out(lo, hi):
        e = Iv.EPS * np.maximum(np.abs(lo), np.abs(hi)) + 1e-300
        return Iv(lo - e, hi + e)

    def __add__(self, o):
        if isinstance(o, Iv):
            return Iv._out(self.lo + o.lo, self.hi + o.hi)
        return Iv._out(self.lo + o, self.hi + o)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-o if isinstance(o, Iv) else -o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, Iv):
            p = np.stack([self.lo * o.lo, self.lo * o.hi, self.hi * o.lo,
                          self.hi * o.hi])
            return Iv._out(p.min(0), p.max(0))
        return Iv._out(np.minimum(self.lo * o, self.hi * o),
                       np.maximum(self.lo * o, self.hi * o))

    __rmul__ = __mul__

    def inv(self):
        bad = (self.lo <= 0) & (self.hi >= 0)
        lo = np.where(bad, -np.inf, 1.0 / self.hi)
        hi = np.where(bad, np.inf, 1.0 / self.lo)
        return Iv._out(lo, hi)

    def __truediv__(self, o):
        if isinstance(o, Iv):
            return self * o.inv()
        return self * (1.0 / o)

    @property
    def width(self):
        return self.hi - self.lo


def position_coeffs(box, axis, cl, ch):
    """Interval coefficients (C_p, C_g, C_d, C_0) with
    p_W = C_p * beam_p + C_g * gap + C_d * d_W + C_0, from exact direction
    ranges.  Returns dict of Iv arrays over k."""
    lo, hi = box
    ib = 14 if axis == 'x' else 15
    t = {j: Iv(np.minimum(cl['t%d' % j], ch['t%d' % j]),
               np.maximum(cl['t%d' % j], ch['t%d' % j])) for j in range(1, 7)}
    m = {i: Iv(np.minimum(cl['m%d' % i], ch['m%d' % i]),
               np.maximum(cl['m%d' % i], ch['m%d' % i])) for i in range(1, 4)}
    tan0 = Iv(np.tan(lo[ib] * DEG), np.tan(hi[ib] * DEG))
    one = 1.0
    # p0 = bp + 6 tan0  -> (Cp, Cg, Cd, C0) = (1, 0, 0, 6 tan0)
    Cp = Iv(np.ones_like(t[1].lo), np.ones_like(t[1].lo))
    Cg = Iv(np.zeros_like(t[1].lo), np.zeros_like(t[1].lo))
    C0 = tan0 * SRC
    for i in range(1, 4):
        ta, tb, mi = t[2 * i - 1], t[2 * i], m[i]
        lam = (one - mi * tb) / (one - mi * ta)  # p -> p*lam + 3 ta lam
        mu = ta * (3.0) * lam
        Cp, Cg, C0 = Cp * lam, Cg * lam, C0 * lam + mu
        if i < 3:
            Cg = Cg + tb
        else:
            Cd = tb
    return {'Cp': Cp, 'Cg': Cg, 'Cd': Cd, 'C0': C0}


def point_pattern(v, k):
    """Point evaluation of the reduced model at 18-vector v, samples k.
    Returns (x, y) arrays. Used for validation against core."""
    out = []
    for axis in ('x', 'y'):
        ib, ip = (14, 16) if axis == 'x' else (15, 17)
        s = []
        for i in range(3):
            g = v[6 + i] * DEG + OMEGA_K * k * v[i]
            trig = np.cos(g) if axis == 'x' else np.sin(g)
            s.append(np.sin(v[3 + i] * DEG) * trig)
        c = chain(v[ib] * DEG, s, list(v[9:12]))
        p = v[ip] + SRC * np.tan(v[ib] * DEG)
        for i in range(1, 4):
            ta, tb, mi = c['t%d' % (2 * i - 1)], c['t%d' % (2 * i)], c['m%d' % i]
            p = (p + THK * ta) / (1.0 - mi * ta)
            p = p * (1.0 - mi * tb) + (v[13] if i < 3 else v[12]) * tb
        out.append(p)
    return out[0], out[1]


def box_ranges(box, k, want_coeffs=True):
    """Full per-sample exact direction ranges + interval position coefficients
    for both axes.  Returns dict axis -> (cl, ch, coeffs)."""
    res = {}
    for axis in ('x', 'y'):
        cl, ch, sr = direction_ranges(box, axis, k)
        co = position_coeffs(box, axis, cl, ch) if want_coeffs else None
        res[axis] = (cl, ch, co)
    return res
