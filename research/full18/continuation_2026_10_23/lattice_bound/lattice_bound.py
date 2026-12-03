"""Rigorous lattice-coefficient bounds for the coupled full-vector Snell scanner.

Step 1 of the layered-inverse viability test (October 23, 2026).

The screen position G(theta_1, theta_2, theta_3) of the exact coupled model is a
function on the 3-torus of rotor angles (initial phases absorbed).  The record
samples G along theta_j(t) = phi_j + 2 pi N_j t, so the time series has its
spectrum on the lattice {k . N}, with the torus Fourier coefficients c_k.

Part A (certified): over a declared transmission class K(zeta, eps) inside the
full native prior, a sound complex-perturbation ("tube") propagation through
the exact circuit gives, for every index support S, a strip half-width
sigma^(S) in each complexified rotor angle and a bound M^(S) on |G| on that
polystrip.  Cauchy's estimate then gives |c_k| <= M^(S) exp(-sigma^(S) |k|_1)
for every k with support S.  The script counts the multi-indices whose bound
exceeds eta/400 and sums the neglected tail.  All arithmetic is mpmath.iv
(outward rounded); exact Fractions for the record.

Part B (certified): the same tube calculus at the record-compatible witness
(the Oct 13 roundtrip estimate, certified compatible at eta = 5e-7 by the
saved 80-digit audit) gives its own strip widths, which bound the aliasing
error of a numerical FFT of its torus coefficients.

Part C (numerical, double precision): the witness's torus coefficients by FFT,
and the count above eta/400: a LOWER bound on the retained set of any sound
uniform bound over the compatible class.

Part D (exact): re-derivation of the sample-time final-prism margin
R3/Z3 > mu for THIS record (the Oct 13 argument, same geometry), and the
statement that it is a margin at the 200 sampled orbit points only.

Run from anywhere; writes lattice_bound_results.json next to this file.
"""
from __future__ import annotations
import json, math, sys, time, hashlib
from fractions import Fraction as Q
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parents[1]
RT = FULL18 / 'continuation_2026_10_13' / 'roundtrip_demo'
iv = mp.iv
iv.dps = 30
ETA = Q(1, 2_000_000)                 # hard componentwise error of the record
ROWS = 400
THRESHOLD = ETA / ROWS                # eta/400 = 1.25e-9


# ----------------------------------------------------------------------------
# interval helpers
# ----------------------------------------------------------------------------
def I(a, b=None):
    return iv.mpf([a, a if b is None else b])

def I_frac(q: Q):
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)

def inter(x, y):
    a = max(x.a, y.a); b = min(x.b, y.b)
    assert a <= b, f'empty intersection {x} {y}'
    return iv.mpf([a, b])

def absmax(x):
    """Upper bound on |x| as a point interval."""
    return iv.mpf(max(abs(x.a), abs(x.b)))

def up(x):
    return iv.mpf(x.b)

def isinh(s):
    e = iv.exp(s); return (e - 1 / e) / 2

def icosh(s):
    e = iv.exp(s); return (e + 1 / e) / 2

def kappa(s):
    """Euclidean perturbation of (cos t, sin t) under t -> t + i y, |y| <= s.
    |cos(t+iy)-cos t|^2 + |sin(t+iy)-sin t|^2 = (cosh y - 1)^2 + sinh^2 y."""
    c = icosh(s) - 1; sh = isinh(s)
    return iv.sqrt(c * c + sh * sh)

ZERO = I(0)


# ----------------------------------------------------------------------------
# tube calculus: real range + complex perturbation radius
# ----------------------------------------------------------------------------
class Singular(Exception):
    pass


class S:
    """Scalar tube: z = x + delta, x real in X, |delta| <= r (both iv)."""
    __slots__ = ('X', 'r')
    def __init__(self, X, r=ZERO):
        self.X = X; self.r = up(r)
    def __add__(self, o):
        o = o if isinstance(o, S) else S(o)
        return S(self.X + o.X, self.r + o.r)
    __radd__ = __add__
    def __neg__(self):
        return S(-self.X, self.r)
    def __sub__(self, o):
        return self + (-(o if isinstance(o, S) else S(o)))
    def __rsub__(self, o):
        return (-self) + o
    def __mul__(self, o):
        o = o if isinstance(o, S) else S(o)
        return S(self.X * o.X, absmax(self.X) * o.r + absmax(o.X) * self.r + self.r * o.r)
    __rmul__ = __mul__
    def square(self):
        return S(self.X * self.X, 2 * absmax(self.X) * self.r + self.r * self.r)
    def inv(self, name):
        """1/z for positive real range; requires X.a > r (nonvanishing on the tube)."""
        m = iv.mpf(self.X.a)
        gap = m - self.r
        if not (gap.a > 0):
            raise Singular(name, float(m.a), float(self.r.b))
        return S(1 / self.X, self.r / (m * gap))
    def sqrt(self, name):
        m = iv.mpf(self.X.a)
        gap = m - self.r
        if not (gap.a > 0):
            raise Singular(name, float(m.a), float(self.r.b))
        return S(iv.sqrt(self.X), self.r / (iv.sqrt(m) + iv.sqrt(gap)))
    def clip_low(self, lower):
        return S(inter(self.X, I(lower, self.X.b)), self.r)
    def clip(self, lower, upper):
        return S(inter(self.X, I(lower, upper)), self.r)
    def mag(self):
        return absmax(self.X) + self.r


class V:
    """2-vector tube: Euclidean norm of the real part <= N, perturbation <= r."""
    __slots__ = ('N', 'r')
    def __init__(self, N, r=ZERO):
        self.N = up(N); self.r = up(r)
    def __add__(self, o):
        return V(self.N + o.N, self.r + o.r)
    def scale(self, s: S):
        a = absmax(s.X)
        return V(a * self.N, a * self.r + self.N * s.r + s.r * self.r)
    def dot(self, o, lower=None, upper=None):
        X = I(-(self.N * o.N).b, (self.N * o.N).b)
        if lower is not None or upper is not None:
            X = inter(X, I(X.a if lower is None else lower, X.b if upper is None else upper))
        return S(X, self.N * o.r + o.N * self.r + self.r * o.r)
    def normsq(self, lower=None):
        X = I(0, (self.N * self.N).b)
        if lower is not None:
            X = inter(X, I(lower, X.b))
        return S(X, 2 * self.N * self.r + self.r * self.r)
    def clipN(self, upper):
        return V(iv.mpf(min(self.N.b, iv.mpf(upper).b)), self.r)
    def mag(self):
        return self.N + self.r


# ----------------------------------------------------------------------------
# the exact circuit on the polystrip
# ----------------------------------------------------------------------------
DEG = iv.pi / 180

def propagate(cls, sigmas, trace=False):
    """Push tubes through the three prisms.

    cls: dict with interval parameter ranges and class margins:
         n (list of 3 iv), w (list of 3 iv, wedge slopes tan|a|, nonnegative),
         beam_q (iv upper bound on |q0|), p0 (iv upper bound on |source + 6 t|),
         g, d (iv), zeta, eps (iv), cone_q (iv upper bound on |q| after each prism)
    sigmas: 3 iv strip half-widths (0 for an uncomplexified rotor).
    Returns dict with M (sup |G| on the polystrip), real bound, radius, trace.
    Raises Singular if some tube touches a branch point or pole.
    """
    q = V(cls['beam_q'])
    p = V(cls['p0'])
    log = []
    for j in range(3):
        n = cls['n'][j]; w = cls['w'][j]; nsq = n * n
        s = sigmas[j]
        # exit-plane slope u = w (cos th, sin th), complexified th
        u = V(w, w * kappa(s) if s.b > 0 else ZERO)
        # H = sqrt(n^2 - |q|^2): |q| <= cone bound, so radicand >= n^2 - cone^2 > 0
        qq = q.normsq()
        H = (S(nsq) - qq).sqrt(f'H{j+1}')
        uq = u.dot(q)
        P = H - uq
        # delta >= eps  =>  P >= sqrt(eps + (1+w^2)(n^2-1))  (P > 0 on the physical branch)
        P = P.clip_low(iv.sqrt(I(cls['eps'].a) + (1 + w * w) * (nsq - 1)).a)
        delta = P.square() - (1 + w * w) * (nsq - 1)
        delta = delta.clip_low(cls['eps'].a)                                     # class margin
        R = delta.sqrt(f'delta{j+1}')
        c = S(nsq - 1) * (P + R).inv(f'P+R{j+1}')
        Z = (H - c).clip(cls['zeta'].a, 1)                                       # class margin
        qn = (q + u.scale(c)).clipN(cls['cone_q'])                               # |qn|^2 = 1 - Z^2
        A = S(I(3)) + u.dot(p)
        pe = p + q.scale(A * P.inv(f'P{j+1}'))
        ell = cls['g'] if j < 2 else cls['d']
        B = S(ell) - u.dot(pe)
        p = pe + qn.scale(B * Z.inv(f'Z{j+1}'))
        q = qn
        if trace:
            log.append({'prism': j + 1,
                        'H_range': [float(H.X.a), float(H.X.b)], 'H_radius': float(H.r.b),
                        'P_range': [float(P.X.a), float(P.X.b)], 'P_radius': float(P.r.b),
                        'delta_range': [float(delta.X.a), float(delta.X.b)], 'delta_radius': float(delta.r.b),
                        'Z_range': [float(Z.X.a), float(Z.X.b)], 'Z_radius': float(Z.r.b),
                        'q_out_norm': float(qn.N.b), 'q_out_radius': float(qn.r.b),
                        'p_out_norm': float(p.N.b), 'p_out_radius': float(p.r.b)})
    return {'M': p.mag(), 'real_bound': p.N, 'radius': p.r, 'trace': log}


def max_sigma(cls, support, s_hi=6.0, tol=1e-4):
    """Largest common strip half-width (on a 1e-4 grid) for the rotors in `support`
    such that the whole circuit is singularity free; monotone in sigma."""
    def ok(s):
        sig = [I(s) if (j + 1) in support else ZERO for j in range(3)]
        try:
            propagate(cls, sig); return True
        except Singular:
            return False
    lo_, hi_ = 0.0, s_hi
    if not ok(tol):
        return 0.0
    if ok(hi_):
        return hi_
    while hi_ - lo_ > tol:
        mid = (lo_ + hi_) / 2
        if ok(mid): lo_ = mid
        else: hi_ = mid
    return math.floor(lo_ / tol) * tol


# ----------------------------------------------------------------------------
# counting lattice points under exponential bounds (exact integer logic)
# ----------------------------------------------------------------------------
def count_support(T: float, size: int):
    """Number of k in Z^size with all |k_i| >= 1 and |k|_1 < T,
    i.e. M exp(-sigma |k|_1) > thr  <=>  |k|_1 < ln(M/thr)/sigma = T."""
    if T <= size:
        return 0
    tmax = math.ceil(T) - 1          # integer sums t with t < T
    total = 0
    for t in range(size, tmax + 1):
        total += math.comb(t - 1, size - 1)
    return total * 2 ** size


def tail_support(Mval, sigma, thr_iv, size):
    """Upper bound (iv) on the sum of M exp(-sigma|k|_1) over the NON-retained k
    of a given support size: full geometric sum minus the retained sum."""
    Ms = iv.mpf(Mval); sg = iv.mpf(sigma)
    rho = iv.exp(-sg)
    full = Ms * (2 * rho / (1 - rho)) ** size
    T = float((iv.log(Ms / thr_iv) / sg).a)          # same retention rule as count_support
    tmax = math.ceil(T) - 1
    retained = I(0)
    for t in range(size, tmax + 1):
        retained = retained + Ms * math.comb(t - 1, size - 1) * (2 ** size) * rho ** t
    tail = full - retained
    return iv.mpf([max(iv.mpf(0).a, tail.a), tail.b]), T


# ----------------------------------------------------------------------------
# Part D: exact sample-time margin for THIS record
# ----------------------------------------------------------------------------
def sample_margin(record):
    """Every compatible system has R3(k)/Z3(k) > mu at every sampled orbit point."""
    amp = []
    for row in record:
        x = abs(Q(row['x'])) + ETA; y = abs(Q(row['y'])) + ETA
        amp.append(x * x + y * y)
    mp.mp.dps = 60
    tan18 = iv.tan(iv.pi / 10)
    sign, man, exp, bc = tan18._mpi_[1]  # exact binary upper endpoint
    assert bc >= 0
    tan_hi = Q(man) * (Q(2) ** exp)
    tan_hi = -tan_hi if sign else tan_hi
    assert Q(3, 10) < tan_hi < Q(13, 40)
    worst = max(amp)
    denom = 10 ** 6
    def passes(num):
        c = Q(50) - 53 * Q(num, denom)
        return c > 0 and c * c > tan_hi * tan_hi * worst
    a, b = 0, (50 * denom) // 53 + 1
    assert passes(a) and not passes(b)
    while b - a > 1:
        m = (a + b) // 2
        if passes(m): a = m
        else: b = m
    mu = Q(a, denom)
    rmax = max(abs(Q(row[ax])) for row in record for ax in 'xy')
    return {'mu_exact': str(mu), 'mu': float(mu), 'tan18_upper_exact': str(tan_hi),
            'record_max_abs_coordinate_exact': str(rmax), 'record_max_abs_coordinate': float(rmax),
            'record_max_radius_sq_plus_eta_exact': str(worst), 'record_max_radius_plus_eta': math.sqrt(float(worst)),
            'statement': ('At each of the 200 sampled orbit points, every record-compatible system in the '
                          'native prior has R3/Z3 > mu (final exit normal over final axial direction cosine). '
                          'Proof: 0 <= B3 <= 3 + d and d - u3.F = (R3/Z3) B3; if R3/Z3 <= mu then '
                          'u3.F >= 50 - 53 mu, but u3.F <= tan(18 deg) * |F| <= tan(18 deg) * sqrt((|x|+eta)^2+(|y|+eta)^2).'),
            'scope': 'Sampled orbit points only; prism 3 only; relative to Z3 only. Not a torus margin.'}


# ----------------------------------------------------------------------------
# classes
# ----------------------------------------------------------------------------
def prior_class(zeta: float, eps: float):
    tan18 = iv.tan(18 * DEG); tan25 = iv.tan(25 * DEG)
    tmax = iv.sqrt(I(2)) * tan25                    # |t| <= sqrt(2) tan 25
    z = I(zeta); e = I(eps)
    beam_z = iv.mpf(max((1 / iv.sqrt(1 + tmax * tmax)).a, z.a))     # axial cosine of the beam
    beam_q = iv.sqrt(1 - beam_z * beam_z)
    cone_q = iv.sqrt(1 - z * z)
    return {'n': [I(1.3, 1.8)] * 3, 'w': [I(0, tan18.b)] * 3,
            'beam_q': up(beam_q), 'p0': up(5 * iv.sqrt(I(2)) + 6 * tmax),
            'g': I(2, 15), 'd': I(50, 200), 'zeta': z, 'eps': e, 'cone_q': up(cone_q),
            'label': f'K(zeta={zeta}, eps={eps})'}


def witness_class(theta, zeta: float, eps: float):
    """Point parameters of the record-compatible witness (exact binary64 values)."""
    th = [iv.mpf(v) for v in theta]
    n = th[9:12]; w = [abs(iv.tan(th[3 + j] * DEG)) for j in range(3)]
    t = [iv.tan(th[12] * DEG), iv.tan(th[13] * DEG)]
    tn = iv.sqrt(t[0] * t[0] + t[1] * t[1])
    bq = tn / iv.sqrt(1 + tn * tn)
    b = [th[14], th[15]]
    p0 = iv.sqrt((b[0] + 6 * t[0]) ** 2 + (b[1] + 6 * t[1]) ** 2)
    z = I(zeta); e = I(eps)
    return {'n': [iv.mpf([v.a, v.b]) for v in n], 'w': w, 'beam_q': up(bq),
            'p0': up(p0), 'g': th[16], 'd': th[17], 'zeta': z, 'eps': e,
            'cone_q': up(iv.sqrt(1 - z * z)), 'label': f'witness (zeta={zeta}, eps={eps})'}


# ----------------------------------------------------------------------------
# witness real-torus sweep (interval, componentwise) for its margins
# ----------------------------------------------------------------------------
def one_prism(n, w, u, q, p, ell):
    nsq = n * n
    H = iv.sqrt(nsq - q[0] ** 2 - q[1] ** 2)
    P = H - u[0] * q[0] - u[1] * q[1]
    delta = P * P - (1 + w * w) * (nsq - 1)
    assert delta.a > 0 and P.a > 0, 'witness torus sweep hit a nonpositive radicand; refine cells'
    R = iv.sqrt(delta); c = (nsq - 1) / (P + R)
    Z = H - c; qn = [q[0] + u[0] * c, q[1] + u[1] * c]
    assert Z.a > 0
    A = 3 + u[0] * p[0] + u[1] * p[1]
    pe = [p[0] + q[0] * A / P, p[1] + q[1] * A / P]
    B = ell - u[0] * pe[0] - u[1] * pe[1]
    pn = [pe[0] + qn[0] * B / Z, pe[1] + qn[1] * B / Z]
    return {'delta': delta, 'Z': Z, 'P': P, 'q': qn, 'p': pn,
            'qnorm': iv.sqrt(qn[0] ** 2 + qn[1] ** 2), 'pnorm': iv.sqrt(pn[0] ** 2 + pn[1] ** 2)}


def witness_torus_minima(theta, cells=48):
    """Interval sweep of the witness circuit over a cells^3 torus grid: certified
    lower bounds on delta_j, Z_j, P_j and upper bounds on |q_j|, |p_j|, |G| over the torus."""
    th = [iv.mpf(v) for v in theta]
    n = th[9:12]; w = [iv.tan(th[3 + j] * DEG) for j in range(3)]
    t = [iv.tan(th[12] * DEG), iv.tan(th[13] * DEG)]
    norm = iv.sqrt(1 + t[0] ** 2 + t[1] ** 2)
    q0 = [t[0] / norm, t[1] / norm]
    p0 = [th[14] + 6 * t[0], th[15] + 6 * t[1]]
    step = 2 * iv.pi / cells
    cells_iv = [iv.mpf([(i * step).a, ((i + 1) * step).b]) for i in range(cells)]
    mins = {'delta': [None] * 3, 'Z': [None] * 3, 'P': [None] * 3}
    maxs = {'q': [None] * 3, 'p': [None] * 3, 'G': None}
    def upd_min(lst, j, v):
        lst[j] = v if lst[j] is None else min(lst[j], v)
    def upd_max(lst, j, v):
        lst[j] = v if lst[j] is None else max(lst[j], v)
    stage1 = []
    for i1 in range(cells):
        u = [w[0] * iv.cos(cells_iv[i1]), w[0] * iv.sin(cells_iv[i1])]
        st = one_prism(n[0], w[0], u, q0, p0, th[16])
        upd_min(mins['delta'], 0, st['delta'].a); upd_min(mins['Z'], 0, st['Z'].a); upd_min(mins['P'], 0, st['P'].a)
        upd_max(maxs['q'], 0, st['qnorm'].b); upd_max(maxs['p'], 0, st['pnorm'].b)
        stage1.append(st)
    stage2 = []
    for i1 in range(cells):
        row = []
        for i2 in range(cells):
            u = [w[1] * iv.cos(cells_iv[i2]), w[1] * iv.sin(cells_iv[i2])]
            st = one_prism(n[1], w[1], u, stage1[i1]['q'], stage1[i1]['p'], th[16])
            upd_min(mins['delta'], 1, st['delta'].a); upd_min(mins['Z'], 1, st['Z'].a); upd_min(mins['P'], 1, st['P'].a)
            upd_max(maxs['q'], 1, st['qnorm'].b); upd_max(maxs['p'], 1, st['pnorm'].b)
            row.append(st)
        stage2.append(row)
    cos3 = [iv.cos(c) for c in cells_iv]; sin3 = [iv.sin(c) for c in cells_iv]
    Gmax = None
    for i1 in range(cells):
        for i2 in range(cells):
            s2 = stage2[i1][i2]
            for i3 in range(cells):
                u = [w[2] * cos3[i3], w[2] * sin3[i3]]
                st = one_prism(n[2], w[2], u, s2['q'], s2['p'], th[17])
                upd_min(mins['delta'], 2, st['delta'].a); upd_min(mins['Z'], 2, st['Z'].a); upd_min(mins['P'], 2, st['P'].a)
                upd_max(maxs['q'], 2, st['qnorm'].b); upd_max(maxs['p'], 2, st['pnorm'].b)
                Gmax = st['pnorm'].b if Gmax is None else max(Gmax, st['pnorm'].b)
    return {'delta_min': [float(v) for v in mins['delta']], 'Z_min': [float(v) for v in mins['Z']],
            'P_min': [float(v) for v in mins['P']], 'q_norm_max': [float(v) for v in maxs['q']],
            'p_norm_max': [float(v) for v in maxs['p']], 'G_norm_max': float(Gmax), 'cells': cells,
            'note': 'certified over the whole real torus by interval evaluation on every cell'}


# ----------------------------------------------------------------------------
# Part C: numerical FFT of the witness torus function
# ----------------------------------------------------------------------------
def torus_forward_np(th, TH):
    a = np.deg2rad(th[3:6]); n = th[9:12]; t = np.tan(np.deg2rad(th[12:14])); b = th[14:16]; g, d = th[16:18]
    norm = np.sqrt(1 + t[0] ** 2 + t[1] ** 2)
    q = [np.full_like(TH[0], t[0] / norm), np.full_like(TH[0], t[1] / norm)]
    p = [np.full_like(TH[0], b[0] + 6 * t[0]), np.full_like(TH[0], b[1] + 6 * t[1])]
    for j in range(3):
        w = np.tan(a[j]); u = [w * np.cos(TH[j]), w * np.sin(TH[j])]
        H = np.sqrt(n[j] ** 2 - q[0] ** 2 - q[1] ** 2); P = H - u[0] * q[0] - u[1] * q[1]
        delta = P ** 2 - (1 + w ** 2) * (n[j] ** 2 - 1); R = np.sqrt(delta); c = (n[j] ** 2 - 1) / (P + R)
        Z = H - c; qn = [q[0] + u[0] * c, q[1] + u[1] * c]
        A = 3 + u[0] * p[0] + u[1] * p[1]; pe = [p[0] + q[0] * A / P, p[1] + q[1] * A / P]
        ell = g if j < 2 else d; B = ell - u[0] * pe[0] - u[1] * pe[1]
        p = [pe[0] + qn[0] * B / Z, pe[1] + qn[1] * B / Z]; q = qn
    return np.stack(p, axis=-1)


def witness_fft(theta, record, L=128):
    th = np.array(theta, dtype=float)
    y = np.array([[float(r['x']), float(r['y'])] for r in record])
    tk = np.arange(200) / 20
    F = torus_forward_np(th, [2 * np.pi * th[j] * tk + np.deg2rad(th[6 + j]) for j in range(3)])
    resid = float(np.max(np.abs(F - y)))
    ang = 2 * np.pi * np.arange(L) / L
    T1, T2, T3 = np.meshgrid(ang, ang, ang, indexing='ij')
    G = torus_forward_np(th, [T1, T2, T3])
    C = np.fft.fftn(G, axes=(0, 1, 2)) / L ** 3
    k = np.fft.fftfreq(L, 1 / L).astype(int)
    K1, K2, K3 = np.meshgrid(k, k, k, indexing='ij')
    mag = np.abs(C).max(axis=-1)
    nz = (K1 != 0).astype(int) + (K2 != 0).astype(int) + (K3 != 0).astype(int)
    l1 = np.abs(K1) + np.abs(K2) + np.abs(K3)
    thr = float(THRESHOLD)
    out = {'grid': L, 'sample_residual_vs_record': resid, 'threshold': thr,
           'G_torus_max_abs_grid': float(np.abs(G).max())}
    for name, f in (('eta_over_400', thr), ('10x', 10 * thr), ('0.1x', thr / 10), ('100x', 100 * thr)):
        big = mag > f
        out['count_' + name] = int(big.sum())
        out['count_by_support_' + name] = [int(np.sum(big & (nz == s))) for s in (1, 2, 3)]
    big = mag > thr
    out['max_l1_retained'] = int(l1[big].max())
    out['max_abs_index_per_rotor'] = [int(np.abs(K[big]).max()) for K in (K1, K2, K3)]
    out['witness_numerical_tail_sum_per_coordinate'] = [float(np.abs(C[..., a])[~big].sum()) for a in range(2)]
    slopes = []
    for K in (K1, K2, K3):
        m = (nz == 1) & (K != 0)
        kk = np.abs(K[m]); v = mag[m]; sel = v > 1e-13
        A = np.vstack([kk[sel], np.ones(sel.sum())]).T
        slopes.append(float(-np.linalg.lstsq(A, np.log(v[sel]), rcond=None)[0][0]))
    out['single_index_decay_rate_fit'] = slopes
    # low-order coefficient magnitudes by (|k|_1, support size): the coupling suppression as it is
    low = []
    for l in range(1, 7):
        for s in (1, 2, 3):
            m = (l1 == l) & (nz == s)
            if m.any():
                low.append({'l1': l, 'support_size': s, 'max_abs': float(mag[m].max()), 'min_abs': float(mag[m].min()), 'n_indices': int(m.sum())})
    out['low_order_magnitudes'] = low
    out['count_nonzero_index_eta_over_400'] = int(np.sum(big & (nz > 0)))
    # retention needed for the witness's own neglected tail to fall below eta/2 (numerical)
    order = np.argsort(-mag.ravel())
    sorted_mag = mag.ravel()[order]
    # per-coordinate tails: sum of |c| beyond the first m retained (by magnitude of the max over coordinates)
    for a in range(2):
        ca = np.abs(C[..., a]).ravel()[order]
        cum_tail = ca[::-1].cumsum()[::-1]      # cum_tail[m] = sum_{i>=m} ca[i]
        need = int(np.searchsorted(-cum_tail, -float(ETA / 2)))  # first m with cum_tail[m] <= eta/2
        out[f'witness_count_for_tail_below_eta_half_coord_{"xy"[a]}'] = need
    shells = []
    for s in range(0, 24, 2):
        m = (l1 >= s) & (l1 < s + 2)
        shells.append({'l1_from': s, 'l1_to': s + 2, 'max_abs': float(mag[m].max()), 'count_above_threshold': int(np.sum(big & m))})
    out['shells'] = shells
    return out


# ----------------------------------------------------------------------------
# Part E: necessary limit on any strip width within the framework
# ----------------------------------------------------------------------------
def branch_point_limit(zeta: float, eps: float, grid=61):
    """An explicit member of K(zeta, eps): the incident beam at transverse direction
    cosine |q| (axial cosine >= zeta), prism 1 with wedge slope w and index n, prisms
    2 and 3 flat (zero wedge, in the prior).  For prism 1, P(theta) = H - w|q| cos(theta - alpha)
    exactly, so delta(theta) = P^2 - P_c^2 with P_c^2 = (1+w^2)(n^2-1) vanishes at the complex
    angle theta = alpha + i y*, cosh y* = (H - P_c)/(w|q|).  Every analytic strip of the
    Snell circuit in theta_1 is therefore narrower than y* for this member; the same
    construction placed at prism 2 or 3 (upstream prisms flat) limits sigma_2, sigma_3.
    Membership is checked in closed form (torus minima of delta and Z are attained at
    cos(theta - alpha) = 1).  Returns the member with the smallest y* on a grid, with
    an interval upper bound on y* and the optimistic count it allows."""
    tan18 = float(iv.tan(18 * DEG).a)
    qmax = min(math.sqrt(1 - zeta ** 2), math.sqrt(1 - 1 / (1 + 2 * math.tan(math.radians(25)) ** 2)))
    best = None
    for n in np.linspace(1.3, 1.8, grid):
        for w in np.linspace(tan18 / grid, tan18, grid):
            Pc = math.sqrt((1 + w * w) * (n * n - 1))
            for q in np.linspace(qmax / grid, qmax, grid):
                H = math.sqrt(n * n - q * q)
                Pmin = H - w * q
                dmin = Pmin * Pmin - Pc * Pc
                if dmin < eps or Pmin <= 0:
                    continue
                Zmin = H - (n * n - 1) / (Pmin + math.sqrt(dmin))
                if Zmin < zeta:
                    continue
                ratio = (H - Pc) / (w * q)
                if ratio <= 1:
                    continue
                ystar = math.acosh(ratio)
                if best is None or ystar < best[0]:
                    best = (ystar, n, w, q)
    if best is None:
        return {'note': 'no single-extreme-prism member found on the grid'}
    ystar, n, w, q = best
    # interval verification of membership and of y* for the found member
    n_ = iv.mpf(n); w_ = iv.mpf(w); q_ = iv.mpf(q)
    H = iv.sqrt(n_ * n_ - q_ * q_); Pc = iv.sqrt((1 + w_ * w_) * (n_ * n_ - 1))
    Pmin = H - w_ * q_; dmin = Pmin * Pmin - Pc * Pc
    Zmin = H - (n_ * n_ - 1) / (Pmin + iv.sqrt(dmin))
    beam_z = iv.sqrt(1 - q_ * q_)
    member = bool(dmin.a >= eps and Zmin.a >= zeta and beam_z.a >= zeta and Pmin.a > 0
                  and (1 - q_ * q_).a >= 0 and w_.b <= iv.tan(18 * DEG).b)
    ratio = (H - Pc) / (w_ * q_)
    y_iv = iv.log(ratio + iv.sqrt(ratio * ratio - 1))          # acosh
    Mlow = 61.306377 - float(ETA)                                # every compatible G reaches this at sample 0
    T = math.log(Mlow / float(THRESHOLD)) / float(y_iv.a)        # optimistic: sigma = y*, M = record maximum
    nmax = math.ceil(T) - 1
    count_opt = (4 * nmax ** 3 + 6 * nmax ** 2 + 8 * nmax + 3) // 3 - 1   # |k|_1 <= nmax, k != 0
    return {'member': {'n': n, 'wedge_slope': w, 'wedge_deg': math.degrees(math.atan(w)), 'beam_q': q,
                       'beam_axial_cos': float(beam_z.a), 'delta_min_torus': float(dmin.a), 'Z_min_torus': float(Zmin.a),
                       'other_prisms': 'flat (zero wedge), any index, any geometry'},
            'member_verified_in_class': member,
            'y_star_upper': float(y_iv.b), 'y_star_lower': float(y_iv.a),
            'optimistic_count_nonzero_indices': count_opt, 'optimistic_T': T,
            'optimistic_rule': 'sigma_j = y* for all supports and M = record maximum 61.306377 - eta; '
                               'both are necessary limits for any sound bound of this framework on this class'}


# ----------------------------------------------------------------------------
def analyse_class(cls, thr: Q, label):
    """Per-support strips, sups, counts and tails for one class."""
    supports = [(1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3)]
    res = {'label': label, 'supports': {}}
    base = propagate(cls, [ZERO] * 3, trace=True)
    res['real_torus_sup_G'] = float(base['real_bound'].b)
    res['real_trace'] = base['trace']
    total_count = 0; total_tail = I(0)
    thr_iv = I_frac(thr)
    for sup_ in supports:
        s = max_sigma(cls, sup_)
        if s <= 0:
            res['supports'][str(sup_)] = {'sigma': 0.0, 'M': None, 'count': None, 'note': 'no positive strip'}
            total_count = None
            continue
        sig = [I(s) if (j + 1) in sup_ else ZERO for j in range(3)]
        pr = propagate(cls, sig, trace=True)
        Mv = pr['M'].b
        T = float((iv.log(iv.mpf(Mv) / thr_iv) / iv.mpf(s)).a)
        cnt = count_support(T, len(sup_))
        tail, _ = tail_support(Mv, s, thr_iv, len(sup_))
        res['supports'][str(sup_)] = {'sigma': s, 'M': float(Mv), 'ln_M_over_thr_over_sigma': T,
                                     'count': cnt, 'tail_upper': float(tail.b),
                                     'radius_of_G': float(pr['radius'].b), 'trace': pr['trace']}
        if total_count is not None:
            total_count += cnt
        total_tail = total_tail + tail
    res['count_total'] = total_count
    res['tail_total_upper'] = float(total_tail.b)
    # Retention needed for the neglected tail to stay below eta/2: lower the
    # threshold thr' = thr * 10^-x until the summed tail <= eta/2 (bisection on x).
    if total_count is not None:
        eta_half = I_frac(ETA / 2)
        def tail_and_count(x):
            thr2 = thr_iv * iv.mpf(10) ** (-x)
            cnt = 0; tl = I(0)
            for sup_, info in res['supports'].items():
                sz = len(eval(sup_)); s = info['sigma']; Mv = info['M']
                T = float((iv.log(iv.mpf(Mv) / thr2) / iv.mpf(s)).a)
                cnt += count_support(T, sz)
                t_, _ = tail_support(Mv, s, thr2, sz)
                tl = tl + t_
            return cnt, tl
        lo_x, hi_x = 0.0, 0.0
        while True:
            cnt, tl = tail_and_count(hi_x)
            if tl.b <= eta_half.a or hi_x > 40: break
            hi_x += 1.0
        for _ in range(20):
            mid = (lo_x + hi_x) / 2
            cnt, tl = tail_and_count(mid)
            if tl.b <= eta_half.a: hi_x = mid
            else: lo_x = mid
        cnt, tl = tail_and_count(hi_x)
        res['tail_below_eta_half'] = {'threshold_divisor_log10': hi_x, 'count': cnt, 'tail_upper': float(tl.b)}
    return res


def main():
    t0 = time.time()
    record = json.loads((RT / 'scan_input.json').read_text())['samples']
    assert len(record) == 200 and all(Q(r['time_exact']) == Q(k, 20) for k, r in enumerate(record))
    witness = json.load(open(RT / 'solver_result.json'))['recovered_theta']
    results = {'eta_exact': str(ETA), 'threshold_exact': str(THRESHOLD), 'threshold': float(THRESHOLD),
               'record_sha256': hashlib.sha256((RT / 'scan_input.json').read_bytes()).hexdigest(),
               'witness_source': 'continuation_2026_10_13/roundtrip_demo/solver_result.json (recovered_theta)',
               'witness_sha256': hashlib.sha256((RT / 'solver_result.json').read_bytes()).hexdigest()}

    # Part D
    results['part_D_sample_margin'] = sample_margin(record)
    print('Part D: sample-time margin mu =', results['part_D_sample_margin']['mu'],
          ' record max |coordinate| =', results['part_D_sample_margin']['record_max_abs_coordinate'], flush=True)

    # Part A: declared classes over the full prior
    partA = []
    grid = [(0.5, 0.05), (0.5, 0.3), (0.7, 0.3), (0.866, 0.3), (0.866, 0.6), (0.95, 0.6), (0.95, 0.9), (0.99, 0.9), (0.99, 1.2)]
    for zeta, eps in grid:
        cls = prior_class(zeta, eps)
        try:
            r = analyse_class(cls, THRESHOLD, cls['label'])
        except AssertionError as e:
            r = {'label': cls['label'], 'error': str(e)}
        r['branch_point_limit'] = branch_point_limit(zeta, eps)
        partA.append(r)
        sig = {k: v.get('sigma') for k, v in r.get('supports', {}).items()}
        print('   necessary limit:', {k: v for k, v in r['branch_point_limit'].items() if k != 'member'}, flush=True)
        print(f"Part A {cls['label']}: sup|G| real {r.get('real_torus_sup_G')}, sigmas {sig}, count {r.get('count_total')}, tail {r.get('tail_total_upper')}", flush=True)
    results['part_A_prior_classes'] = partA

    # Part B: witness margins by interval torus sweep, then its strips
    sweep = witness_torus_minima(witness, cells=48)
    print('Part B witness torus sweep:', sweep, flush=True)
    zeta_w = math.floor(min(sweep['Z_min']) * 1000) / 1000
    eps_w = math.floor(min(sweep['delta_min']) * 1000) / 1000
    clsw = witness_class(witness, zeta_w, eps_w)
    clsw['cone_q'] = up(iv.mpf(max(sweep['q_norm_max'])) + iv.mpf(1e-12))
    rB = analyse_class(clsw, THRESHOLD, clsw['label'])
    rB['torus_sweep'] = sweep
    L = 128; Kmax = 16
    joint = rB['supports']['(1, 2, 3)']
    sg = iv.mpf(joint['sigma']); Mv = iv.mpf(joint['M'])
    rho = iv.exp(-sg * (L - Kmax))
    one_dim = 1 + 2 * rho / (1 - iv.exp(-sg * L))
    alias = Mv * (one_dim ** 3 - 1)
    rB['fft_aliasing_bound'] = {'L': L, 'Kmax': Kmax, 'alias_upper': float(alias.b),
                                'note': 'for |k_j| <= Kmax: |c_k^FFT - c_k| <= sum_{m != 0} M exp(-sigma |k + mL|_1) with the joint strip (valid for every k since the joint polystrip contains every sub-polystrip and the joint M bounds |G| on it)'}
    results['part_B_witness_strips'] = rB
    print('Part B witness strips:', {k: (v['sigma'], v['M'], v['count']) for k, v in rB['supports'].items()},
          'count', rB['count_total'], 'alias', float(alias.b), flush=True)

    # Part C: numerical FFT
    rC = witness_fft(witness, record, L=L)
    results['part_C_witness_fft'] = rC
    print('Part C witness FFT count at eta/400:', rC['count_eta_over_400'], rC['count_by_support_eta_over_400'],
          ' at 10x:', rC['count_10x'], ' at 0.1x:', rC['count_0.1x'], ' residual', rC['sample_residual_vs_record'], flush=True)
    results['elapsed_seconds'] = time.time() - t0
    results['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HERE / 'lattice_bound_results.json').write_text(json.dumps(results, indent=2) + '\n')
    print('elapsed', results['elapsed_seconds'])


if __name__ == '__main__':
    main()
