"""Interval certificates for the generic conditions of the proof note at the reference setup x_0.

check_generic.py evaluates the same quantities in floating point. This script proves, with
interval arithmetic at 300 bits (mpmath.iv), that each of them is different from zero. The
decimal coordinates of x_0 are read as exact numbers. Every printed number is a certified
lower bound, so a positive number is a proof.

For the configurations of sample times k = 0 and k = 1 and for the levels L = 1, 2, 3
(the chain of the first L prisms, screen as in Section 8 of the note):

  (N)   q_minus, alpha, beta, nu, ell, X_ab, alpha D_b - X_ab, kappa_3 are not zero
  (T1)  the quartic zeta^2 E_a^2 has nonzero end coefficients and four simple zeros
  (T2)  the polynomial zeta^4 N of degree eight has nonzero end coefficients and eight simple zeros
  (T3)  kappa_1, kappa_2, kappa_3 are pairwise different
  (Lab) H_13, H_31, H_23, H_32 have nonzero imaginary part            (Lemma 6.2 b)
  (S1)  det Hess(log beta) is not zero for each of the four zeros beta  (L >= 2)
  (S4)  each of the eight spots with the entrance root of prism L-1 reversed differs from
        each of the four spots with physical earlier roots              (L >= 2)
(S2) at L = 3 is (S1) at L = 2, and (S3) at level L is (T1) at level L-1.

Simple zeros are certified by inclusion discs. For a polynomial p of degree n with leading
coefficient c and n distinct points z_1, ..., z_n, every zero of p lies in the union of the
discs |z - z_i| <= n |p(z_i)| / (|c| prod_{j != i} |z_i - z_j|), and a disc that meets no
other disc contains exactly one zero (B. T. Smith, J. ACM 17 (1970) 661-674). The Hessian in
(S1) is computed from exact second derivatives, carried through the ray trace as truncated
Taylor series with interval coefficients, and from the implicit function formulas evaluated
on the disc of each zero.
"""
import itertools

import mpmath as mp
from mpmath import iv

PREC = 300
iv.prec = PREC
mp.mp.prec = PREC

SETUP = dict(
    N=["1.3", "-1.9", "0.7"],
    sa=[("0.020", "0.035"), ("-0.030", "0.015"), ("0.025", "-0.020")],
    sb=[("0.205", "0.080"), ("0.110", "-0.120"), ("0.150", "0.095")],
    n=["1.475", "1.525", "1.500"],
    h=[3, 3, 3], gaps=[8, 8], d=125,
    s0=("0.0175", "-0.0262"), b=("2", "-3"), L0=6, s=20,
)


class Fail(SystemExit):
    pass


def need(cond, what):
    if not cond:
        raise Fail("FAIL: " + what)


def lo(x):
    return mp.mpf(x.a)


def hi(x):
    return mp.mpf(x.b)


def mig(x):
    """Smallest absolute value in a real interval."""
    a, b = lo(x), hi(x)
    if a > 0:
        return a
    if b < 0:
        return -b
    return mp.mpf(0)


def mag(x):
    return max(abs(lo(x)), abs(hi(x)))


def sq(x):
    s = x * x
    return s if lo(s) >= 0 else iv.mpf([0, hi(s)])


class C:
    """Complex interval: a box with real interval sides."""
    __slots__ = ("re", "im")

    def __init__(self, re, im=0):
        self.re = iv.mpf(re)
        self.im = iv.mpf(im)

    @staticmethod
    def lift(a):
        return a if isinstance(a, C) else C(a)

    def __add__(self, o):
        o = C.lift(o)
        return C(self.re + o.re, self.im + o.im)

    __radd__ = __add__

    def __neg__(self):
        return C(-self.re, -self.im)

    def __sub__(self, o):
        o = C.lift(o)
        return C(self.re - o.re, self.im - o.im)

    def __rsub__(self, o):
        return C.lift(o) - self

    def __mul__(self, o):
        o = C.lift(o)
        return C(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    __rmul__ = __mul__

    def conj(self):
        return C(self.re, -self.im)

    def __truediv__(self, o):
        o = C.lift(o)
        den = sq(o.re) + sq(o.im)
        need(lo(den) > 0, "division by an interval that contains zero")
        num = self * o.conj()
        return C(num.re / den, num.im / den)

    def __rtruediv__(self, o):
        return C.lift(o) / self

    def lower(self):
        """Certified lower bound of the absolute value."""
        return lo(iv.sqrt(iv.mpf(mig(self.re)) ** 2 + iv.mpf(mig(self.im)) ** 2))

    def upper(self):
        return hi(iv.sqrt(iv.mpf(mag(self.re)) ** 2 + iv.mpf(mag(self.im)) ** 2))

    def mid(self):
        return mp.mpc((lo(self.re) + hi(self.re)) / 2, (lo(self.im) + hi(self.im)) / 2)


ZERO = C(0)
ONE = C(1)
I = C(0, 1)


def point(z):
    """An exact floating-point complex number as a degenerate box."""
    z = mp.mpc(z)
    return C(z.real, z.imag)


def csqrt(z, sign=1):
    """A square root of the box z. The branch is fixed by the midpoint, then multiplied by sign."""
    w0 = point(mp.sqrt(z.mid()))
    u = z / (w0 * w0)                       # a small box around 1
    need(lo(u.re) > 0, "radicand box too close to zero")
    r = iv.sqrt(sq(u.re) + sq(u.im))
    a = iv.sqrt((r + u.re) / 2)
    root = w0 * C(a, u.im / (2 * a))
    return root if sign > 0 else -root


def null(pair):
    x, y = iv.mpf(pair[0]), iv.mpf(pair[1])
    return (C(x, y), C(x, -y))


def dot(u, v):
    return (u[0] * v[1] + u[1] * v[0]) / 2


def angle(j, k):
    return 2 * iv.pi * iv.mpf(SETUP["N"][j]) * k / SETUP["s"]


def vertex(j):
    """Axial coordinate of the entrance vertex of prism j (0-based)."""
    return sum(SETUP["h"][i] + SETUP["gaps"][i] for i in range(j))


def screen_z(L):
    z = vertex(L - 1) + SETUP["h"][L - 1]
    return z + (SETUP["d"] if L == 3 else SETUP["gaps"][L - 1])


def faces(theta):
    out = []
    for j, th in enumerate(theta):
        zeta, zinv = C(iv.cos(th), iv.sin(th)), C(iv.cos(th), -iv.sin(th))
        a, b = null(SETUP["sa"][j]), null(SETUP["sb"][j])
        n = iv.mpf(SETUP["n"][j])
        out.append((vertex(j), (a[0] * zeta, a[1] * zinv), n))
        out.append((vertex(j) + SETUP["h"][j], (b[0] * zeta, b[1] * zinv), iv.mpf(1)))
    return out


def launch():
    sx, sy = iv.mpf(SETUP["s0"][0]), iv.mpf(SETUP["s0"][1])
    norm = iv.sqrt(1 + sx * sx + sy * sy)
    s0 = null(SETUP["s0"])
    return dict(x=null(SETUP["b"]), z=C(-SETUP["L0"]), q=(s0[0] / norm, s0[1] / norm), Z=C(1 / norm))


def real_positive(z, what):
    need(lo(z.re) > 0 and lo(z.im) <= 0 <= hi(z.im), what + " is not certified real and positive")


def refract(state, face, na, sign, physical, first):
    c, s, nb = face
    x, z, q, Z = state["x"], state["z"], state["q"], state["Z"]
    r = (q[0] / Z, q[1] / Z)
    tau = (c - z + dot(s, x)) / (1 - dot(s, r))
    x = (x[0] + tau * r[0], x[1] + tau * r[1])
    z = z + tau
    P = Z - dot(s, q)
    D = 1 + s[0] * s[1]
    rad = P * P + D * (nb * nb - na * na)
    if physical:
        real_positive(P, "P")
        real_positive(rad, "radicand")
        if not first:
            real_positive(tau, "axial travel")
    E = csqrt(rad, sign)
    mu = (E - P) / D
    q = (q[0] - mu * s[0], q[1] - mu * s[1])
    Z = Z + mu
    if physical:
        real_positive(Z, "axial momentum")
    return dict(x=x, z=z, q=q, Z=Z)


def run(theta, signs):
    """State after the last face of the prisms whose angles are given. signs: one per face."""
    st = launch()
    na = iv.mpf(1)
    physical = True
    for k, f in enumerate(faces(theta)):
        physical = physical and signs[k] > 0
        st = refract(st, f, na, signs[k], physical, k == 0)
        na = f[2]
    return st


def at_plane(state, zplane):
    t = C(zplane) - state["z"]
    return (state["x"][0] + t * state["q"][0] / state["Z"], state["x"][1] + t * state["q"][1] / state["Z"])


def last_prism(L, k):
    """Quantities of Sections 5 and 6 for the last prism of level L at the configuration of tick k."""
    ca = vertex(L - 1)
    up = [angle(j, k) for j in range(L - 1)]
    st = launch() if L == 1 else run(up, [1] * (2 * (L - 1)))
    q, Z, p = st["q"], st["Z"], at_plane(st, ca)
    a, b = null(SETUP["sa"][L - 1]), null(SETUP["sb"][L - 1])
    n = iv.mpf(SETUP["n"][L - 1])
    nu = C(n * n - 1)
    h = SETUP["h"][L - 1]
    r = (q[0] / Z, q[1] / Z)
    da = p[1] / r[1]
    ell = C(screen_z(L) - ca) + da
    db = da + h
    Da, Db = 1 + a[0] * a[1], 1 + b[0] * b[1]
    Xab = 2 * a[0] - b[0] + b[1] * a[0] * a[0]
    den = a[0] * Db - Xab
    tau = 2 * (a[0] * h + da * (a[0] - b[0])) / Xab
    rho = (-(a[0] * a[0]) * Db + b[0] * Xab) / den
    rhom = (Db + b[1] * Xab) / den
    kappa = [-(b[0] * ell), -(a[0] * ell), -(a[0] * tau) + (ell - tau) * rho]
    lam = [(ell - 2 * db) / b[0], (ell - 2 * da) / a[0], (tau - 2 * da) / a[0] + (ell - tau) * rhom]
    return dict(q=q, Z=Z, a=a, b=b, nu=nu, h=h, ell=ell, Da=Da, Db=Db, Xab=Xab, den=den, kappa=kappa,
                lam=lam, Pi=[x * y for x, y in zip(kappa, lam)], flat=screen_z(L) - ca)


def pmul(u, v):
    out = [ZERO] * (len(u) + len(v) - 1)
    for i, x in enumerate(u):
        for j, y in enumerate(v):
            out[i + j] = out[i + j] + x * y
    return out


def padd(u, v):
    n = max(len(u), len(v))
    return [(u[i] if i < len(u) else ZERO) + (v[i] if i < len(v) else ZERO) for i in range(n)]


def radicand_polys(P):
    """zeta^2 E_a^2 (degree 4) and zeta^4 N (degree 8), ascending coefficients."""
    q, Z, a, b, nu, Da, Db = P["q"], P["Z"], P["a"], P["b"], P["nu"], P["Da"], P["Db"]
    pa = [-(a[1] * q[0]) / 2, Z, -(a[0] * q[1]) / 2]                       # zeta P_a
    A2 = padd(pmul(pa, pa), [ZERO, ZERO, Da * nu])                           # zeta^2 E_a^2
    g = (1 + (a[0] * b[1] + a[1] * b[0]) / 2) / Da
    pU = padd([-(b[1] * q[0]) / 2, Z, -(b[0] * q[1]) / 2], [-(g * c) for c in pa])
    R2 = padd(padd(pmul(pU, pU), [g * g * c for c in A2]), [ZERO, ZERO, -(Db * nu)])
    S1 = [2 * g * c for c in pU]
    N8 = padd(pmul(R2, R2), [-c for c in pmul(pmul(S1, S1), A2)])
    return A2, N8


def horner(coeffs, z):
    acc = ZERO
    for c in reversed(coeffs):
        acc = acc * z + c
    return acc


def simple_zeros(coeffs, name):
    """Certify nonzero end coefficients and n simple zeros. Returns the zero boxes and the smallest gap."""
    n = len(coeffs) - 1
    need(coeffs[0].lower() > 0 and coeffs[n].lower() > 0, name + ": an end coefficient is not certified nonzero")
    approx = mp.polyroots([c.mid() for c in reversed(coeffs)], maxsteps=4000, extraprec=4 * PREC)
    pts = [point(z) for z in approx]
    radii = []
    for i, zi in enumerate(pts):
        prod = iv.mpf(1)
        for j, zj in enumerate(pts):
            if j != i:
                sep = (zi - zj).lower()
                need(sep > 0, name + ": approximate zeros coincide")
                prod = prod * iv.mpf(sep)
        bound = n * iv.mpf(horner(coeffs, zi).upper()) / (iv.mpf(coeffs[n].lower()) * prod)
        radii.append(hi(bound))
    gap = None
    for i, j in itertools.combinations(range(n), 2):
        sep, both = (pts[i] - pts[j]).lower(), hi(iv.mpf(radii[i]) + iv.mpf(radii[j]))
        need(sep > both, name + ": two inclusion discs meet")
        room = sep - both                    # printed only
        gap = room if gap is None else min(gap, room)
    boxes = []
    for zi, ri in zip(pts, radii):
        e = iv.mpf([-ri, ri])
        boxes.append(C(zi.re + e, zi.im + e))
    return boxes, gap, max(radii)


# ---------------------------------------------------------------- second-order Taylor arithmetic

class J:
    """Value, gradient and Hessian in d real variables, complex interval coefficients."""
    __slots__ = ("v", "g", "h")

    def __init__(self, v, g, h):
        self.v, self.g, self.h = v, g, h

    @staticmethod
    def const(c, d):
        return J(C.lift(c), [ZERO] * d, [[ZERO] * d for _ in range(d)])

    def lift(self, o):
        return o if isinstance(o, J) else J.const(o, len(self.g))

    def __add__(self, o):
        o = self.lift(o)
        d = len(self.g)
        return J(self.v + o.v, [self.g[i] + o.g[i] for i in range(d)],
                 [[self.h[i][j] + o.h[i][j] for j in range(d)] for i in range(d)])

    __radd__ = __add__

    def __neg__(self):
        return J(-self.v, [-x for x in self.g], [[-x for x in row] for row in self.h])

    def __sub__(self, o):
        return self + (-self.lift(o))

    def __rsub__(self, o):
        return self.lift(o) - self

    def __mul__(self, o):
        o = self.lift(o)
        d = len(self.g)
        return J(self.v * o.v, [self.g[i] * o.v + self.v * o.g[i] for i in range(d)],
                 [[self.h[i][j] * o.v + self.g[i] * o.g[j] + self.g[j] * o.g[i] + self.v * o.h[i][j]
                   for j in range(d)] for i in range(d)])

    __rmul__ = __mul__

    def inverse(self):
        d = len(self.g)
        w = ONE / self.v
        w2 = w * w
        return J(w, [-(self.g[i] * w2) for i in range(d)],
                 [[-(self.h[i][j] * w2) + 2 * self.g[i] * self.g[j] * w2 * w for j in range(d)] for i in range(d)])

    def __truediv__(self, o):
        return self * self.lift(o).inverse()

    def __rtruediv__(self, o):
        return self.lift(o) * self.inverse()


def jsqrt(a):
    """Square root of a series whose value is certified real and positive."""
    real_positive(a.v, "radicand of an earlier face")
    d = len(a.g)
    s = csqrt(a.v)
    half = ONE / (2 * s)
    quarter = ONE / (4 * s * s * s)
    return J(s, [a.g[i] * half for i in range(d)],
             [[a.h[i][j] * half - a.g[i] * a.g[j] * quarter for j in range(d)] for i in range(d)])


def entering_momentum_series(L, k):
    """Momentum of the ray that enters prism L as a second-order series in the earlier angles."""
    d = L - 1
    sx, sy = iv.mpf(SETUP["s0"][0]), iv.mpf(SETUP["s0"][1])
    norm = iv.sqrt(1 + sx * sx + sy * sy)
    s0 = null(SETUP["s0"])
    q = [J.const(s0[0] / norm, d), J.const(s0[1] / norm, d)]
    Z = J.const(C(1 / norm), d)
    for j in range(d):
        th = angle(j, k)
        zv, zc = C(iv.cos(th), iv.sin(th)), C(iv.cos(th), -iv.sin(th))
        zeta = J.const(zv, d)
        zeta.g = list(zeta.g)
        zeta.g[j] = I * zv
        zeta.h = [list(row) for row in zeta.h]
        zeta.h[j][j] = -zv
        zinv = J.const(zc, d)
        zinv.g = list(zinv.g)
        zinv.g[j] = -(I * zc)
        zinv.h = [list(row) for row in zinv.h]
        zinv.h[j][j] = -zc
        a, b = null(SETUP["sa"][j]), null(SETUP["sb"][j])
        n = iv.mpf(SETUP["n"][j])
        nu = C(n * n - 1)
        for sl, step in ((a, nu), (b, -nu)):
            s = (zeta * sl[0], zinv * sl[1])
            P = Z - (s[0] * q[1] + s[1] * q[0]) / 2
            D = 1 + sl[0] * sl[1]
            E = jsqrt(P * P + D * step)
            mu = (E - P) / D
            q = [q[0] - mu * s[0], q[1] - mu * s[1]]
            Z = Z + mu
            real_positive(P.v, "P of an earlier face")
            real_positive(Z.v, "axial momentum after an earlier face")
    return q, Z


def hessian_determinants(L, k, boxes, A2):
    """|det Hess(log beta)| lower bounds for the zero boxes of the quartic, by implicit differentiation."""
    d = L - 1
    q, Z = entering_momentum_series(L, k)
    a = null(SETUP["sa"][L - 1])
    n = iv.mpf(SETUP["n"][L - 1])
    Da = 1 + a[0] * a[1]
    pa = [-(q[0] * a[1]) / 2, Z, -(q[1] * a[0]) / 2]
    c = [J.const(0, d) for _ in range(5)]
    for i in range(3):
        for j in range(3):
            c[i + j] = c[i + j] + pa[i] * pa[j]
    c[2] = c[2] + Da * C(n * n - 1)
    for i in range(5):                       # the series must reproduce the coefficients used for the zeros
        diff = c[i].v - A2[i]
        need(lo(diff.re) <= 0 <= hi(diff.re) and lo(diff.im) <= 0 <= hi(diff.im), "series and trace disagree")
    out = []
    for beta in boxes:
        pw = [ONE]
        for _ in range(4):
            pw.append(pw[-1] * beta)
        Qb = sum((i * c[i].v * pw[i - 1] for i in range(1, 5)), ZERO)
        Qbb = sum((i * (i - 1) * c[i].v * pw[i - 2] for i in range(2, 5)), ZERO)
        Qt = [sum((c[i].g[u] * pw[i] for i in range(5)), ZERO) for u in range(d)]
        Qbt = [sum((i * c[i].g[u] * pw[i - 1] for i in range(1, 5)), ZERO) for u in range(d)]
        Qtt = [[sum((c[i].h[u][v] * pw[i] for i in range(5)), ZERO) for v in range(d)] for u in range(d)]
        b1 = [-(Qt[u] / Qb) for u in range(d)]
        b2 = [[-((Qtt[u][v] + Qbt[u] * b1[v] + Qbt[v] * b1[u] + Qbb * b1[u] * b1[v]) / Qb) for v in range(d)]
              for u in range(d)]
        H = [[b2[u][v] / beta - b1[u] * b1[v] / (beta * beta) for v in range(d)] for u in range(d)]
        det = H[0][0] if d == 1 else H[0][0] * H[1][1] - H[0][1] * H[1][0]
        out.append(det.lower())
    return out


def spots(L, k, signs):
    theta = [angle(j, k) for j in range(L)]
    return at_plane(run(theta, signs), screen_z(L))


def certify(k, L):
    P = last_prism(L, k)
    a, b = P["a"], P["b"]
    report = {}
    nd = dict(q_minus=P["q"][1], alpha=a[0], beta=b[0], nu=P["nu"], ell=P["ell"], X_ab=P["Xab"],
              alphaDb_minus_Xab=P["den"], kappa_3=P["kappa"][2])
    for name, v in nd.items():
        need(v.lower() > 0, f"(N) {name} is not certified nonzero")
    report["N"] = min(v.lower() for v in nd.values())

    A2, N8 = radicand_polys(P)
    boxesA, gapA, radA = simple_zeros(A2, "(T1)")
    _, gapN, radN = simple_zeros(N8, "(T2)")
    report["T1"], report["T2"] = gapA, gapN
    report["ends"] = min(N8[0].lower(), N8[8].lower(), A2[0].lower(), A2[4].lower())
    report["radius"] = max(radA, radN)

    kap = P["kappa"]
    seps = [(kap[i] - kap[j]).lower() for i, j in ((0, 1), (0, 2), (1, 2))]
    need(min(seps) > 0, "(T3) two growth constants are not certified different")
    report["T3"] = min(seps)

    Pi, h = P["Pi"], P["h"]

    def H(i, j):
        e = (Pi[i - 1] - Pi[j - 1]) / (2 * h)
        return (e - Pi[j - 1] / e) / 2

    ims = []
    for i, j in ((1, 3), (3, 1), (2, 3), (3, 2)):
        m = mig(H(i, j).im)
        need(m > 0, f"(Lab) Im H_{i}{j} is not certified nonzero")
        ims.append(m)
    report["Lab"] = min(ims)
    h12, h21 = H(1, 2), H(2, 1)
    dist = P["flat"] - h                        # d of this level
    need(lo(h12.re) <= P["flat"] <= hi(h12.re), "H_12 does not contain h + d")
    need(lo(h21.re) <= -dist <= hi(h21.re), "H_21 does not contain -d")

    if L >= 2:
        dets = hessian_determinants(L, k, boxesA, A2)
        need(min(dets) > 0, "(S1) a Hessian determinant is not certified nonzero")
        report["S1"] = min(dets)
        setB = [spots(L, k, [1] * (2 * L - 2) + [s1, s2]) for s1 in (1, -1) for s2 in (1, -1)]
        setA = [spots(L, k, [1] * (2 * L - 4) + [-1, s0, s1, s2])
                for s0 in (1, -1) for s1 in (1, -1) for s2 in (1, -1)]
        gaps = []
        for x in setA:
            for y in setB:
                sep = max((x[0] - y[0]).lower(), (x[1] - y[1]).lower())
                need(sep > 0, "(S4) two spots are not certified different")
                gaps.append(sep)
        report["S4"] = min(gaps)
        own = [max((x[0] - y[0]).lower(), (x[1] - y[1]).lower()) for x, y in itertools.combinations(setB, 2)]
        need(min(own) > 0, "the four sheets of the last prism are not certified different")
        report["four"] = min(own)
    return report


def main():
    print(f"Interval arithmetic, {PREC} bits. Every number is a certified lower bound.")
    for k in (0, 1):
        print(f"\nConfiguration of sample time {k}")
        for L in (1, 2, 3):
            r = certify(k, L)
            line = (f"  level {L}: (N) {mp.nstr(r['N'], 4)}   (T1) gap {mp.nstr(r['T1'], 4)}   (T2) gap {mp.nstr(r['T2'], 4)}"
                    f"   end coefficients {mp.nstr(r['ends'], 3)}   (T3) {mp.nstr(r['T3'], 4)}   (Lab) {mp.nstr(r['Lab'], 4)}")
            if L >= 2:
                line += (f"   (S1) {mp.nstr(r['S1'], 4)}   (S4) {mp.nstr(r['S4'], 4)}"
                         f"   four sheets {mp.nstr(r['four'], 4)}")
            print(line)
            print(f"           largest inclusion radius {mp.nstr(r['radius'], 3)}")
    print("\nPASS: conditions (N), (T1), (T2), (T3), Lemma 6.2(b), (S1), (S2), (S3), (S4) are certified at x_0"
          " for the configurations of sample times 0 and 1 and for every level.")


if __name__ == "__main__":
    main()
