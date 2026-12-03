"""H_04: (i) control of the order-2 dictionary for t and l at sigma = 0;
(ii) the minimal annihilating operator of X at nonzero incidence, computed by
exact linear algebra in the function field K = Q(s)[c, rho] on one exact
rational instance (n = 13/10, sigma = 1/2, kappa = 6/5, d = 100, Q = 2).

Order-2 dictionary (note, Theorem H3): if p2 y'' + p1 y' + p0 y = 0 in s and
f(u) = y(A u), then
    p2(AU) [D K^2 - U K] zeta + A p1(AU)(U^2 - 1) K zeta + A^2 p0(AU)(U^2 - 1) D zeta = 0.
"""
import sympy as sp
import mpmath as mp
from sympy import QQ
from sympy.polys.fields import field

s = sp.Symbol('s'); n = sp.Symbol('n'); u = sp.Symbol('u')

# ---------- (i) order-2 dictionary control ----------
mu = n**2 + 1
op_t = [s**2*(s - 1)*(s + 1)*(n*s - 1)*(n*s + 1)*(n**2*s**2 + s**2 - 1),
        s*(3*n**4*s**6 - 2*n**4*s**4 + 3*n**2*s**6 - 3*n**2*s**4 - n**2*s**2 - 2*s**4 - s**2 + 3),
        n**2*s**2 + s**2 - 3]
op_l = [s*(s - 1)*(s + 1)*(n*s - 1)**2*(n*s + 1)**2*(n**2*s**2 + s**2 - 2)*(n**2*s**2 + s**2 - 1),
        (n*s - 1)*(n*s + 1)*(3*n**6*s**8 + 6*n**4*s**8 - 13*n**4*s**6 + n**4*s**4 + 3*n**2*s**8 - 17*n**2*s**6 + 16*n**2*s**4 + n**2*s**2 - 4*s**6 + 13*s**4 - 7*s**2 - 2),
        -2*s**3*(n - 1)*(n + 1)*(3*n**2*s**2 + s**2 - 4)]
mp.mp.dps = 50
Av = sp.Rational(3, 10); nv = sp.Rational(3, 2)
M = 512
def fourier(fun, kmax=45):
    vals = [fun(mp.cos(2 * mp.pi * j / M)) for j in range(M)]
    out = {}
    for kk in range(0, kmax):
        acc = mp.mpf(0)
        for j in range(M):
            acc += vals[j] * mp.cos(2 * mp.pi * j * kk / M)
        out[kk] = acc / M; out[-kk] = out[kk]
    return out
A_ = mp.mpf(3) / 10; n_ = mp.mpf(3) / 2
def tfun(uu):
    ss = A_ * uu
    return ss * (n_ * mp.sqrt(1 - n_**2 * ss**2) - mp.sqrt(1 - ss**2)) / (1 - (n_**2 + 1) * ss**2)
def lfun(uu):
    ss = A_ * uu
    return (1 - n_**2 * ss**2) / (1 - (n_**2 + 1) * ss**2) - n_ * ss**2 * mp.sqrt(1 - ss**2) * mp.sqrt(1 - n_**2 * ss**2) / ((1 - ss**2) * (1 - (n_**2 + 1) * ss**2))
def polyU(expr_u, seq, kk):
    P = sp.Poly(sp.expand(expr_u), u)
    acc = mp.mpf(0)
    for (e,), co in P.terms():
        for j in range(e + 1):
            acc += mp.mpf(sp.Rational(co)) * mp.binomial(e, j) / mp.mpf(2)**e * seq(kk - (e - 2 * j))
    return acc
for name, op, fun in [('t', op_t, tfun), ('l', op_l, lfun)]:
    Z = fourier(fun)
    P2 = sp.expand(op[0].subs({s: Av * u, n: nv}))
    P1 = sp.expand(Av * op[1].subs({s: Av * u, n: nv}) * (u**2 - 1))
    P0 = sp.expand(Av**2 * op[2].subs({s: Av * u, n: nv}) * (u**2 - 1))
    K2 = lambda j: j * j * Z[j]
    K1 = lambda j: j * Z[j]
    DK2 = lambda j: ((j - 1)**2 * Z[j - 1] - (j + 1)**2 * Z[j + 1]) / 2
    UK1 = lambda j: ((j - 1) * Z[j - 1] + (j + 1) * Z[j + 1]) / 2
    Dz = lambda j: (Z[j - 1] - Z[j + 1]) / 2
    worst = mp.mpf(0); scale = mp.mpf(0)
    for kk in range(0, 20):
        val = polyU(P2, DK2, kk) - polyU(P2, UK1, kk) + polyU(P1, K1, kk) + polyU(P0, Dz, kk)
        worst = max(worst, abs(val)); scale = max(scale, abs(polyU(P2, DK2, kk)))
    print("(i) order-2 recurrence for %s: max residual k=0..19: %s (term scale %s)" % (name, mp.nstr(worst, 3), mp.nstr(scale, 3)))

# ---------- (ii) minimal operator at nonzero incidence, exact ----------
Fs, S = field("s", QQ)
nq = QQ(13, 10); sg = QQ(1, 2); kp = QQ(6, 5); dq = QQ(100); Qq = QQ(2)
tau = sg / kp
one = Fs(1)
c2 = 1 - S**2                       # c^2
ar = 1 - sg**2 * (1 - S**2) - kp**2 * S**2   # rho^2 = ar + br c
br = -2 * sg * kp * S
# element = (e0, e1, e2, e3) meaning e0 + e1 c + e2 rho + e3 c rho
def mul(x, y):
    a0, a1, a2, a3 = x; b0, b1, b2, b3 = y
    # c*c = c2 ; rho*rho = ar + br c ; (c rho)(c rho) = c2 (ar + br c) ; c*(c rho) = c2 rho ; rho*(c rho) = c (ar + br c) = ar c + br c2
    r0 = a0*b0 + a1*b1*c2 + (a2*b2)*ar + (a3*b3)*c2*ar + (a2*b3 + a3*b2)*br*c2
    r1 = a0*b1 + a1*b0 + (a2*b2)*br + (a3*b3)*c2*br + (a2*b3 + a3*b2)*ar
    r2 = a0*b2 + a2*b0 + (a1*b3 + a3*b1)*c2
    r3 = a0*b3 + a3*b0 + a1*b2 + a2*b1
    return (r0, r1, r2, r3)
def add(x, y): return tuple(a + b for a, b in zip(x, y))
def scal(f, x): return tuple(f * a for a in x)
def dS(f): return f.diff(S)
# derivatives of basis: c' = -S/(1-S^2) c ; rho' = rho * Nr (ar - br c)/(2 Dq), Nr = ar' + br' c + br c'
cprime_coef = -S / c2
Dqq = ar**2 - br**2 * c2
# Nr as element of Q(s)(c): ar' + (br' + br * cprime_coef) c
Nr0 = dS(ar); Nr1 = dS(br) + br * cprime_coef
# Nr (ar - br c) = (Nr0 ar - Nr1 br c2) + (Nr1 ar - Nr0 br) c
g0 = (Nr0 * ar - Nr1 * br * c2) / (2 * Dqq); g1 = (Nr1 * ar - Nr0 * br) / (2 * Dqq)
# rho' = (g0 + g1 c) rho = g0 rho + g1 c rho
def deriv(x):
    a0, a1, a2, a3 = x
    out = (dS(a0), dS(a1), dS(a2), dS(a3))
    out = add(out, (0*one, a1 * cprime_coef, 0*one, 0*one))               # a1 c'
    out = add(out, mul((0*one, 0*one, a2, 0*one), (g0, g1, 0*one, 0*one)))   # a2 rho'
    # a3 (c rho)' = a3 (c' rho + c rho') = a3 [cprime_coef c rho + c (g0 + g1 c) rho]
    out = add(out, (0*one, 0*one, a3 * g1 * c2, a3 * (cprime_coef + g0)))
    return out
# X = R0 + R1 rho, R0 = (Q g - d m N)/((1 - w^2) N), R1 = w R/((1 - w^2) N), m = s/c.
# Work with m as element of Q(s)(c): m = s c/(1 - s^2).
def inv_c(x0, x1):
    den = x0**2 - x1**2 * c2
    return (x0 / den, -x1 / den)
def mulc(x, y): return (x[0]*y[0] + x[1]*y[1]*c2, x[0]*y[1] + x[1]*y[0])
m_ = (0*one, S / c2)
w_ = (sg * one, kp * m_[1])
g_ = add(add((one, 0*one), mulc(m_, m_)), scal(-1, mulc(w_, w_)))
N_ = add((one, 0*one), scal(-tau, m_))
R_ = add(scal(dq, N_), scal(-Qq, m_))
omw2 = add((one, 0*one), scal(-1, mulc(w_, w_)))
den_ = mulc(omw2, N_)
dinv = inv_c(*den_)
R0 = mulc(add(scal(Qq, g_), scal(-dq, mulc(m_, N_))), dinv)
R1 = mulc(mulc(w_, R_), dinv)
X = (R0[0], R0[1], R1[0], R1[1])
ders = [X]
for j in range(4):
    ders.append(deriv(ders[-1]))
Mx = sp.Matrix([[sp.sympify(str(ders[j][i].as_expr())) for j in range(5)] for i in range(4)])
Mx = Mx.applyfunc(lambda e: sp.cancel(e))
r3 = Mx[:, :4].rank(simplify=True)
print("(ii) rank of [X, X', X'', X'''] over Q(s):", r3)
ns = Mx.nullspace(simplify=True)
print("(ii) nullspace dimension of [X..X''''] :", len(ns))
vec = ns[0]
dens = [sp.fraction(sp.together(e))[1] for e in vec]
L = dens[0]
for dd in dens[1:]:
    L = sp.lcm(L, dd)
co = [sp.cancel(e * L) for e in vec]
g = co[0]
for cc in co[1:]:
    g = sp.gcd(g, cc)
co = [sp.factor(sp.cancel(cc / g)) for cc in co]
degs = [sp.Poly(sp.expand(cc), s).degree() for cc in co]
print("(ii) minimal operator sum_j P_j(s) d^j/ds^j, degrees of P_0..P_4 in s:", degs)
print("(ii) leading coefficient P_4 factored:", co[4])
