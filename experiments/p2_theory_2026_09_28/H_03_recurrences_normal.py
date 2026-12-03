"""H_03: Fourier recurrences at normal incidence (sigma = 0), Theorem H3.

Dictionary (proved in the note): F(z) = sum zeta_k z^k, u = (z + 1/z)/2,
Delta = (z - 1/z)/2, theta = z d/dz = Delta d/du.  On coefficient sequences:
    u  -> U = (S + S^-1)/2,  Delta -> D = (S - S^-1)/2,  theta -> K,
with (S zeta)_k = zeta_{k-1}, (K zeta)_k = k zeta_k.  If p(s) y' = q(s) y and
f(u) = y(A u), then  p(A U) K zeta = A q(A U) D zeta.

Components at sigma = 0 (mu = n^2 + 1, den = 1 - mu s^2):
    a  = (1 - n^2 s^2)/den                        (rational)
    y1 = s sqrt(1 - s^2)/den,  y2 = s sqrt(1 - n^2 s^2)/den,
    y3 = s^2 sqrt(1-s^2) sqrt(1-n^2 s^2)/((1 - s^2) den),
    t = -y1 + n y2,  l = a - n y3,  X = d t + Q l.
This script (1) derives p_i, q_i exactly; (2) derives the order-2 operators for
t and l (LCLM of the component operators) exactly; (3) controls every
recurrence against 50-digit Fourier coefficients of one rational instance
(trapezoid rule on 512 nodes; the rule is exact up to rho^-512).
"""
import sympy as sp
import mpmath as mp

s, n, A, k = sp.symbols('s n A k')
mu = n**2 + 1
den = 1 - mu * s**2
cph = sp.sqrt(1 - s**2); rh = sp.sqrt(1 - n**2 * s**2)
comps = {
    'y1': s * cph / den,
    'y2': s * rh / den,
    'y3': s**2 * rh * cph / ((1 - s**2) * den),
}
first_order = {}
for name, y in comps.items():
    lam = sp.factor(sp.simplify(sp.diff(y, s) / y))
    num, dn = sp.fraction(sp.together(lam))
    first_order[name] = (sp.factor(dn), sp.factor(num))
    print("(1) %s: p = %s ,  q = %s" % (name, sp.factor(dn), sp.factor(num)))

# (2) order-2 operators: for solutions y_a, y_b with y' = lam y:
#     y'' - (W'/W) y' + ((la (lb' + lb^2) - lb (la' + la^2))/(lb - la)) y = 0.
def order2(la, lb):
    Wl = la + lb + (sp.diff(lb, s) - sp.diff(la, s)) / (lb - la)
    c0 = (la * (sp.diff(lb, s) + lb**2) - lb * (sp.diff(la, s) + la**2)) / (lb - la)
    P2, P1, P0 = sp.Integer(1), -Wl, c0
    tot = sp.together(sp.Matrix([P2, P1, P0]))
    dens = [sp.fraction(sp.together(e))[1] for e in [P2, P1, P0]]
    L = sp.lcm(dens[0], sp.lcm(dens[1], dens[2]))
    coeffs = [sp.factor(sp.cancel(e * L)) for e in [P2, P1, P0]]
    g = sp.gcd(coeffs[0], sp.gcd(coeffs[1], coeffs[2]))
    return [sp.factor(sp.cancel(cc / g)) for cc in coeffs]
lam = {nm: sp.cancel(sp.diff(y, s) / y) for nm, y in comps.items()}
# t = -y1 + n y2 ; l = a - n y3 with a rational
lam_a = sp.cancel(sp.diff((1 - n**2 * s**2) / den, s) / ((1 - n**2 * s**2) / den))
op_t = order2(lam['y1'], lam['y2'])
op_l = order2(lam_a, lam['y3'])
for nm, op in [('t', op_t), ('l', op_l)]:
    print("(2) operator for %s: p2 = %s" % (nm, op[0]))
    print("                     p1 = %s" % op[1])
    print("                     p0 = %s" % op[2])
    print("    degrees in s:", [sp.Poly(sp.expand(c), s).degree() for c in op])
# exact check that the operators annihilate the functions
for nm, op, f in [('t', op_t, -comps['y1'] + n * comps['y2']), ('l', op_l, (1 - n**2 * s**2) / den - n * comps['y3'])]:
    res = op[0] * sp.diff(f, s, 2) + op[1] * sp.diff(f, s) + op[2] * f
    val = [sp.nsimplify(sp.N(res.subs({s: sv, n: nv}), 40), rational=False) for sv, nv in [(sp.Rational(1, 7), sp.Rational(3, 2)), (sp.Rational(1, 5), sp.Rational(9, 5))]]
    print("(2) residual of operator on", nm, "at two rational points (40 digits):", [sp.N(v_, 5) for v_ in val])

# (3) dictionary recurrences, controlled numerically on one instance.
mp.mp.dps = 50
Av = mp.mpf(3) / 10; nv = mp.mpf(3) / 2
M = 512
def fourier(fun):
    vals = [fun(mp.cos(2 * mp.pi * j / M)) for j in range(M)]
    out = {}
    for kk in range(0, 40):
        acc = mp.mpf(0)
        for j in range(M):
            acc += vals[j] * mp.cos(2 * mp.pi * j * kk / M)
        out[kk] = acc / M
        out[-kk] = out[kk]
    return out
def mkfun(expr):
    f = sp.lambdify(s, expr.subs(n, sp.Rational(3, 2)), 'mpmath')
    return lambda u: f(Av * u)
coef = {nm: fourier(mkfun(y)) for nm, y in comps.items()}
# apply operator polynomial in U, D to sequence
def apply_poly_U(poly_u, seq, kk):
    """(poly(U) seq)_kk for poly in u given as sympy expr; U = (S + S^-1)/2."""
    P = sp.Poly(sp.expand(poly_u), sp.Symbol('u'))
    acc = mp.mpf(0)
    for (e,), co in P.terms():
        # U^e = 2^-e sum_j binom(e, j) S^(e - 2j)
        for j in range(e + 1):
            shift = e - 2 * j
            acc += mp.mpf(sp.Rational(co)) * mp.binomial(e, j) / mp.mpf(2)**e * seq(kk - shift)
    return acc
u = sp.Symbol('u')
for nm in ['y1', 'y2', 'y3']:
    p_, q_ = first_order[nm]
    pu = sp.expand(p_.subs({s: sp.Rational(3, 10) * u, n: sp.Rational(3, 2)}))
    qu = sp.expand(sp.Rational(3, 10) * q_.subs({s: sp.Rational(3, 10) * u, n: sp.Rational(3, 2)}))
    Z = coef[nm]
    Kseq = lambda j: j * Z[j]
    Dseq = lambda j: (Z[j - 1] - Z[j + 1]) / 2
    worst = mp.mpf(0); scale = mp.mpf(0)
    for kk in range(0, 25):
        lhs = apply_poly_U(pu, Kseq, kk); rhs = apply_poly_U(qu, Dseq, kk)
        worst = max(worst, abs(lhs - rhs)); scale = max(scale, abs(lhs))
    print("(3) %s: max |p(AU)K zeta - A q(AU) D zeta| over k=0..24: %s (scale %s)" % (nm, mp.nstr(worst, 3), mp.nstr(scale, 3)))
# rational component: closed form
cc = (nv**2 + 1) * Av**2
r = (1 - mp.sqrt(1 - cc)) / (1 + mp.sqrt(1 - cc))
fa = fourier(lambda uu: (1 - nv**2 * Av**2 * uu**2) / (1 - (nv**2 + 1) * Av**2 * uu**2))
worst = mp.mpf(0)
for j in range(0, 15):
    pred = (nv**2 / (nv**2 + 1) if j == 0 else 0) + r**j / ((nv**2 + 1) * mp.sqrt(1 - cc))
    worst = max(worst, abs(fa[2 * j] - pred), abs(fa[2 * j + 1]))
print("(3) a: max |zeta_2j - [n^2/(n^2+1) delta_j0 + r^j/((n^2+1) sqrt(1-c))]|, odd zeta:", mp.nstr(worst, 3))
