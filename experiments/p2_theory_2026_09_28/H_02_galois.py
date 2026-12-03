"""H_02: exact algebraic facts behind Theorem H1 (degree 4 over C(z), Galois type).

Notation: s = tilt sine, c = cos(phi) = sqrt(1 - s^2), rho = cos(c_exit) with
rho^2 = 1 - (sigma c + kappa s)^2, rho'^2 = 1 - (kappa s - sigma c)^2 (the
conjugate under c -> -c), kappa^2 = n^2 - sigma^2.
Checks (exact sympy):
 (a) rho^2 rho'^2 = Dq(s^2) with Dq explicit, disc_{s^2} Dq = 16 sigma^2 (n^2-1) kappa^2;
 (b) Dq(1) = (n^2 - 1 - sigma^2)^2 and, when it vanishes, the cofactor;
 (c) normal incidence: X = Q a - d y1 + d n y2 - Q n y3 (four Klein components);
 (d) general incidence: X = alpha + beta c + (gam + delta c) rho with alpha..delta
     rational in s; print them factored.
"""
import sympy as sp

s, c, rho, n, sig, kap, d, Q, v = sp.symbols('s c rho n sigma kappa d Q v')

# (a)
p = kap * s; q = sig * c
rho2 = 1 - (q + p)**2
rhop2 = 1 - (p - q)**2
prod = sp.expand((rho2 * rhop2).subs(c**2, 1 - s**2))
prod = sp.expand(prod.subs(c**4, (1 - s**2)**2).subs(c**2, 1 - s**2))
prod = sp.expand(prod.subs(kap**2, n**2 - sig**2).subs(kap**4, (n**2 - sig**2)**2))
prod = sp.expand(prod.subs(kap**2, n**2 - sig**2))
Dq = sp.expand(n**4 * v**2 - 2 * (n**2 * (1 + sig**2) - 2 * sig**2) * v + (1 - sig**2)**2)
print("(a) rho^2 rho'^2 - Dq(s^2) =", sp.simplify(prod - Dq.subs(v, s**2)))
print("    disc_v Dq =", sp.factor(sp.discriminant(Dq, v)))
# (b)
print("(b) Dq(1) =", sp.factor(Dq.subs(v, 1)))
Dq_crit = sp.factor(Dq.subs(sig**2, n**2 - 1))
print("    Dq at sigma^2 = n^2 - 1:", Dq_crit)

# (c) normal incidence decomposition, sigma = 0.
cp = sp.sqrt(1 - s**2); rh = sp.sqrt(1 - n**2 * s**2)
m = s / cp
t0 = (n * m * sp.sqrt(1 + m**2 - n**2 * m**2) - m) / (1 - n**2 * m**2)   # H_01 with sigma = 0
l0 = 1 - m * t0
den = 1 - (n**2 + 1) * s**2
a_ = (1 - n**2 * s**2) / den
y1 = s * cp / den
y2 = s * rh / den
y3 = s**2 * rh * cp / ((1 - s**2) * den)
# numeric-free check: substitute a rational point and simplify exactly
for sv, nv in [(sp.Rational(1, 7), sp.Rational(3, 2)), (sp.Rational(2, 9), sp.Rational(17, 10))]:
    e1 = sp.nsimplify(0)
    lhs_t = t0.subs({s: sv, n: nv}); rhs_t = (-y1 + nv * y2).subs({s: sv, n: nv})
    lhs_l = l0.subs({s: sv, n: nv}); rhs_l = (a_ - nv * y3).subs({s: sv, n: nv})
    print("(c) at s=%s n=%s: t - (-y1+n y2) =" % (sv, nv), sp.simplify(sp.radsimp(lhs_t - rhs_t)),
          "; l - (a - n y3) =", sp.simplify(sp.radsimp(lhs_l - rhs_l)))
# symbolic proof of (c): rationalise t0 in the Klein basis
C, Rh = sp.symbols('C Rh')   # C = sqrt(1-s^2), Rh = sqrt(1-n^2 s^2)
mS = s / C
# sqrt(1 + m^2 - n^2 m^2) = Rh / C on the physical branch
tS = (n * mS * (Rh / C) - mS) / (1 - n**2 * mS**2)
lS = 1 - mS * tS
def red(e):
    e = sp.together(e)
    nu, de = sp.fraction(e)
    return nu, de
target_t = (-s * C + n * s * Rh) / den
target_l = (1 - n**2 * s**2) / den - n * s**2 * Rh * C / ((1 - s**2) * den)
for name, lhs, rhs in [("t", tS, target_t), ("l", lS, target_l)]:
    diff = sp.together(lhs - rhs)
    nu, de = sp.fraction(diff)
    nu = sp.expand(nu)
    nu = sp.expand(nu.subs(C**2, 1 - s**2).subs(Rh**2, 1 - n**2 * s**2))
    for _ in range(3):
        nu = sp.expand(nu.subs(C**3, C * (1 - s**2)).subs(Rh**3, Rh * (1 - n**2 * s**2)).subs(C**2, 1 - s**2).subs(Rh**2, 1 - n**2 * s**2))
    print("(c) symbolic:", name, "numerator of difference =", sp.simplify(nu))

# (d) general incidence: X = R0(m) + R1(m) rho with m = s/c; write R0 = alpha + beta c,
# R1 = gam + delta c, alpha..delta in Q(s, n, sigma, kappa, d, Q).
mm = s / c
tau = sig / kap
w = sig + kap * mm
g = 1 + mm**2 - w**2
N = 1 - mm * tau
R = d * N - Q * mm
R0 = (Q * g - d * mm * N) / ((1 - w**2) * N)
R1 = w * R / ((1 - w**2) * N)
def split(expr):
    """write expr (rational in s, c with c^2 = 1 - s^2) as A + B c."""
    e = sp.together(expr)
    nu, de = sp.fraction(e)
    nu = sp.Poly(sp.expand(nu), c); de = sp.Poly(sp.expand(de), c)
    def reduce_poly(P):
        a0 = 0; a1 = 0
        for (k,), co in P.terms():
            base = (1 - s**2)**(k // 2)
            if k % 2 == 0: a0 += co * base
            else: a1 += co * base
        return sp.expand(a0), sp.expand(a1)
    n0, n1 = reduce_poly(nu); d0, d1 = reduce_poly(de)
    # (n0 + n1 c)/(d0 + d1 c) = (n0 + n1 c)(d0 - d1 c)/(d0^2 - d1^2 (1-s^2))
    den2 = sp.expand(d0**2 - d1**2 * (1 - s**2))
    A0 = sp.expand(n0 * d0 - n1 * d1 * (1 - s**2))
    A1 = sp.expand(n1 * d0 - n0 * d1)
    return sp.factor(A0 / den2), sp.factor(A1 / den2)
def kred(e):
    e = sp.factor(e)
    e = e.subs(kap, sp.sqrt(n**2 - sig**2))
    return sp.factor(sp.simplify(e))
alpha, beta = split(R0)
gam, delta = split(R1)
for name, e in [("alpha", alpha), ("beta", beta), ("gamma", gam), ("delta", delta)]:
    print("(d)", name, "=", kred(e))
