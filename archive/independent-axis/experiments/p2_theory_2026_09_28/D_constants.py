"""Exact checks of the counting and summation identities used in
D_plate_state_reduction.md (target D), and evaluation of the explicit
constants quoted there. Exact integer enumeration and sympy summation only;
the final table evaluates closed-form expressions to 30 digits and rounds
upper bounds up. Run from the repo root:

    python experiments/p2_theory_2026_09_28/D_constants.py
"""
import itertools
import sympy as sp

ok_all = True


def report(name, cond):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"{name:60s} {'OK' if cond else 'FAIL'}")


# ---------------------------------------------------- lattice point counts
def count_l1_le(P, R):
    rng = range(-R, R + 1)
    return sum(1 for m in itertools.product(rng, repeat=P)
               if sum(abs(x) for x in m) <= R)


def count_l1_eq(P, r):
    rng = range(-r, r + 1)
    return sum(1 for m in itertools.product(rng, repeat=P)
               if sum(abs(x) for x in m) == r)


L2 = lambda K: 2 * K**2 + 2 * K + 1
L3 = lambda K: sp.Rational(4 * K**3 + 6 * K**2 + 8 * K + 3, 3)
report("L_2(Kmax) = 2 Kmax^2 + 2 Kmax + 1, Kmax = 0..15",
       all(count_l1_le(2, K) == L2(K) for K in range(16)))
report("L_3(Kmax) = (4 Kmax^3 + 6 Kmax^2 + 8 Kmax + 3)/3, Kmax = 0..10",
       all(count_l1_le(3, K) == L3(K) for K in range(11)))
report("#{m in Z^2 : |m|_1 = r} = 4 r, r = 1..15",
       all(count_l1_eq(2, r) == 4 * r for r in range(1, 16)))
report("#{m in Z^3 : |m|_1 = r} = 4 r^2 + 2, r = 1..10",
       all(count_l1_eq(3, r) == 4 * r**2 + 2 for r in range(1, 11)))
print("largest Kmax with L_2 <= 200:", max(K for K in range(50) if L2(K) <= 200),
      " L_2 =", L2(max(K for K in range(50) if L2(K) <= 200)))
print("largest Kmax with L_3 <= 200:", max(K for K in range(50) if L3(K) <= 200),
      " L_3 =", L3(max(K for K in range(50) if L3(K) <= 200)))

# ---------------------------------------------------- geometric sums
x = sp.symbols('x', positive=True)      # x = exp(-sigma) in (0, 1)
R = sp.symbols('R', integer=True, positive=True)
r = sp.symbols('r', integer=True)
S1 = sp.summation(r * x**r, (r, R, sp.oo))
S2 = sp.summation(r**2 * x**r, (r, R, sp.oo))
S0 = sp.summation(x**r, (r, R, sp.oo))
S1_claim = x**R * (R - (R - 1) * x) / (1 - x)**2
S2_claim = x**R * (R**2 * (1 - x)**2 + 2 * R * x * (1 - x) + x * (1 + x)) / (1 - x)**3
S0_claim = x**R / (1 - x)


def piecewise_first(expr):
    """sympy returns Piecewise((value, |x|<1), ...); take the |x|<1 branch."""
    if isinstance(expr, sp.Piecewise):
        return expr.args[0][0]
    return expr


report("sum_{r>=R} x^r == x^R/(1-x)",
       sp.simplify(piecewise_first(S0) - S0_claim) == 0)
report("sum_{r>=R} r x^r == x^R (R - (R-1) x)/(1-x)^2",
       sp.simplify(piecewise_first(S1) - S1_claim) == 0)
report("sum_{r>=R} r^2 x^r == x^R [R^2(1-x)^2 + 2R x(1-x) + x(1+x)]/(1-x)^3",
       sp.simplify(piecewise_first(S2) - S2_claim) == 0)
kk = sp.symbols('kk', integer=True)
T0 = 1 + 2 * piecewise_first(sp.summation(x**kk, (kk, 1, sp.oo)))
T1 = 2 * piecewise_first(sp.summation(kk * x**kk, (kk, 1, sp.oo)))
report("sum_{k in Z} x^|k| == (1+x)/(1-x)",
       sp.simplify(T0 - (1 + x) / (1 - x)) == 0)
report("sum_{k in Z} |k| x^|k| == 2x/(1-x)^2",
       sp.simplify(T1 - 2 * x / (1 - x)**2) == 0)

# ---------------------------------------------------- explicit constants
print()
prec = 30
deg = sp.pi / 180
beta_max = 25 * deg
Qbound = 5 + 21 * sp.tan(beta_max) + 6 * sp.tan(sp.asin(sp.sin(beta_max) / sp.Rational(13, 10)))
print("|Q| bound  5 + 21 tan 25deg + 6 tan(asin(sin 25deg / 1.3)) =",
      sp.N(Qbound, prec))
print("sin 18deg =", sp.N(sp.sin(18 * deg), prec))
print("tan 25deg =", sp.N(sp.tan(beta_max), prec))


def tail2(M, sig, Kmax):
    """P = 2 tail bound: 4 M sum_{r > Kmax} r e^{-sig r}."""
    xx = sp.exp(-sig)
    Rr = Kmax + 1
    return 4 * M * xx**Rr * (Rr - (Rr - 1) * xx) / (1 - xx)**2


def tail3(M, sig, Kmax):
    """P = 3 tail bound: M sum_{r > Kmax} (4 r^2 + 2) e^{-sig r}."""
    xx = sp.exp(-sig)
    Rr = Kmax + 1
    s2 = xx**Rr * (Rr**2 * (1 - xx)**2 + 2 * Rr * xx * (1 - xx) + xx * (1 + xx)) / (1 - xx)**3
    s0 = xx**Rr / (1 - xx)
    return M * (4 * s2 + 2 * s0)


def S1_const(sig1, sig2):
    """sum_m |m|_1 e^{-sig1|m1| - sig2|m2|} (times M gives the derivative sum)."""
    x1, x2 = sp.exp(-sig1), sp.exp(-sig2)
    return (2 * x1 / (1 - x1)**2) * ((1 + x2) / (1 - x2)) + (2 * x2 / (1 - x2)**2) * ((1 + x1) / (1 - x1))


def up(v, digits=3):
    """Round a positive exact value UP to `digits` significant digits
    (30-digit evaluation; the quoted table entries are these values)."""
    v = sp.N(v, 40)
    e = sp.floor(sp.log(v, 10)) - (digits - 1)
    q = sp.ceiling(v / sp.Integer(10)**e)
    return sp.N(q * sp.Integer(10)**e, digits)


print("\ntau_2(Kmax)/M  (P = 2 tail factor, sigma = min(sigma_1, sigma_2)), rounded UP:")
for sig in [sp.Rational(1, 4), sp.Rational(1, 2), 1, 2]:
    row = [f"{str(up(tail2(1, sig, Km))):>12}" for Km in (4, 6, 9, 12, 20)]
    print(f"  sigma = {str(sig):4s}  Kmax = 4, 6, 9, 12, 20:", *row)
print("\ntau_3(Kmax)/M  (P = 3 tail factor), rounded UP:")
for sig in [sp.Rational(1, 4), sp.Rational(1, 2), 1, 2]:
    row = [f"{str(up(tail3(1, sig, Km))):>12}" for Km in (2, 4, 6, 9)]
    print(f"  sigma = {str(sig):4s}  Kmax = 2, 4, 6, 9:", *row)
print("\nS_1(sigma, sigma)/M = sum |m|_1 e^{-sigma |m|_1} (P = 2), rounded UP to 4 digits:")
for sig in [sp.Rational(1, 4), sp.Rational(1, 2), 1, 2]:
    print(f"  sigma = {str(sig):4s}:", up(S1_const(sig, sig), 4))

# ---------------------------------------------------- Remark (iii): separation
# L distinct points on the circle R/20Z: minimum separation delta <= 20/L Hz
# (pigeonhole). Montgomery-Vaughan form sigma_min^2 >= K - 20/delta gives
# sqrt(L K)/sigma_min >= sqrt(L) sqrt(K/(K - L)) (equality for equally spaced).
print("\nRemark (iii): separation and the Montgomery-Vaughan factor at K = 200")
Kc = 200
for Km in (2, 6, 9):
    Lc = L2(Km)
    print(f"  Kmax = {Km}: L = {Lc}, delta <= 20/L = {sp.N(sp.Rational(20, Lc), 6)} Hz")
print("  largest Kmax with 20/L_2 >= 1 Hz:", max(K for K in range(30) if sp.Rational(20, L2(K)) >= 1))
print("  largest Kmax with 20/L_2 >= 0.2 Hz:", max(K for K in range(30) if sp.Rational(20, L2(K)) >= sp.Rational(1, 5)))
fac = sp.sqrt(L2(9)) * sp.sqrt(sp.Rational(Kc, Kc - L2(9)))
print("  best factor sqrt(L) sqrt(K/(K - L)) at Kmax = 9:", sp.N(fac, 8),
      "(sqrt(K/(K - L)) =", sp.N(sp.sqrt(sp.Rational(Kc, Kc - L2(9))), 8), ")")
print("  eps_G <= a eta + b tau(9):  a = sqrt(2) factor =", sp.N(sp.sqrt(2) * fac, 8),
      "-> 61.73;  b = factor + 1 =", sp.N(fac + 1, 8), "-> 44.65")
print("  P = 3, Kmax = 4: sqrt(K/(K - L_3)) =", sp.N(sp.sqrt(sp.Rational(Kc, Kc - L3(4))), 8))
print("  drift sharpening sqrt(K(2K-1)/(6(K-1)))/sqrt(K) at K = 200:",
      sp.N(sp.sqrt(sp.Rational(Kc * (2 * Kc - 1), 6 * (Kc - 1))) / sp.sqrt(Kc), 6))
print("\nsqrt(L_2) for Kmax = 4, 6, 9:", [sp.N(sp.sqrt(L2(Km)), 6) for Km in (4, 6, 9)])
print("sqrt(L_3) for Kmax = 2, 4:", [sp.N(sp.sqrt(L3(Km)), 6) for Km in (2, 4)])

# ---------------------------------------------------- guards, Proposition 2.4
print("\nProposition 2.4: one-prism guards on the prior box (beta 25 deg, phi 18 deg, n in [1.3, 1.8])")
S = sp.sin(beta_max)
phi_max = 18 * deg
n_lo, n_hi = sp.Rational(13, 10), sp.Rational(9, 5)
a_lo = sp.asin(S / n_lo)                       # largest internal angle (n = 1.3)
print("  a_2 max (n = 1.3) [deg]           =", sp.N(a_lo / deg, 8))
print("  entry tir 1 - S^2/1.69            =", sp.N(1 - S**2 / n_lo**2, 8))
print("  entry fwd cos a_2                 =", sp.N(sp.cos(a_lo), 8))
bracket = S * sp.cos(phi_max) + sp.sqrt(n_hi**2 - S**2) * sp.sin(phi_max)
print("  n sin(a+phi) at corner            =", sp.N(bracket, 8))
print("  exit tir 1 - bracket^2            =", sp.N(1 - bracket**2, 8))
c_corner = sp.asin(bracket)
print("  c at corner [deg]                 =", sp.N(c_corner / deg, 8))
print("  theta_out at corner [deg]         =", sp.N((c_corner - phi_max) / deg, 8))
print("  exit fwd cos(theta_out)           =", sp.N(sp.cos(c_corner - phi_max), 8))
# Opposite signs (beta >= 0 > phi, after the odd symmetry (S, s) -> (-S, -s)):
# |S cos phi - sqrt(n^2 - S^2) sin|phi|| <= max(S cos phi, sqrt(n^2 - S^2) sin|phi|);
# the second term is largest at S = 0, n = 1.8 (corrected after AUDIT_D.md;
# the first version evaluated it at S = sin 25 deg and printed 0.54068).
opp = sp.Max(S * sp.cos(phi_max), n_hi * sp.sin(phi_max))
print("  opposite-sign |sin c| bound       =", sp.N(opp, 8), "(= 1.8 sin 18 deg)",
      " |c| <= [deg]", sp.N(sp.asin(opp) / deg, 8),
      " |theta_out| <= [deg]", sp.N(sp.asin(opp) / deg + 18, 8))
print("  opposite-sign exit tir >=         ", sp.N(1 - opp**2, 8))
print("  monotonicity check sin18 sin25/sqrt(1.69 - S^2) =",
      sp.N(sp.sin(phi_max) * S / sp.sqrt(n_lo**2 - S**2), 8), " < cos 18 =", sp.N(sp.cos(phi_max), 8))
print("  exit graze 1 - tan18 tan(a_2 max) =", sp.N(1 - sp.tan(phi_max) * sp.tan(a_lo), 8))
print("  P = 3 Q bound 5 + 36 tan25 + 9 tan(a_2 max) =", sp.N(5 + 36 * sp.tan(beta_max) + 9 * sp.tan(a_lo), 8))
print("  P = 3 p' bound 5 + 15 tan25 + 3 tan(a_2 max) =", sp.N(5 + 15 * sp.tan(beta_max) + 3 * sp.tan(a_lo), 8))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECK FAILED")
