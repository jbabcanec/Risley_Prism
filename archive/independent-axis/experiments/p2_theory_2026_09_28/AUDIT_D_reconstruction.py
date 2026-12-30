"""Audit of D_plate_state_reduction.md, section 1 (Lemma 1.1,
Proposition 1.2, Theorem 1, Proposition 1.4) and the P = 3 counts of
section 4.

Exact integer enumeration, sympy identities proved by telescoping (not by
sympy.summation), validated interval enclosures (mpmath.iv) of the quoted
constants, and one exact counterexample to Theorem 1 as literally stated
(missing phase factor). No solver, no optical evaluation.

Run from the repo root:
    python experiments/p2_theory_2026_09_28/AUDIT_D_reconstruction.py
"""
import itertools
from fractions import Fraction

import sympy as sp
from mpmath import iv, mp, mpf

iv.prec = 80
mp.prec = 80
ok_all = True


def report(name, cond):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"{name:74s} {'OK' if cond else 'FAIL'}")


def lo(x):
    return mp.make_mpf(x._mpi_[0])


def hi(x):
    return mp.make_mpf(x._mpi_[1])


# ------------------------------------------------------------ Lemma 1.1 (a)
print("Lemma 1.1 (a): lattice counts")


def brute(P, R, eq=False):
    rng = range(-R, R + 1)
    return sum(1 for m in itertools.product(rng, repeat=P)
               if (sum(map(abs, m)) == R if eq else sum(map(abs, m)) <= R))


report("  #{|m|_1 = r} in Z^2 == 4r, r = 1..20",
       all(brute(2, r, True) == 4 * r for r in range(1, 21)))
report("  L_2 == 2K^2 + 2K + 1, K = 0..20",
       all(brute(2, K) == 2 * K * K + 2 * K + 1 for K in range(21)))
report("  #{|m|_1 = r} in Z^3 == 4r^2 + 2, r = 1..12",
       all(brute(3, r, True) == 4 * r * r + 2 for r in range(1, 13)))
report("  L_3 == (4K^3 + 6K^2 + 8K + 3)/3, K = 0..12",
       all(3 * brute(3, K) == 4 * K**3 + 6 * K**2 + 8 * K + 3 for K in range(13)))
Kr = sp.symbols('K', integer=True, nonnegative=True)
r = sp.symbols('r', integer=True, positive=True)
report("  1 + sum_{r=1}^K 4r == L_2 (symbolic)",
       sp.simplify(1 + sp.summation(4 * r, (r, 1, Kr)) - (2 * Kr**2 + 2 * Kr + 1)) == 0)
report("  1 + sum_{r=1}^K (4r^2 + 2) == L_3 (symbolic)",
       sp.simplify(1 + sp.summation(4 * r**2 + 2, (r, 1, Kr))
                   - (4 * Kr**3 + 6 * Kr**2 + 8 * Kr + 3) / 3) == 0)
L2 = {K: 2 * K * K + 2 * K + 1 for K in range(12)}
L3 = {K: Fraction(4 * K**3 + 6 * K**2 + 8 * K + 3, 3) for K in range(8)}
report("  L_2(9) = 181, L_2(10) = 221, so L_2 <= 200 iff Kmax <= 9",
       L2[9] == 181 and L2[10] == 221)
report("  L_3(4) = 129, L_3(5) = 231, so L_3 <= 200 iff Kmax <= 4",
       L3[4] == 129 and L3[5] == 231)

# ------------------------------------------------------------ Lemma 1.1 (b)
print("\nLemma 1.1 (b): series closed forms by telescoping")
x = sp.symbols('x', positive=True)
R = sp.symbols('R', integer=True, positive=True)
F0 = x**R / (1 - x)
F1 = x**R * (R - (R - 1) * x) / (1 - x)**2
F2 = x**R * (R**2 * (1 - x)**2 + 2 * R * x * (1 - x) + x * (1 + x)) / (1 - x)**3
# F_j(R) - F_j(R+1) = R^j x^R and F_j(R) -> 0 (0 < x < 1) prove F_j(R) = sum_{r>=R} r^j x^r
report("  F0(R) - F0(R+1) == x^R", sp.simplify(F0 - F0.subs(R, R + 1) - x**R) == 0)
report("  F1(R) - F1(R+1) == R x^R", sp.simplify(F1 - F1.subs(R, R + 1) - R * x**R) == 0)
report("  F2(R) - F2(R+1) == R^2 x^R", sp.simplify(F2 - F2.subs(R, R + 1) - R**2 * x**R) == 0)
xh = sp.Rational(1, 2)
report("  F_j(R) -> 0 as R -> oo (checked at x = 1/2; polynomial times x^R in general)",
       all(sp.limit(Fj.subs(x, xh), R, sp.oo) == 0 for Fj in (F0, F1, F2)))
T0 = 1 + 2 * F0.subs(R, 1)
T1 = 2 * F1.subs(R, 1)
report("  sum_Z x^|k| == (1+x)/(1-x)", sp.simplify(T0 - (1 + x) / (1 - x)) == 0)
report("  sum_Z |k| x^|k| == 2x/(1-x)^2", sp.simplify(T1 - 2 * x / (1 - x)**2) == 0)

# ------------------------------------------------------------ Proposition 1.2
print("\nProposition 1.2: tail and S_1 closed forms")
M, s_, Km = sp.symbols('M s Kmax', positive=True)
tau_note = 4 * M * sp.exp(-s_ * (Km + 1)) * (Km + 1 - Km * sp.exp(-s_)) / (1 - sp.exp(-s_))**2
tau_mine = 4 * M * F1.subs({R: Km + 1, x: sp.exp(-s_)})
report("  4 M sum_{r > Kmax} r e^{-s r} == note's tau(Kmax)", sp.simplify(tau_note - tau_mine) == 0)
x1, x2, x3 = sp.symbols('x1 x2 x3', positive=True)
T0f = lambda z: (1 + z) / (1 - z)
T1f = lambda z: 2 * z / (1 - z)**2
S1_mine = T1f(x1) * T0f(x2) + T0f(x1) * T1f(x2)     # sum (|m1| + |m2|) x1^|m1| x2^|m2|
S1_note = (2 * x1 * (1 + x2) / ((1 - x1)**2 * (1 - x2))
           + 2 * x2 * (1 + x1) / ((1 - x2)**2 * (1 - x1)))
report("  S_1 factorization == note's formula", sp.simplify(S1_mine - S1_note) == 0)
# direct truncated check of the factorization at x1 = 1/3, x2 = 1/5 (exact rationals)
xa, xb = Fraction(1, 3), Fraction(1, 5)
N_tr = 60
trunc = sum((abs(a) + abs(b)) * xa**abs(a) * xb**abs(b)
            for a in range(-N_tr, N_tr + 1) for b in range(-N_tr, N_tr + 1))
closed = Fraction(sp.Rational(S1_note.subs({x1: sp.Rational(1, 3), x2: sp.Rational(1, 5)})).p,
                  sp.Rational(S1_note.subs({x1: sp.Rational(1, 3), x2: sp.Rational(1, 5)})).q)
report("  truncated exact sum at (1/3, 1/5) below closed form, gap < 1e-25",
       0 <= closed - trunc < Fraction(1, 10**25))
S13_mine = (T1f(x1) * T0f(x2) * T0f(x3) + T0f(x1) * T1f(x2) * T0f(x3)
            + T0f(x1) * T0f(x2) * T1f(x3))
report("  P = 3 S_1 == sum_i 2x_i/(1-x_i)^2 prod_{j!=i} (1+x_j)/(1-x_j)",
       sp.simplify(S13_mine - sum(T1f(xi) * sp.Mul(*[T0f(xj) for xj in (x1, x2, x3) if xj != xi])
                                   for xi in (x1, x2, x3))) == 0)
tau3_mine = M * (4 * F2 + 2 * F0).subs({R: Km + 1, x: sp.exp(-s_)})

# ------------------------------------------------------------ quoted values
print("\nQuoted values: rigorous enclosures (upper-bound status of each quoted number)")


def ivtau2(sig, K):
    xx = iv.exp(-iv.mpf(sig))
    Rr = K + 1
    return 4 * xx**Rr * (Rr - (Rr - 1) * xx) / (1 - xx)**2


def ivtau3(sig, K):
    xx = iv.exp(-iv.mpf(sig))
    Rr = K + 1
    f2 = xx**Rr * (Rr**2 * (1 - xx)**2 + 2 * Rr * xx * (1 - xx) + xx * (1 + xx)) / (1 - xx)**3
    f0 = xx**Rr / (1 - xx)
    return 4 * f2 + 2 * f0


def ivS1(sig):
    xx = iv.exp(-iv.mpf(sig))
    return 2 * (2 * xx / (1 - xx)**2) * ((1 + xx) / (1 - xx))


table2 = {('1/4', 4): '44.2', ('1/4', 6): '33.1', ('1/4', 9): '20.1', ('1/4', 12): '11.6', ('1/4', 20): '2.33',
          ('1/2', 4): '5.46', ('1/2', 6): '2.63', ('1/2', 9): '0.791', ('1/2', 12): '0.223', ('1/2', 20): '6.32e-3',
          ('1', 4): '0.238', ('1', 6): '4.38e-2', ('1', 9): '3.05e-3', ('1', 12): '1.95e-4', ('1', 20): '1.04e-7',
          ('2', 4): '1.09e-3', ('2', 6): '2.76e-5', ('2', 9): '9.69e-8', ('2', 12): '3.11e-10', ('2', 20): '5.63e-17'}
sig_of = {'1/4': iv.mpf(1) / 4, '1/2': iv.mpf(1) / 2, '1': iv.mpf(1), '2': iv.mpf(2)}
bad2 = [(k, q) for k, q in table2.items() if not hi(ivtau2(sig_of[k[0]], k[1])) <= mpf(q)]
report("  P = 2 tail table: every quoted value is >= the formula (upper bounds)", not bad2)
S1q = {'1/4': '512.0', '1/2': '63.99', '1': '7.970', '2': '0.9508'}
badS = [(k, q) for k, q in S1q.items() if not hi(ivS1(sig_of[k])) <= mpf(q)]
report("  S_1/M values 512.0, 63.99, 7.970, 0.9508 are upper bounds", not badS)
table3 = {('1', 2): '4.49', ('1', 4): '1.39', ('1', 6): '0.340', ('1', 9): '0.0326',
          ('2', 2): '0.122', ('2', 4): '5.73e-3', ('2', 6): '2.00e-4', ('2', 9): '9.90e-7'}
for k, q in table3.items():
    v = ivtau3(sig_of[k[0]], k[1])
    status = 'upper bound' if hi(v) <= mpf(q) else 'BELOW the formula value'
    print(f"    tau_3/M s={k[0]:3s} Kmax={k[1]}: formula {mp.nstr(lo(v), 8):>14s}, quoted {q:>8s}: {status}")
bad3 = [k for k, q in table3.items() if not hi(ivtau3(sig_of[k[0]], k[1])) <= mpf(q)]
print("    quoted tau_3 values that are below the formula value:", bad3)
report("  P = 3 tail values: two quoted numbers (s=2, Kmax=2 and 9) are round-to-nearest",
       sorted(bad3) == [('2', 2), ('2', 9)])
# Remark (iii)
f02 = iv.sqrt(iv.mpf(200) / (200 - 20 / iv.mpf('0.2')))
f1 = iv.sqrt(iv.mpf(200) / (200 - 20 / iv.mpf(1)))
sqL = iv.sqrt(iv.mpf(181))
eta_coef = sqL * f1 * iv.sqrt(2)
tau_coef = sqL * f1 + 1
print("    sqrt(181) =", mp.nstr(lo(sqL), 8), " factors:", mp.nstr(lo(f02), 8), mp.nstr(lo(f1), 8))
print("    eta coefficient", mp.nstr(hi(eta_coef), 8), " tau coefficient", mp.nstr(hi(tau_coef), 8))
report("  Remark (iii): arithmetic 20.1 eta + 15.2 tau(9) at K = 200, delta = 1 Hz",
       hi(eta_coef) <= mpf('20.1') and hi(tau_coef) <= mpf('15.2'))
# Pigeonhole: L distinct points on the circle R / 20 Z have minimum circular
# separation delta <= 20 / L Hz. So delta = 1 Hz needs L <= 20 and delta =
# 0.2 Hz needs L <= 100.
print("    pigeonhole: delta <= 20/L_2(9) = 20/181 =", float(Fraction(20, 181)), "Hz")
report("  Remark (iii) premise infeasible: delta <= 20/181 < 0.2 < 1 Hz at Kmax = 9",
       Fraction(20, 181) < Fraction(1, 5))
report("  delta = 1 Hz possible only for Kmax <= 2; delta = 0.2 Hz only for Kmax <= 6",
       max(K for K in L2 if L2[K] <= 20) == 2 and max(K for K in L2 if L2[K] <= 100) == 6)
best = iv.sqrt(iv.mpf(200) / (200 - 181))
print("    best MV-form factor at Kmax = 9 (equally spaced lines):",
      mp.nstr(lo(best), 6), "; eta coefficient >=", mp.nstr(lo(sqL * best * iv.sqrt(2)), 6))
report("  at Kmax = 9, K = 200 the MV-form factor is >= sqrt(200/19) > 3.24",
       lo(best) > mpf('3.24'))
best3 = iv.sqrt(iv.mpf(200) / (200 - 129))
report("  P = 3, Kmax = 4: delta <= 20/129 Hz and MV-form factor >= sqrt(200/71) > 1.67",
       lo(best3) > mpf('1.67'))

# ------------------------------------------------------------ Theorem 1: phase factor
print("\nTheorem 1 as written: counterexample (exact)")
# Lambda = {|m|_1 <= 1} in Z^2, N = (1, 3) Hz, K = 200, t_k = k/20.
# Lines f = m . N in {0, 1, -1, 3, -3} Hz: pairwise distinct mod 20 Hz, and
# 200 (f' - f)/20 = 10 (f' - f) is an integer, so sum_k e^{2 pi i (f'-f) k/20}
# = 0 for f' != f (mod 20): E^H E = 200 I exactly, sigma_min(E) = sqrt(200).
Lam = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
Nv = (1, 3)
freqs = [m[0] * Nv[0] + m[1] * Nv[1] for m in Lam]
distinct = len({f % 20 for f in freqs}) == len(freqs)
gram_ok = distinct and all(((fp - f) * 200) % 20 == 0 for f in freqs for fp in freqs)
report("  lines pairwise distinct mod 20 Hz and E^H E = 200 I (roots of unity)", gram_ok)
# True torus function Z(gamma) = e^{i gamma_1}; record z_k = Z(ay + omega t_k), eta = 0.
ay1 = sp.symbols('ay1', real=True)
kk = sp.symbols('k', integer=True, nonnegative=True)
z_k = sp.exp(sp.I * (ay1 + 2 * sp.pi * Nv[0] * kk / 20))
E_col = sp.exp(2 * sp.I * sp.pi * (Nv[0]) * kk / 20)
report("  z_k == e^{i ay1} E_{k,(1,0)} for all k (so zeta_hat = e^{i ay1} e_(1,0))",
       sp.simplify(z_k - sp.exp(sp.I * ay1) * E_col) == 0)
g1 = sp.symbols('gamma1', real=True)
Zhat_note = sp.exp(sp.I * ay1) * sp.exp(sp.I * g1)          # sum zeta_hat_m e^{i m.gamma}
Z_true = sp.exp(sp.I * g1)
diffZ = Zhat_note - Z_true
sq_mod = sp.simplify(sp.expand(diffZ * sp.conjugate(diffZ)) - 4 * sp.sin(ay1 / 2)**2)
print("    |Z_hat(gamma) - Z(gamma)| = 2|sin(ay1/2)|; at ay1 = 18 deg:",
      sp.N(2 * sp.sin(sp.pi / 20), 12))
report("  literal Theorem 1: |Z_hat - Z|^2 == 4 sin^2(ay1/2) exactly (0.3129 at 18 deg)",
       sp.simplify(sq_mod.rewrite(sp.exp)) == 0)
# eps_G for this instance: eta = 0; C holds with any sigma1 = sigma2 = sig and
# M = e^{sig} (only zeta_(1,0) = 1 is nonzero); tau(1) from the closed form.
sig = iv.mpf(20)
tau1 = iv.exp(sig) * ivtau2(sig, 1)
epsG = iv.sqrt(iv.mpf(5 * 200)) * (0 + tau1) / iv.sqrt(iv.mpf(200)) + tau1
print("    eps_G (sigma = 20, M = e^20) =", mp.nstr(hi(epsG), 6))
report("  eps_G < 1e-7 < 0.3129: the literal statement of Theorem 1 is false",
       hi(epsG) < mpf('1e-7'))
Zhat_fix = sp.exp(sp.I * ay1) * sp.exp(sp.I * (g1 - ay1))    # sum c_hat_m e^{i m.(gamma - ay)}
report("  corrected Z_hat(gamma) = sum c_hat_m e^{i m.(gamma - ay)} is exact here",
       sp.simplify(Zhat_fix - Z_true) == 0)

# ------------------------------------------------------------ Proposition 1.4 remarks
print("\nProposition 1.4: sqrt(K) factor of the drift term")
Kk = sp.symbols('K', integer=True, positive=True)
sumk2 = sp.summation(kk**2, (kk, 0, Kk - 1))
report("  sum_{k<K} t_k^2 = (K-1)K(2K-1)/2400 <= K T_K^2 (so sqrt(K) T_K is valid)",
       sp.simplify(sumk2 / 400 - (Kk - 1) * Kk * (2 * Kk - 1) / 2400) == 0
       and sp.simplify(Kk * ((Kk - 1) / 20)**2 - sumk2 / 400
                       - (Kk - 1) * Kk * (4 * Kk - 5) / 2400 * 1) == 0)
ratio = sp.sqrt(sp.Rational(199 * 200 * 399, 2400)) / (sp.sqrt(200) * sp.Rational(199, 20))
print("    at K = 200: sqrt(sum t_k^2) / (sqrt(K) T_K) =", sp.N(ratio, 8),
      "(the bound is valid; about sqrt(3) larger than needed)")

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECK FAILED")
