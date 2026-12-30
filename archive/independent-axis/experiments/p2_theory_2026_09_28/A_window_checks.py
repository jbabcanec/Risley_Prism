"""Exact checks for A_rotor_explicit.md (target A), and validated evaluation
of the window constants quoted there.

Part 1 (exact): the window of section 3 (p-fold convolution of a length-M
box) has centred transform D_M^p; its moments mu_1, mu_2, mu_4 are exact
rationals and mu_2, mu_4 equal the closed forms of Lemma 2; the derivative
identities used in Lemmas 3 and 4 hold symbolically; the torus averages of
Lemma 1 are exact.

Part 2 (validated): mpmath interval arithmetic evaluates the envelope bounds
Omega_bar, Omega_bar_1, W_lo, beta and the leading coefficients of Theorem A
for the standard record (K = 200, f_s = 20 Hz) and the long record (K = 1600).
Every printed number is the upper end of an interval enclosure (lower end for
W_lo and beta), so each is a proved bound for the closed form it evaluates.

No optical model is evaluated. Run from the repo root:

    python experiments/p2_theory_2026_09_28/A_window_checks.py
"""
from fractions import Fraction as Fr

import sympy as sp
from mpmath import iv, mp

ok_all = True


def report(name, cond):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"{name:66s} {'OK' if cond else 'FAIL'}")


# ------------------------------------------------------------ the window
def window(p, M):
    """Exact normalized p-fold convolution of the length-M box."""
    box = [Fr(1, M)] * M
    w = [Fr(1)]
    for _ in range(p):
        out = [Fr(0)] * (len(w) + M - 1)
        for i, a in enumerate(w):
            if a:
                for j in range(M):
                    out[i + j] += a * box[j]
        w = out
    return w


def moments(w):
    """Exact central moments (in samples) about the centre (len-1)/2."""
    L = len(w)
    c = Fr(L - 1, 2)
    m1 = sum(a * abs(k - c) for k, a in enumerate(w))
    m2 = sum(a * (k - c) ** 2 for k, a in enumerate(w))
    m4 = sum(a * (k - c) ** 4 for k, a in enumerate(w))
    return m1, m2, m4


def mu2_closed(p, M):
    return Fr(p * (M * M - 1), 12)


def mu4_closed(p, M):
    return Fr(3 * p * p * (M * M - 1) ** 2, 144) - Fr(p * (M ** 4 - 1), 120)


print("Part 1: exact checks")
for (p, M) in [(1, 7), (2, 5), (3, 4), (4, 6), (2, 100), (3, 67), (4, 50),
               (6, 34), (8, 25)]:
    w = window(p, M)
    m1, m2, m4 = moments(w)
    report(f"window p={p} M={M}: sum 1, symmetric, length p(M-1)+1",
           sum(w) == 1 and w == w[::-1] and len(w) == p * (M - 1) + 1
           and min(w) >= 0)
    report(f"window p={p} M={M}: mu2, mu4 equal the closed forms",
           m2 == mu2_closed(p, M) and m4 == mu4_closed(p, M))

# centred transform = D_M^p, as rational functions of z = exp(i x),
# x = pi nu / f_s; exp(2 pi i nu (k - k_c)/f_s) = z^(2 (k - k_c)).
z = sp.symbols('z')
for (p, M) in [(1, 2), (1, 5), (2, 3), (2, 4), (3, 3), (3, 4), (4, 3)]:
    w = window(p, M)
    kc = sp.Rational(len(w) - 1, 2)
    lhs = sum(sp.Rational(a.numerator, a.denominator) * z ** (2 * (k - kc))
              for k, a in enumerate(w))
    DM = (z ** M - z ** (-M)) / (M * (z - 1 / z))
    report(f"transform identity sum w_k z^(2(k-k_c)) = D_M^p, p={p} M={M}",
           sp.simplify(sp.together(lhs - DM ** p)) == 0)

x, Ms = sp.symbols('x M', positive=True)
gfun = Ms * sp.cos(Ms * x) * sp.sin(x) - sp.sin(Ms * x) * sp.cos(x)
report("g'(x) = (1 - M^2) sin(Mx) sin(x)",
       sp.simplify(sp.diff(gfun, x) - (1 - Ms ** 2) * sp.sin(Ms * x) * sp.sin(x)) == 0)
Dfun = sp.sin(Ms * x) / (Ms * sp.sin(x))
report("dD/dx = g(x)/(M sin^2 x)",
       sp.simplify(sp.diff(Dfun, x) - gfun / (Ms * sp.sin(x) ** 2)) == 0)

# |sin(m x)| <= m |sin x| is used through the identity
# sin((m+1)x) = sin(mx) cos x + cos(mx) sin x.
m_ = sp.symbols('m', integer=True, positive=True)
report("sin((m+1)x) = sin(mx)cos x + cos(mx) sin x",
       sp.simplify(sp.expand_trig(sp.sin((m_ + 1) * x) - sp.sin(m_ * x) * sp.cos(x)
                                  - sp.cos(m_ * x) * sp.sin(x))) == 0)

# torus averages of Lemma 1
g_ = sp.symbols('gamma', real=True)
for k in range(1, 7):
    # |cos(k g)| has period pi/k; average over one quarter of it doubled
    avg = sp.integrate(sp.cos(k * g_), (g_, 0, sp.pi / (2 * k))) / (sp.pi / (2 * k))
    report(f"<|cos({k} gamma)|> = 2/pi", sp.simplify(avg - 2 / sp.pi) == 0)
report("<sin^2 gamma> = 1/2",
       sp.simplify(sp.integrate(sp.sin(g_) ** 2, (g_, 0, 2 * sp.pi)) / (2 * sp.pi)
                   - sp.Rational(1, 2)) == 0)
report("kappa = 1/2 - 1/pi = (1 - 2/pi)/2 and 1/2 - 1/pi < 1/4",
       sp.simplify(sp.Rational(1, 2) - 1 / sp.pi - (1 - 2 / sp.pi) / 2) == 0
       and sp.N(sp.Rational(1, 2) - 1 / sp.pi) < 0.25)
# exact <|sin g||sin m g|>/m for m = 2..6 (sum over sign intervals), all <= 1/4
for m in range(2, 7):
    zeros = sorted(set([sp.pi * j / m for j in range(0, m + 1)]))
    tot = 0
    for a, b in zip(zeros[:-1], zeros[1:]):
        mid = (a + b) / 2
        sgn = sp.sign(sp.sin(m * mid))
        tot += sgn * sp.integrate(sp.sin(g_) * sp.sin(m * g_), (g_, a, b))
    avg = sp.nsimplify(sp.simplify(tot / sp.pi)) / m   # average over [0, pi]
    report(f"<|sin g||sin {m}g|>/{m} = {sp.simplify(avg)} <= 1/4",
           sp.N(avg) <= 0.25)


# ------------------------------------------------------------ Part 2
print()
print("Part 2: validated window constants (upper ends; lower ends for W_lo, beta)")
iv.dps = 40
PI = iv.pi


def up(a):
    return float(mp.mpf(a.b))


def lo(a):
    return float(mp.mpf(a.a))


def ivq(q):
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def consts(p, M, fs, exact_mu1=True):
    w = window(p, M) if exact_mu1 else None
    mu2 = ivq(mu2_closed(p, M)) / fs ** 2
    mu4 = ivq(mu4_closed(p, M)) / fs ** 4
    if exact_mu1:
        m1 = moments(w)[0]
        mu1 = ivq(m1) / fs
    else:
        mu1 = iv.sqrt(mu2)          # Cauchy-Schwarz
    return mu1, mu2, mu4


def Om(d, p, M, fs):
    """Omega_bar(d) >= sup_{dist(nu, fs Z) >= d} |W(nu)|, 0 < d <= fs/2."""
    xd = PI * d / fs
    if d <= fs / M:
        DMd = iv.sin(M * xd) / (M * iv.sin(xd))
        side = 1 / (M * iv.sin(PI / M))
        return iv.mpf(max(up(DMd), up(side))) ** p
    return (1 / (M * iv.sin(xd))) ** p


def Om1(d, p, M, fs, mu1):
    """Omega_bar_1(d) >= sup_{dist >= d} |W'(nu)| (units: s)."""
    xd = PI * d / fs
    u = 1 / (M * iv.sin(xd))
    env = (p * PI * M / fs) * iv.mpf(min(1.0, up(u))) ** (p - 1) * u * (1 + u)
    return min(up(2 * PI * mu1), up(env))


def W_lo(rho, mu2):
    return 1 - 2 * PI ** 2 * rho ** 2 * mu2


def beta(rho, mu2, mu4):
    return 4 * PI ** 2 * (mu2 - (2 * PI ** 2 * rho ** 2 / 3) * mu4)


configs = [(200, 20, 2, 100, 0), (200, 20, 3, 67, 0), (200, 20, 4, 50, 1),
           (200, 20, 6, 34, 0), (200, 20, 8, 25, 3),
           (1600, 20, 4, 400, 1), (1600, 20, 6, 267, 1), (1600, 20, 8, 200, 3)]
dlist = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
for (K, fs, p, M, k0) in configs:
    assert k0 + p * (M - 1) <= K - 1
    exact = K <= 200
    mu1, mu2, mu4 = consts(p, M, fs, exact_mu1=exact)
    tc = (Fr(k0) + Fr(p * (M - 1), 2)) / fs
    rstar = iv.sqrt(3 * mu2 / (2 * PI ** 2 * mu4))
    scale = 200.0 / K                       # radii scale with 1/record length
    rho2 = iv.mpf(0.01 * scale)
    b2 = beta(rho2, mu2, mu4)
    print(f"\nK={K} fs={fs} p={p} M={M} k0={k0}: t_c={float(tc):.4f} s, "
          f"mu1<={up(mu1):.5f} s ({'exact' if exact else 'sqrt(mu2)'}), "
          f"mu2={up(mu2):.5f} s^2, mu4<={up(mu4):.5f} s^4, "
          f"beta>0 for rho<{lo(rstar):.4f} Hz, fs/M={fs/M:.4f} Hz")
    for rho in [0.05 * scale, 0.1 * scale, 0.15 * scale]:
        if rho > fs / M or rho >= lo(rstar):
            continue
        r = iv.mpf(rho)
        print(f"   coarse rho={rho:.4g}: Omega(rho)<={up(Om(rho, p, M, fs)):.4f}, "
              f"W_lo>={lo(W_lo(r, mu2)):.4f}, beta>={lo(beta(r, mu2, mu4)):.3f} s^2")
    print(f"   at rho2={float(rho2.a):.4g} Hz: beta>={lo(b2):.3f} s^2, W_lo>={lo(W_lo(rho2, mu2)):.6f}")
    print(f"   noise coeff sqrt2*2pi*mu1/beta <= {up(iv.sqrt(2) * 2 * PI * mu1 / b2):.5f} Hz per (eta/a); "
          f"tail coeff 2pi*mu1/beta <= {up(2 * PI * mu1 / b2):.5f}; phase factor 2 pi t_c = {up(2 * PI * ivq(tc)):.4f}")
    row1 = "   d [Hz]          " + "".join(f"{d:>11.2f}" for d in dlist)
    row2 = "   Omega_bar(d)    " + "".join(f"{up(Om(d, p, M, fs)):>11.3e}" for d in dlist)
    row3 = "   Omega_bar_1(d)/beta" + "".join(
        f"{Om1(d, p, M, fs, mu1) / lo(b2):>11.3e}" for d in dlist)[2:]
    print(row1)
    print(row2)
    print(row3)


# ------------------------------------------------------------ Part 3
print()
print("Part 3: coefficients of l_A, l_i, l'_i/beta (validated upper bounds)")


def coeffs(K, fs, p, M, rho, rho_x, rho2, dA, dg):
    exact = K <= 200
    mu1, mu2, mu4 = consts(p, M, fs, exact_mu1=exact)
    O = lambda d: up(Om(d, p, M, fs))
    O1 = lambda d: Om1(d, p, M, fs, mu1)
    b2 = lo(beta(iv.mpf(rho2), mu2, mu4))
    # l_A(rho_x) = O(dA/2) S_A + tau_A + O(rho_x)(O(dA) S_A + tau_A) + sqrt2 eta (1 + O(rho_x))
    lA = dict(S_A=O(dA / 2) + O(rho_x) * O(dA), tau_A=1 + O(rho_x),
              eta=up(iv.sqrt(2)) * (1 + O(rho_x)))
    # l_i(rho2)
    li = dict(S_g=O(dg - rho2), tau_g=1.0, S_A=O(dA - rho2) * O(dA),
              tau_A=O(dA - rho2), eta=up(iv.sqrt(2)) * (1 + O(dA - rho2)))
    # l'_i(rho2)/beta(rho2)
    tpm1 = up(2 * PI * mu1)
    lpi = dict(S_g=O1(dg - rho2) / b2, tau_g=tpm1 / b2,
               S_A=O1(dA - rho2) * O(dA) / b2, tau_A=O1(dA - rho2) / b2,
               eta=up(iv.sqrt(2)) * (tpm1 + O1(dA - rho2)) / b2)
    return lA, li, lpi, O(rho), lo(W_lo(iv.mpf(rho), mu2)), lo(W_lo(iv.mpf(rho2), mu2))


cases = [(200, 20, 4, 50, 0.1, 0.3, 0.01, 1.0, 1.0),
         (200, 20, 6, 34, 0.1, 0.3, 0.01, 1.0, 1.0),
         (200, 20, 6, 34, 0.1, 0.3, 0.01, 1.0, 1.5),
         (1600, 20, 6, 267, 0.0125, 0.1, 0.00125, 0.5, 0.5)]
for c in cases:
    lA, li, lpi, Orho, Wl, Wl2 = coeffs(*c)
    K, fs, p, M, rho, rho_x, rho2, dA, dg = c
    print(f"\nK={K} p={p} M={M} rho={rho} rho_x={rho_x} rho2={rho2} delta_A={dA} delta_g={dg}:"
          f" Omega_bar(rho)<={Orho:.4f}, W_lo(rho)>={Wl:.4f}, W_lo(rho2)>={Wl2:.6f}")
    print("   l_A(rho_x)     <= " + " + ".join(f"{v:.4e} {k}" for k, v in lA.items()))
    print("   l_i(rho2)      <= " + " + ".join(f"{v:.4e} {k}" for k, v in li.items()))
    print("   l'_i(rho2)/beta<= " + " + ".join(f"{v:.4e} {k}" for k, v in lpi.items()))


print()
print("Part 3b: first-pass radius coefficients (at rho) and exclusion leakage")
for (K, fs, p, M, rho, rho_x, rho2, dA, dg, KA) in [
        (200, 20, 4, 50, 0.1, 0.3, 0.1, 1.0, 1.0, 2),
        (200, 20, 6, 34, 0.1, 0.5, 0.1, 1.0, 1.0, 2)]:
    lA, li, lpi, Orho, Wl, _ = coeffs(K, fs, p, M, rho, rho_x, rho2, dA, dg)
    print(f"K={K} p={p} M={M} rho={rho} rho_x={rho_x} delta_A=delta_g={dA}: "
          f"W_lo(rho)>={Wl:.4f}, Omega_bar(rho)<={Orho:.4f}")
    print("   l_A(rho_x)   <= " + " + ".join(f"{v:.4e} {k}" for k, v in lA.items()))
    print("   l_i(rho)     <= " + " + ".join(f"{v:.4e} {k}" for k, v in li.items()))
    print("   l'_i(rho)/beta(rho) <= " + " + ".join(f"{v:.4e} {k}" for k, v in lpi.items()))
    for rm in [0.001, 0.01]:
        print(f"   Omega_bar(rho_x - K_A r_max) with K_A={KA}, r_max={rm}: "
              f"<= {up(Om(rho_x - KA * rm, p, M, fs)):.4e}")


print()
print("Part 3c: P = 3, K_A = 2, delta_A = 0.8 Hz (25 lines): Omega_bar(0.4), Omega_bar(0.8)")
for (p_, M_) in [(3, 67), (4, 50), (6, 34), (8, 25)]:
    print(f"   p={p_} M={M_}: Omega_bar(0.4) <= {up(Om(0.4, p_, M_, 20)):.4e}, "
          f"Omega_bar(0.8) <= {up(Om(0.8, p_, M_, 20)):.4e}")

print()
print("ALL EXACT CHECKS PASS" if ok_all else "SOME CHECK FAILED")
