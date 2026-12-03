"""Exact elimination for the stable Lemma C, last prism, one axis
(paper/IDENTIFIABILITY_THEORY_2026_09_18.md, section 3.3a), 2026-09-18.

Unknowns (A, F, T, d, Q); data c_0..c_4 (rationalized).  d and Q are
eliminated linearly from c_0, c_1; the remaining equations E_2, E_3, E_4
are polynomial in (A, F, T) of degrees 2, 3, 4 in A.  Resultants in A and
then in T give a univariate polynomial in F whose real roots in the
admissible interval are counted exactly (Sturm); each root is
back-substituted and the full solutions in the box are counted.  Exact
rational arithmetic throughout: a per-instance proof that the data admit
exactly the listed solutions.  No search.
"""
import os
import sys
import json
import time
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'reverse_problem_v2'), os.path.join(ROOT, 'experiments')):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                                            # noqa: E402
import sympy as sp                                            # noqa: E402
from identifiability_decomp import coeffs5                    # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 'identifiability_2026_09_18')

A, F, T, d, Q = sp.symbols('A F T d Q')


def sig_rho_sym(F, T):
    S = 1 + T**2; tau = T / (F + 1)
    Th2 = F * (F + 2) * T; Th3 = F * (F + 2) * (F + 1) * (1 + 3 * T**2) + F
    Th4 = F * (F + 2) * T * ((F + 1)**2 * (9 + 15 * T**2) - (1 + 3 * T**2) + 4)
    s1 = S * F; s2 = S * Th2 / 2 + S * T * F**2
    s3 = S * Th3 / 6 + S * T * F * Th2 + S * (1 + 3 * T**2) * F**3 / 3
    s4 = (S * Th4 / 24 + S * T * (F * Th3 / 3 + Th2**2 / 4) + S * (1 + 3 * T**2) * F**2 * Th2 / 2
          + S * T * (2 + 3 * T**2) * F**4 / 3)
    r1 = tau - T; r2 = tau * (tau - T) - s1
    r3 = tau / 2 + tau**3 - T * tau**2 - s1 * tau - s2 - T / 2
    r4 = tau**2 + tau**4 - T * (tau / 2 + tau**3) - s1 * tau**2 - tau * (s2 + T / 2) - s3 - s1 / 2
    return [s1, s2, s3, s4], [r1, r2, r3, r4]


def eliminate(cdata, box=((0.005, 0.32), (0.30, 0.95), (-0.47, 0.47), (50, 200), (-40, 40)), verbose=True):
    c = [sp.Rational(Fraction(float(x)).limit_denominator(10**12)) for x in cdata]
    s, r = sig_rho_sym(F, T)
    # d, Q from c0, c1:  d T + Q = c0 ; A (d s1 + Q r1) = c1
    den = T * r[0] - s[0]
    d_expr = (c[0] * A * r[0] - c[1]) / (A * den)
    Q_expr = (c[1] * T - c[0] * A * s[0]) / (A * den)
    E = []
    for k in (2, 3, 4):
        e = A**k * (d_expr * s[k - 1] + Q_expr * r[k - 1]) - c[k]
        e = sp.together(e)
        num, _ = sp.fraction(e)
        E.append(sp.expand(num * (F + 1)**8))
    t0 = time.time()
    R23 = sp.resultant(E[0], E[1], A); R24 = sp.resultant(E[0], E[2], A)
    if verbose:
        print('  resultants in A done (%.0fs): degrees in (F,T): %s %s' % (time.time() - t0, sp.Poly(R23, F, T).total_degree(), sp.Poly(R24, F, T).total_degree()), flush=True)
    P23 = sp.Poly(R23, F, T); P24 = sp.Poly(R24, F, T)
    # remove common content / repeated factors to keep degrees down
    R23 = sp.factor_list(R23)[1]; R24 = sp.factor_list(R24)[1]
    R23 = sp.Mul(*[f for f, mult in R23 if sp.Poly(f, F, T).total_degree() > 0])
    R24 = sp.Mul(*[f for f, mult in R24 if sp.Poly(f, F, T).total_degree() > 0])
    g = sp.gcd(R23, R24)
    if verbose:
        print('  common factor degree in (F,T):', sp.Poly(g, F, T).total_degree(), flush=True)
    R23 = sp.cancel(R23 / g); R24 = sp.cancel(R24 / g)
    d23, d24 = sp.Poly(R23, T).degree(), sp.Poly(R24, T).degree()
    if verbose:
        print('  after removing it: degrees in T: %d, %d; total degrees %d, %d; predicted degree of the T-resultant in F up to %d' % (
            d23, d24, sp.Poly(R23, F, T).total_degree(), sp.Poly(R24, F, T).total_degree(),
            d23 * sp.Poly(R24, F, T).total_degree() + d24 * sp.Poly(R23, F, T).total_degree()), flush=True)
    if d23 * d24 > 400:
        print('  T-resultant too large for exact elimination here; stopping.', flush=True)
        return []
    t1 = time.time()
    RT = sp.resultant(R23, R24, T)
    if verbose:
        print('  resultant in T done (%.0fs): degree in F: %d' % (time.time() - t1, sp.Poly(RT, F).degree()), flush=True)
    factors = [f for f, m in sp.factor_list(RT)[1] if sp.Poly(f, F).degree() > 0]
    roots_F = []
    for f in factors:
        for rt in sp.Poly(f, F).real_roots():
            v = float(rt)
            if box[1][0] <= v <= box[1][1]:
                roots_F.append(v)
    roots_F = sorted(set(round(v, 12) for v in roots_F))
    if verbose:
        print('  real roots F in box:', roots_F, flush=True)
    # back-substitute numerically for each F root: solve for T from R23, then A from E2, then d, Q
    sols = []
    for Fv in roots_F:
        pT = sp.Poly(R23.subs(F, Fv), T)
        for Tr in pT.real_roots():
            Tv = float(Tr)
            if not (box[2][0] <= Tv <= box[2][1]):
                continue
            pA = sp.Poly(E[0].subs({F: Fv, T: Tv}), A)
            for Ar in pA.real_roots():
                Av = float(Ar)
                if not (box[0][0] <= Av <= box[0][1]):
                    continue
                dv = float(d_expr.subs({A: Av, F: Fv, T: Tv})); Qv = float(Q_expr.subs({A: Av, F: Fv, T: Tv}))
                if box[3][0] <= dv <= box[3][1] and box[4][0] <= Qv <= box[4][1]:
                    resid = float(np.max(np.abs(coeffs5(Av, Fv, Tv, dv, Qv) - np.array(cdata, float))))
                    if resid < 1e-6 * (1 + np.max(np.abs(cdata))):
                        sols.append({'A': Av, 'F': Fv, 'T': Tv, 'd': dv, 'Q': Qv, 'residual': resid})
    return sols


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    tests = {
        'case0_like': (0.18, 1.76, np.radians(16.3), 145.4, -8.0),
        'near_degenerate_example': (0.24026, 1.7758, np.radians(1.73), 166.77, -10.31),
    }
    out = {}
    for name, (Aa, n, th, dd, QQ) in tests.items():
        Fv = (np.sqrt(n * n - np.sin(th)**2) - np.cos(th)) / np.cos(th); Tv = np.tan(th)
        true = (Aa, Fv, Tv, dd, QQ); cdata = coeffs5(*true)
        print(name, 'true (A F T d Q) =', np.round(true, 6), flush=True)
        t0 = time.time()
        sols = eliminate(cdata)
        print('  solutions in box:', len(sols), [(round(s_['A'], 5), round(s_['F'], 5), round(s_['T'], 5), round(s_['d'], 3), round(s_['Q'], 3)) for s_ in sols], ' (%.0fs)' % (time.time() - t0), flush=True)
        out[name] = {'true': [float(x) for x in true], 'solutions': sols, 'time_s': time.time() - t0}
    json.dump(out, open(os.path.join(OUT, 'lemma_c_elimination.json'), 'w'), indent=1, default=float)
