"""Two-axis exact uniqueness certificate for the last prism's truncated
response (paper/IDENTIFIABILITY_THEORY_2026_09_18.md, section 3.3a),
2026-09-20.

Data: the ten coefficients (c_0..c_4) of the x and y single-tilt responses
of the last prism.  Unknowns: (A, n, theta_x, theta_y, d_W, Q_x, Q_y).  The
algebraic system of one axis can have a second real solution with d_W > 0
(lemma_c_elimination.py); on the documented example that solution has
index 1.825, outside the index prior, and this script records every
algebraic solution it rejects together with the prior bound that rejects
it.  The joint two-axis statement does not depend on that.  The
certificate, per instance, in exact arithmetic:

  1. The instance is exactly rational: n, A, d_W, Q rational, and
     (F + 1, T) a rational point of (F+1)^2 = n^2 + (n^2 - 1) T^2, so the
     ten coefficients are exact rationals and the truth is an exact
     solution.
  2. Per axis, (d_W, Q) are eliminated linearly (determinant A * den, which
     does not vanish in the box).  The remaining equations G_2, G_3, G_4 are
     polynomial in (A, F, T).  Resultants in A, then one eliminant in F and
     one in T.  Every factor dropped on the way is from an explicit list of
     polynomials with no zero in the box.
  3. Real roots of both eliminants in the box are isolated in rational
     intervals.  Every solution of the axis lies over one grid pair
     (F interval, T interval).
  4. Rational interval arithmetic (exact Fractions, outward rounded to a
     dyadic grid) discards grid pairs on which M_23 or M_24 has no zero,
     encloses the real roots in A of the quadratic G_2, discards those on
     which G_3 or G_4 has no zero, and encloses (d_W, Q, n^2).
  5. A two-axis solution is an x candidate and a y candidate with equal
     (A, n^2, d_W).  Pairs with a disjoint enclosure are excluded.

Every step can only discard points that are certainly not solutions, so the
surviving count is an upper bound on the number of two-axis solutions in
the box; the truth is one.  No floating point in the certificate; no
search over parameters.  Run from the repo root.
"""
import os
import sys
import json
import math
import time
from fractions import Fraction as Fr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'reverse_problem_v2'), os.path.join(ROOT, 'experiments')):
    if p not in sys.path:
        sys.path.insert(0, p)

import sympy as sp                                            # noqa: E402
from lemma_c_elimination import sig_rho_sym                   # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 'identifiability_2026_09_18')
A, F, T = sp.symbols('A F T')
R = sp.Rational

# the box (rational bounds containing the prior ranges)
BOX = {'A': (Fr(-8, 25), Fr(8, 25)), 'Amin': Fr(1, 200), 'F': (Fr(3, 10), Fr(19, 20)),
       'T': (Fr(-47, 100), Fr(47, 100)), 'd': (Fr(50), Fr(200)), 'Q': (Fr(-40), Fr(40)),
       'n2': (Fr(169, 100), Fr(81, 25))}
# factors with no zero for F > 0, T real
WHITELIST = [F, F + 1, F + 2, T**2 + 1, F * T**2 + F + 2 * T**2 + 1]
PREC = 6000                                                   # dyadic grid 2^-PREC
EPS_ROOT = Fr(1, 10**120)


# ------------------------------------------------------- rational intervals
class RI:
    """Interval with exact rational endpoints, outward rounded to 2^-PREC."""
    __slots__ = ('lo', 'hi')
    SCALE = 1 << PREC

    def __init__(self, lo, hi=None):
        hi = lo if hi is None else hi
        self.lo = Fr(math.floor(Fr(lo) * RI.SCALE), RI.SCALE)
        self.hi = Fr(math.ceil(Fr(hi) * RI.SCALE), RI.SCALE)

    def __add__(self, o):
        o = o if isinstance(o, RI) else RI(o)
        return RI(self.lo + o.lo, self.hi + o.hi)
    __radd__ = __add__

    def __neg__(self):
        return RI(-self.hi, -self.lo)

    def __sub__(self, o):
        o = o if isinstance(o, RI) else RI(o)
        return RI(self.lo - o.hi, self.hi - o.lo)

    def __rsub__(self, o):
        return RI(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, RI) else RI(o)
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return RI(min(p), max(p))
    __rmul__ = __mul__

    def inv(self):
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError('interval contains zero')
        return RI(1 / self.hi, 1 / self.lo)

    def __truediv__(self, o):
        o = o if isinstance(o, RI) else RI(o)
        return self * o.inv()

    def __rtruediv__(self, o):
        return RI(o) * self.inv()

    def __pow__(self, k):
        out = RI(1)
        for _ in range(k):
            out = out * self
        return out

    def has_zero(self):
        return self.lo <= 0 <= self.hi

    def disjoint(self, o):
        return self.hi < o.lo or o.hi < self.lo

    def gap(self, o):
        return max(o.lo - self.hi, self.lo - o.hi, Fr(0))

    def sqrt(self):
        """Enclosure of sqrt over the nonnegative part."""
        lo = max(self.lo, Fr(0)); hi = self.hi
        s = RI.SCALE
        a = math.isqrt(math.floor(lo * s * s)); b = math.isqrt(math.ceil(hi * s * s)) + 1
        return RI(Fr(a, s), Fr(b, s))

    def mid(self):
        return float((self.lo + self.hi) / 2)

    def width(self):
        return float(self.hi - self.lo)


def poly_terms(expr, gens):
    P = sp.Poly(expr, *gens)
    return [(mon, Fr(int(c.p), int(c.q))) for mon, c in P.terms()]


def eval_terms(terms, vals):
    """Interval value of a polynomial given as [(exponents, coeff)]."""
    pw = [{0: RI(1)} for _ in vals]
    out = RI(0)
    for mon, c in terms:
        term = RI(c)
        for v, (e, x) in enumerate(zip(mon, vals)):
            if e not in pw[v]:
                pw[v][e] = x ** e
            term = term * pw[v][e]
        out = out + term
    return out


# ------------------------------------------------------------- the instance
def rational_axis(n, m):
    """Rational point of (F+1)^2 = n^2 + (n^2-1) T^2 through (n, 0), slope m."""
    Tv = 2 * n * m / (n * n - 1 - m * m); Fv = n + m * Tv - 1
    assert (Fv + 1)**2 == n * n + (n * n - 1) * Tv**2
    return Fv, Tv


def coeffs_exact(Av, Fv, Tv, dv, Qv):
    s, r = sig_rho_sym(Fv, Tv)
    return [dv * Tv + Qv] + [Av**k * (dv * s[k - 1] + Qv * r[k - 1]) for k in range(1, 5)]


def strip(expr, gens, log, name):
    """Drop whitelisted factors (no zero in the box); keep everything else."""
    const, facs = sp.factor_list(expr)
    keep = sp.Integer(1); dropped = []
    for f, mult in facs:
        if any(sp.expand(f - w) == 0 or sp.expand(f + w) == 0 for w in WHITELIST):
            dropped.append('%s^%d' % (f, mult))
        else:
            keep = keep * f
    log['%s_dropped' % name] = dropped
    log['%s_kept_factors' % name] = len(facs) - len(dropped)
    return sp.expand(keep)


# ------------------------------------------------------------- one axis
def axis_candidates(c, log, verbose=True):
    s, r = sig_rho_sym(F, T)
    den = T * r[0] - s[0]                                     # = -F (F T^2 + F + 2 T^2 + 1)/(F + 1)
    t0 = time.time()
    G = []
    for k in (2, 3, 4):
        e = A**k * c[0] * (r[0] * s[k - 1] - s[0] * r[k - 1]) + A**(k - 1) * c[1] * (T * r[k - 1] - s[k - 1]) - c[k] * den
        num, dn = sp.fraction(sp.together(e))
        dn_f = sp.factor_list(dn)[1]
        assert all(sp.expand(f - (F + 1)) == 0 for f, _ in dn_f), dn_f
        G.append(strip(sp.expand(num), (A, F, T), log, 'G%d' % k))
    R23 = strip(sp.resultant(G[0], G[1], A), (F, T), log, 'R23')
    R24 = strip(sp.resultant(G[0], G[2], A), (F, T), log, 'R24')
    log['M23_deg_FT'] = [sp.Poly(R23, F, T).degree(F), sp.Poly(R23, F, T).degree(T)]
    log['M24_deg_FT'] = [sp.Poly(R24, F, T).degree(F), sp.Poly(R24, F, T).degree(T)]
    if verbose:
        print('    G_k and A-resultants: %.0fs; M23 deg %s, M24 deg %s' % (time.time() - t0, log['M23_deg_FT'], log['M24_deg_FT']), flush=True)
    t1 = time.time()
    RF = sp.Poly(sp.resultant(R23, R24, T), F); RTt = sp.Poly(sp.resultant(R23, R24, F), T)
    assert not RF.is_zero and not RTt.is_zero, 'eliminant vanishes identically: common component'
    log['eliminant_degrees'] = {'F': RF.degree(), 'T': RTt.degree()}
    if verbose:
        print('    eliminants: %.0fs; degree in F %d, in T %d' % (time.time() - t1, RF.degree(), RTt.degree()), flush=True)
    t2 = time.time()
    ivF = [iv for iv, _ in RF.intervals(eps=EPS_ROOT, inf=R(BOX['F'][0].numerator, BOX['F'][0].denominator),
                                        sup=R(BOX['F'][1].numerator, BOX['F'][1].denominator), sqf=False)]
    ivT = [iv for iv, _ in RTt.intervals(eps=EPS_ROOT, inf=R(BOX['T'][0].numerator, BOX['T'][0].denominator),
                                         sup=R(BOX['T'][1].numerator, BOX['T'][1].denominator), sqf=False)]
    log['real_roots_in_box'] = {'F': len(ivF), 'T': len(ivT)}
    if verbose:
        print('    root isolation: %.0fs; %d roots in F, %d in T' % (time.time() - t2, len(ivF), len(ivT)), flush=True)
    to_fr = lambda q: Fr(int(q.p), int(q.q))
    ivF = [RI(to_fr(a), to_fr(b)) for a, b in ivF]; ivT = [RI(to_fr(a), to_fr(b)) for a, b in ivT]

    tM23 = poly_terms(R23, (F, T)); tM24 = poly_terms(R24, (F, T))
    tG = [[poly_terms(cf, (F, T)) for cf in sp.Poly(g, A).all_coeffs()] for g in G]
    cF = [Fr(int(x.p), int(x.q)) for x in c]
    cands = []; rejected = []; stats = {'grid': len(ivF) * len(ivT), 'pass_M': 0, 'pass_A': 0, 'pass_G34': 0, 'pass_box': 0, 'unresolved': 0}
    for fi in ivF:
        for ti in ivT:
            if not (eval_terms(tM23, (fi, ti)).has_zero() and eval_terms(tM24, (fi, ti)).has_zero()):
                continue
            stats['pass_M'] += 1
            a2, a1, a0 = [eval_terms(tt, (fi, ti)) for tt in tG[0]]
            if a2.has_zero():
                stats['unresolved'] += 1; continue
            disc = a1 * a1 - 4 * a2 * a0
            if disc.hi < 0:
                continue
            sq = disc.sqrt()
            for root in ((-a1 + sq) / (2 * a2), (-a1 - sq) / (2 * a2)):
                if root.hi < BOX['A'][0] or root.lo > BOX['A'][1] or (-BOX['Amin'] < root.lo and root.hi < BOX['Amin']):
                    continue
                stats['pass_A'] += 1
                ok = True
                for g in tG[1:]:
                    val = RI(0)
                    for cf in g:                               # Horner in A
                        val = val * root + eval_terms(cf, (fi, ti))
                    ok = ok and val.has_zero()
                if not ok:
                    continue
                stats['pass_G34'] += 1
                tau = ti / (fi + 1); r1 = tau - ti; s1 = (ti * ti + 1) * fi
                dn = ti * r1 - s1
                dv = (cF[0] * root * r1 - cF[1]) / (root * dn); Qv = (cF[1] * ti - cF[0] * root * s1) / (root * dn)
                n2 = ((fi + 1) * (fi + 1) + ti * ti) / (ti * ti + 1)
                why = [nm for nm, v in (('d', dv), ('Q', Qv), ('n2', n2)) if v.hi < BOX[nm][0] or v.lo > BOX[nm][1]]
                if why:
                    rejected.append({'A': root.mid(), 'F': fi.mid(), 'T': ti.mid(), 'd': dv.mid(), 'Q': Qv.mid(),
                                     'n': math.sqrt(max(n2.mid(), 0.0)), 'certainly_outside': why})
                    continue
                stats['pass_box'] += 1
                cands.append({'A': root, 'F': fi, 'T': ti, 'd': dv, 'Q': Qv, 'n2': n2})
    log['filter'] = stats; log['algebraic_solutions_outside_prior'] = rejected
    return cands


def describe(cand):
    return {k: cand[k].mid() for k in ('A', 'F', 'T', 'd', 'Q', 'n2')} | {'max_width': max(cand[k].width() for k in ('A', 'd', 'Q', 'n2'))}


def certify(name, Av, n, mx, my, d, Qx, Qy, verbose=True):
    rep = {'instance': {'A': str(Av), 'n': str(n), 'm_x': str(mx), 'm_y': str(my), 'd_W': str(d), 'Q_x': str(Qx), 'Q_y': str(Qy)}}
    t0 = time.time(); cands = {}
    for ax, m, Q in (('x', mx, Qx), ('y', my, Qy)):
        Fv, Tv = rational_axis(n, m)
        c = coeffs_exact(Av, Fv, Tv, d, Q)
        rep['instance']['theta_%s_deg' % ax] = math.degrees(math.atan(float(Tv)))
        log = {}
        if verbose:
            print('  axis %s: F = %.6f, T = %.6f' % (ax, float(Fv), float(Tv)), flush=True)
        cands[ax] = axis_candidates(c, log, verbose)
        truth_in = [i for i, cd in enumerate(cands[ax]) if cd['F'].lo <= Fr(int(Fv.p), int(Fv.q)) <= cd['F'].hi
                    and cd['A'].lo <= Fr(int(Av.p), int(Av.q)) <= cd['A'].hi]
        log['candidates'] = [describe(cd) for cd in cands[ax]]; log['truth_index'] = truth_in
        rep['axis_' + ax] = log
        if verbose:
            print('    one-axis candidates: %d (truth at index %s)' % (len(cands[ax]), truth_in), flush=True)
            for cd in log['candidates']:
                print('      A %.6f  n %.6f  theta %.4f deg  d %.4f  Q %.4f   width %.1e' % (
                    cd['A'], math.sqrt(cd['n2']), math.degrees(math.atan(cd['T'])), cd['d'], cd['Q'], cd['max_width']), flush=True)
    pairs = []; excluded = []
    for i, cx in enumerate(cands['x']):
        for j, cy in enumerate(cands['y']):
            gaps = {k: float(cx[k].gap(cy[k])) for k in ('A', 'n2', 'd')}
            if any(cx[k].disjoint(cy[k]) for k in ('A', 'n2', 'd')):
                excluded.append({'x': i, 'y': j, 'gaps': gaps})
            else:
                pairs.append({'x': i, 'y': j})
    unresolved = rep['axis_x']['filter']['unresolved'] + rep['axis_y']['filter']['unresolved']
    rep['two_axis'] = {'matched_pairs': pairs, 'excluded_pairs': excluded, 'unresolved_grid_points': unresolved,
                       'unique': len(pairs) == 1 and unresolved == 0}
    rep['time_s'] = round(time.time() - t0, 1)
    if verbose:
        print('  two-axis: matched pairs %s, excluded %d, unresolved %d -> unique = %s  (%.0fs)' % (
            pairs, len(excluded), unresolved, rep['two_axis']['unique'], time.time() - t0), flush=True)
        for e in excluded:
            print('      excluded x%d-y%d, gaps A %.3e  n^2 %.3e  d %.3e' % (e['x'], e['y'], e['gaps']['A'], e['gaps']['n2'], e['gaps']['d']), flush=True)
    return rep


INSTANCES = {
    # name: A, n, slope m_x, slope m_y, d_W, Q_x, Q_y
    'case0_like': (R(9, 50), R(44, 25), R(87, 500), R(-2, 25), R(727, 5), R(-8), R(5)),
    'near_degenerate_example': (R(12013, 50000), R(8879, 5000), R(183, 10000), R(11, 100), R(16677, 100), R(-1031, 100), R(7)),
}

if __name__ == '__main__':
    names = sys.argv[1:] or list(INSTANCES)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'lemma_c_two_axis.json')
    out = json.load(open(path)) if os.path.exists(path) else {}
    for nm in names:
        print(nm, flush=True)
        out[nm] = certify(nm, *INSTANCES[nm])
        json.dump(out, open(path, 'w'), indent=1, default=float)
