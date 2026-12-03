"""Audit of note B: exact integer / rational / algebraic-number checks.

Pure Python Fractions. The Gram and cosecant checks work in the field
Q(i, sqrt 3) with exact arithmetic implemented here (no sympy, no floats,
no nsimplify): an element is X + Y sqrt(3) with X, Y Gaussian rationals.
Positive semidefiniteness of a Hermitian matrix is decided by the sign of
ALL principal minors (Leibniz expansion, no division), and the sign of a
real element x + y sqrt(3) is decided exactly by comparing x^2 with 3 y^2.

  (A) Proposition 1: L(P, B) = sum_j 2^j C(P,j) C(B,j) against enumeration,
      P = 1..5; the listed values; the caps at K = 200 and 1600.
  (B) Proposition 2: difference set = l1 ball of radius 2B, P = 1..4; the
      condition counts 20, 42, 72, 110 (P = 2) and 12, 64, 188, 416 (P = 3).
  (C) Theorem 1 conclusion on instances x in (1/12) Z: G - (K - 1/delta') I
      and (K + 1/delta') I - G positive semidefinite, exactly.
  (D) Lemma 1 conclusion on instances x in (1/6) Z: (1/delta') I -+ i C
      positive semidefinite, C_rs = csc(pi (x_r - x_s)), exactly.
  (E) Section 7 table: each printed prefactor is an upper bound and is the
      round-up at 3 decimals; sigma_min^2 lower bounds.
  (F) Proposition 4: S_2 = 26467/4; 2 pi sqrt(S_2) < 512 using pi < 22/7;
      the constants 3700, 6060, 4700, 8510; Q_P tables and closed forms.
  (G) Proposition 3 and 5 numbers.
  (H) Instance N = (23/10, -17/10): lines, delta at Kmax = 2, 3, 4 by two
      independent routes (sorted gaps, and Proposition 2 minimum over d).
  (I) P = 1 statement of section 7: exact set of |N| in (0, 7/2] where (H2)
      holds, Kmax = 1..4, against the note's claim
      "(H2) iff |N| > 0.1 and Kmax |N| < 9.95".

Run: python experiments/p2_theory_2026_09_28/AUDIT_B_arithmetic.py
"""
from fractions import Fraction as Fr
from itertools import product, permutations, combinations
from math import comb

FS = 20


# ---------------------------------------------------------------- lattice
def lattice(P, B):
    return [m for m in product(range(-B, B + 1), repeat=P) if sum(map(abs, m)) <= B]


def L_gen(P, B):
    return sum(2 ** j * comb(P, j) * comb(B, j) for j in range(0, min(P, B) + 1))


def part_A():
    for P in range(1, 6):
        for B in range(0, 11 if P <= 3 else 7):
            assert len(lattice(P, B)) == L_gen(P, B), (P, B)
    assert [L_gen(2, B) for B in range(1, 11)] == [5, 13, 25, 41, 61, 85, 113, 145, 181, 221]
    assert [L_gen(3, B) for B in range(1, 8)] == [7, 25, 63, 129, 231, 377, 575]
    for B in range(0, 40):
        assert L_gen(2, B) == 2 * B * B + 2 * B + 1
        assert 3 * L_gen(3, B) == 4 * B ** 3 + 6 * B ** 2 + 8 * B + 3
    caps = {}
    for K in (200, 1600):
        for P in (2, 3):
            B = 0
            while L_gen(P, B + 1) <= K - 1:
                B += 1
            caps[(K, P)] = (B, L_gen(P, B), L_gen(P, B + 1))
    assert caps[(200, 2)] == (9, 181, 221) and caps[(200, 3)] == (4, 129, 231)
    assert caps[(1600, 2)] == (27, 1513, 1625) and caps[(1600, 3)] == (10, 1561, 2047)
    print("(A) Prop 1: general formula exact P = 1..5; lists and caps confirmed:", caps)


def part_B():
    for P in range(1, 5):
        for B in range(1, 6 if P <= 3 else 4):
            S = lattice(P, B)
            D = {tuple(x - y for x, y in zip(m, mp)) for m in S for mp in S}
            assert D == set(lattice(P, 2 * B)), (P, B)
    c2 = [(L_gen(2, 2 * B) - 1) // 2 for B in (2, 3, 4, 5)]
    c3 = [(L_gen(3, 2 * B) - 1) // 2 for B in (1, 2, 3, 4)]
    assert c2 == [20, 42, 72, 110] and c3 == [12, 64, 188, 416]
    for B in range(1, 30):
        assert (L_gen(2, 2 * B) - 1) // 2 == 4 * B * B + 2 * B
    print("(B) Prop 2: difference set exact P = 1..4; counts", c2, c3)


# ------------------------------------------------- exact field Q(i, sqrt3)
def gadd(a, b): return (a[0] + b[0], a[1] + b[1])
def gsub(a, b): return (a[0] - b[0], a[1] - b[1])
def gmul(a, b): return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
def gcon(a): return (a[0], -a[1])


G0 = (Fr(0), Fr(0))
ZERO = (G0, G0)


def q(re=0, im=0, re3=0, im3=0):
    """re + i im + sqrt3 (re3 + i im3)."""
    return ((Fr(re), Fr(im)), (Fr(re3), Fr(im3)))


def add(u, v): return (gadd(u[0], v[0]), gadd(u[1], v[1]))
def sub(u, v): return (gsub(u[0], v[0]), gsub(u[1], v[1]))
def neg(u): return sub(ZERO, u)


def mul(u, v):
    X = gadd(gmul(u[0], v[0]), gmul((Fr(3), Fr(0)), gmul(u[1], v[1])))
    Y = gadd(gmul(u[0], v[1]), gmul(u[1], v[0]))
    return (X, Y)


def con(u): return (gcon(u[0]), gcon(u[1]))


def real_sign(u):
    (x, xi), (y, yi) = u
    assert xi == 0 and yi == 0, "not real"
    if x >= 0 and y >= 0:
        return 0 if (x == 0 and y == 0) else 1
    if x <= 0 and y <= 0:
        return -1
    # opposite signs: compare x^2 with 3 y^2
    if x > 0:           # y < 0
        return 1 if x * x > 3 * y * y else (0 if x * x == 3 * y * y else -1)
    return 1 if 3 * y * y > x * x else (0 if x * x == 3 * y * y else -1)


def det(M):
    n = len(M)
    tot = ZERO
    for perm in permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
        term = q(1)
        for i in range(n):
            term = mul(term, M[i][perm[i]])
        tot = add(tot, term) if inv % 2 == 0 else sub(tot, term)
    return tot


def is_psd(M):
    n = len(M)
    for i in range(n):
        for j in range(n):
            assert M[i][j] == con(M[j][i]), "not Hermitian"
    for k in range(1, n + 1):
        for idx in combinations(range(n), k):
            if real_sign(det([[M[i][j] for j in idx] for i in idx])) < 0:
                return False
    return True


ZETA12 = q(0, Fr(1, 2), Fr(1, 2), 0)      # sqrt3/2 + i/2 = exp(i pi/6)
ZPOW = [q(1)]
for _ in range(11):
    ZPOW.append(mul(ZPOW[-1], ZETA12))
assert mul(ZPOW[11], ZETA12) == q(1)


def e12(j):        # e(j/12) = zeta12^j
    return ZPOW[j % 12]


def circ_sep(js, den):
    d = Fr(1, 2)
    for a_, b_ in combinations(js, 2):
        t = Fr((a_ - b_) % den, den)
        d = min(d, t, 1 - t)
    return d


def part_C():
    # frequencies x_r = j_r/12; the author's seven instances + new ones
    inst = [(8, [0, 2, 4, 6]), (8, [0, 2, 6, 10]), (13, [0, 2, 6, 8]), (6, [0, 3, 6]),
            (9, [0, 3, 6, 9]), (7, [0, 2, 4]), (10, [0, 4, 6]),
            (13, [0, 1, 2, 3, 4, 5]), (7, [0, 2, 4, 6, 8, 10]), (25, [0, 1, 3, 7, 8]),
            (5, [0, 3]), (3, [0, 6]), (5, [0, 6]), (12, [0, 1, 6, 7]), (14, [0, 1, 5, 9])]
    for K, js in inst:
        R = len(js)
        dp = circ_sep(js, 12)
        G = [[ZERO] * R for _ in range(R)]
        for r in range(R):
            for s in range(R):
                acc = ZERO
                for k in range(K):
                    acc = add(acc, e12(k * (js[s] - js[r])))
                G[r][s] = acc
        lo, hi = Fr(K) - 1 / dp, Fr(K) + 1 / dp
        A_lo = [[sub(G[r][s], q(lo) if r == s else ZERO) for s in range(R)] for r in range(R)]
        A_hi = [[sub(q(hi) if r == s else ZERO, G[r][s]) for s in range(R)] for r in range(R)]
        assert is_psd(A_lo) and is_psd(A_hi), (K, js)
        print(f"(C) K = {K:2d}, x = {[str(Fr(j, 12)) for j in js]}, delta' = {dp}: "
              f"G in [{lo}, {hi}] (PSD both sides, exact)")


def csc6(k):
    """csc(pi k/6) exactly, k not divisible by 6."""
    k %= 12
    table = {1: q(2), 2: q(0, 0, Fr(2, 3)), 3: q(1), 4: q(0, 0, Fr(2, 3)), 5: q(2)}
    return table[k] if k < 6 else neg(table[k - 6])


def part_D():
    for js in ([0, 1, 2, 3, 4, 5], [0, 2, 4], [0, 1, 3], [0, 1, 2, 4], [0, 3]):
        R = len(js)
        dp = circ_sep(js, 6)
        H = [[mul(q(0, 1), csc6(js[r] - js[s])) if r != s else ZERO for s in range(R)]
             for r in range(R)]                       # i C, Hermitian
        c = q(1 / dp)
        P1 = [[sub(c if r == s else ZERO, H[r][s]) for s in range(R)] for r in range(R)]
        P2 = [[add(c if r == s else ZERO, H[r][s]) for s in range(R)] for r in range(R)]
        assert is_psd(P1) and is_psd(P2), js
        # the next lower integer constant, for information
        c2 = q(1 / dp - 1)
        Q1 = [[sub(c2 if r == s else ZERO, H[r][s]) for s in range(R)] for r in range(R)]
        tight = not is_psd(Q1)
        print(f"(D) Lemma 1 at x = {[str(Fr(j, 6)) for j in js]}, 1/delta' = {1 / dp}: "
              f"bound holds exactly; fails with 1/delta' - 1: {tight}")


def part_E():
    K = 200
    rows = [(Fr(1, 8), '3.163', '2.237', 40), (Fr(1, 5), '2.000', '1.415', 100),
            (Fr(1, 4), '1.826', '1.291', 120), (Fr(2, 5), '1.633', '1.155', 150),
            (Fr(1, 2), '1.582', '1.119', 160), (Fr(1), '1.491', '1.055', 180),
            (Fr(2), '1.451', '1.026', 190)]
    for d, u2, u1, lb_note in rows:
        lb = K - FS / d
        assert lb == lb_note
        for u, num in ((Fr(u2), 2 * K), (Fr(u1), K)):
            t = Fr(num) / lb
            assert u * u >= t, (d, u)                      # an upper bound
            assert (u - Fr(1, 1000)) ** 2 < t, (d, u)      # the 3-decimal round-up
    # sigma^2 >= K/2 iff K >= 2 f_s/delta: at K = 200 iff delta >= 1/5
    assert K - FS / Fr(1, 5) == Fr(K, 2)
    print("(E) section 7 table: all 14 prefactors are exact 3-decimal round-ups; "
          "sigma^2 lower bounds 40..190 exact")


def part_F():
    K = 200
    S2 = Fr((K - 1) * K * (2 * K - 1), 6 * FS * FS)
    assert S2 == sum(Fr(k, FS) ** 2 for k in range(K)) == Fr(26467, 4)
    pi_hi = Fr(22, 7)                          # pi < 22/7 (classical)
    assert (2 * pi_hi) ** 2 * S2 < 512 ** 2    # hence 2 pi sqrt(S_2) < 512
    def Q(P, B):
        S = lattice(P, B)
        for i in range(P):
            for j in range(P):
                s = sum(m[i] * m[j] for m in S)
                assert (s == 0) if i != j else (s == sum(m[0] ** 2 for m in S))
        return sum(m[0] ** 2 for m in S)
    Q2 = [Q(2, B) for B in range(1, 7)]
    Q3 = [Q(3, B) for B in range(1, 7)]
    assert Q2 == [2, 14, 52, 140, 310, 602] and Q3 == [2, 18, 84, 276, 726, 1638]
    for B in range(1, 7):
        assert 3 * Q2[B - 1] == B * (B + 1) * (B * B + B + 1)
        assert Q3[B - 1] == sum(2 * a * a * L_gen(2, B - a) for a in range(1, B + 1))
    for Qv, C in ((52, 3700), (140, 6060), (84, 4700), (276, 8510)):
        assert 512 ** 2 * Qv < C ** 2, (Qv, C)
    # the Frobenius chain's cruder form: Q_P <= Kmax^2 L
    for P in (2, 3):
        for B in range(1, 7):
            assert Q(P, B) <= B * B * L_gen(P, B)
    print(f"(F) Prop 4: S_2 = {S2}, 2 pi sqrt(S_2) < 512 (pi < 22/7), Q_2 = {Q2}, Q_3 = {Q3}, "
          "constants 3700/6060/4700/8510 exact upper bounds")


def part_G():
    # Prop 3: sqrt(L) f_s/(2 delta_t) / sigma^2 with L = 25, delta_t = 2, sigma^2 = 100
    assert Fr(5) * Fr(FS, 2 * 2) / 100 == Fr(1, 4)
    # crude: sqrt(K)/sigma = sqrt(200/100) = sqrt 2 in (1.41, 1.42)
    assert Fr(141, 100) ** 2 < 2 < Fr(142, 100) ** 2
    # Prop 5: default lam = 0.05^2 * 200 = 1/2; bias factor lam/(100 + lam) = 1/201 < 0.005
    lam = Fr(5, 100) ** 2 * 200
    assert lam == Fr(1, 2) and lam / (100 + lam) == Fr(1, 201) < Fr(5, 1000)
    # merge tolerance of lattice.py: 0.12 / (t_199 - t_0) = 0.12 / 9.95
    assert Fr(12, 100) / Fr(199, 20) == Fr(240, 19900)
    print("(G) Prop 3: 1/4 and sqrt 2; Prop 5: lam = 1/2, lam/(100+lam) = 1/201; "
          f"merge tol = {float(Fr(240, 19900)):.5f} Hz")


def reduce_(f):
    f %= FS
    return f - FS if f > Fr(FS, 2) else f


def dist(f):
    f %= FS
    return min(f, FS - f)


def part_H():
    N = (Fr(23, 10), Fr(-17, 10))
    note_pos = [Fr(v) for v in ('0.6', '1.1', '1.7', '2.3', '2.9', '3.4', '4.0', '4.6',
                                '5.1', '5.7', '6.3', '6.9')]
    for B in (2, 3, 4):
        S = lattice(2, B)
        lines = sorted(reduce_(m[0] * N[0] + m[1] * N[1]) for m in S)
        assert len(set(lines)) == len(lines)
        gaps = [lines[i + 1] - lines[i] for i in range(len(lines) - 1)] + [lines[0] + FS - lines[-1]]
        d1 = min(gaps)
        d2 = min(dist(d[0] * N[0] + d[1] * N[1]) for d in lattice(2, 2 * B) if d != (0, 0))
        assert d1 == d2
        if B == 3:
            assert lines == sorted([-v for v in note_pos] + [Fr(0)] + note_pos)
            assert d1 == Fr(1, 2) and gaps[-1] == Fr(31, 5) and 200 - FS / d1 == 160
        if B == 4:
            assert d1 == Fr(1, 10)
            assert (3 * N[0] + 1 * N[1], 0 * N[0] - 3 * N[1]) == (Fr(26, 5), Fr(51, 10))
            assert 3 * N[0] + 4 * N[1] == Fr(1, 10)        # d = (3, 1) - (0, -3) = (3, 4)
            assert 1600 - FS / d1 == 1400
        print(f"(H) N = (2.3, -1.7), Kmax = {B}: delta = {d1} Hz (both routes)")


def h2_set_P1(Kmax, top=Fr(7, 2), thr=Fr(1, 10)):
    """Exact set of N in [0, top] with dist(d N, 20 Z) > thr for d = 1..2 Kmax,
    returned as a sorted list of open/closed intervals (lo, hi) of the COMPLEMENT
    of the excluded closed intervals."""
    bad = []
    for d in range(1, 2 * Kmax + 1):
        j = 0
        while (20 * j - thr) / d <= top:
            lo, hi = (20 * j - thr) / d, (20 * j + thr) / d
            bad.append((max(lo, Fr(0)), min(hi, top)))
            j += 1
    bad.sort()
    merged = []
    for lo, hi in bad:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    good, cur = [], Fr(0)
    for lo, hi in merged:
        if lo > cur:
            good.append((cur, lo))
        cur = max(cur, hi)
    if cur < top:
        good.append((cur, top))          # (cur, top], top itself is allowed if not excluded
    return good


def part_I():
    for Kmax in (1, 2, 3, 4):
        good = h2_set_P1(Kmax)
        claim_hi = min(Fr(199, 20 * Kmax), Fr(7, 2))
        note = [(Fr(1, 10), claim_hi)]
        same = good == note
        print(f"(I) P = 1, Kmax = {Kmax}: exact (H2) set in (0, 3.5] = "
              f"{[(str(a_), str(b_)) for a_, b_ in good]}; note's claim "
              f"(0.1, {claim_hi}) {'agrees' if same else 'DISAGREES'}")
    # explicit counterexample to "reads |N| < 3.3167 Hz for Kmax = 3"
    N = Fr(17, 5)
    delta = min(dist(d * N) for d in range(1, 7))
    assert delta == Fr(2, 5) and delta > Fr(1, 10) and 3 * N > Fr(995, 100)
    lines = sorted(reduce_(m * N) for m in range(-3, 4))
    print(f"    counterexample N = 17/5: lines {[str(x) for x in lines]}, delta = {delta} Hz "
          f"> 0.1, so (H2) holds although Kmax |N| = {3 * N} > 9.95")


if __name__ == '__main__':
    part_A()
    part_B()
    part_C()
    part_D()
    part_E()
    part_F()
    part_G()
    part_H()
    part_I()
    print("AUDIT_B_arithmetic: done")
