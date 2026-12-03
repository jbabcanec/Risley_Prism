"""Exact integer and rational arithmetic for note B (section 5, evaluation).

  (a) L(P, Kmax) = #{m in Z^P : |m|_1 <= Kmax} by enumeration versus the
      closed forms 2 B^2 + 2 B + 1 (P = 2) and (4 B^3 + 6 B^2 + 8 B + 3)/3
      (P = 3), B = 0..12.
  (b) Pigeonhole cap: the largest Kmax with L(P, Kmax) <= K - 1 for
      K = 200 and K = 1600 (the separation hypothesis forces L delta' <= 1
      and K delta' > 1, hence L < K).
  (c) Difference-set identity: {m - m' : |m|_1, |m'|_1 <= Kmax} equals
      {d : |d|_1 <= 2 Kmax}, P = 2, 3, Kmax = 1..6 (used in Proposition 4).
      Also the number of nonzero d up to sign, (L(P, 2 Kmax) - 1)/2.
  (d) Record constants as exact rationals: delta threshold f_s / K, the
      table sigma_min^2 >= K - f_s/delta, the error-bound prefactors, and
      S_2 = sum_k t_k^2 used in Proposition 6.
  (e) One explicit rational-speed instance, N = (23/10, -17/10) Hz,
      f_s = 20: all lattice lines for Kmax = 3 and Kmax = 4 reduced to
      (-10, 10], their exact circular gaps, delta, and the bound. This is an
      illustration of the hypothesis, not evidence of anything.

Run: python experiments/p2_theory_2026_09_28/B_lattice_counts.py
"""
from fractions import Fraction as Fr
from itertools import product
from math import isqrt

FS = 20                      # Hz


def lattice(P, B):
    return [m for m in product(range(-B, B + 1), repeat=P)
            if sum(abs(x) for x in m) <= B]


def L_formula(P, B):
    if P == 2:
        return 2 * B * B + 2 * B + 1
    if P == 3:
        num = 4 * B ** 3 + 6 * B ** 2 + 8 * B + 3
        assert num % 3 == 0
        return num // 3
    raise ValueError


def part_a():
    for P in (2, 3):
        for B in range(0, 13):
            assert len(lattice(P, B)) == L_formula(P, B), (P, B)
    print("(a) L(P, Kmax) closed forms exact for P = 2, 3 and Kmax = 0..12")
    print("    P = 2:", [L_formula(2, B) for B in range(1, 11)])
    print("    P = 3:", [L_formula(3, B) for B in range(1, 8)])


def part_b():
    for K in (200, 1600):
        for P in (2, 3):
            B = 0
            while L_formula(P, B + 1) <= K - 1:
                B += 1
            print(f"(b) K = {K}, P = {P}: largest Kmax with L <= K - 1 is "
                  f"{B} (L = {L_formula(P, B)}); Kmax = {B + 1} has "
                  f"L = {L_formula(P, B + 1)} > {K - 1}")


def part_c():
    for P in (2, 3):
        for B in range(1, 7):
            S = lattice(P, B)
            diffs = {tuple(a - b for a, b in zip(m, mp)) for m in S for mp in S}
            target = set(lattice(P, 2 * B))
            assert diffs == target, (P, B)
    print("(c) difference set of the l1 ball of radius Kmax = l1 ball of "
          "radius 2 Kmax, exact for P = 2, 3, Kmax = 1..6")
    for P in (2, 3):
        row = [(B, (L_formula(P, 2 * B) - 1) // 2) for B in range(1, 6)]
        print(f"    nonzero d up to sign, P = {P}: {row}")


def part_d():
    K = 200
    thr = Fr(FS, K)
    print(f"(d) K = {K}, f_s = {FS}: separation threshold f_s/K = {thr} Hz "
          f"= {float(thr)} Hz = 1/T with T = {Fr(K, FS)} s")
    print("    delta [Hz]   K - f_s/delta   sqrt(2K)/sigma <=   sqrt(K)/sigma <=")
    for d in (Fr(1, 8), Fr(1, 5), Fr(1, 4), Fr(2, 5), Fr(1, 2), Fr(1, 1), Fr(2, 1)):
        lb = K - FS / d                       # exact rational lower bound on sigma_min^2
        # prefactors: sqrt(2K)/sqrt(lb) = sqrt(2K/lb), sqrt(K/lb); print exact squares
        print(f"    {str(d):>7}      {str(lb):>7}      sqrt({Fr(2 * K) / lb})"
              f" = {float((Fr(2 * K) / lb)) ** 0.5:.4f}   sqrt({Fr(K) / lb})"
              f" = {float(Fr(K) / lb) ** 0.5:.4f}")
    # S_2 = sum_{k=0}^{K-1} (k/f_s)^2 = (K-1)K(2K-1)/(6 f_s^2)
    S2 = Fr((K - 1) * K * (2 * K - 1), 6 * FS * FS)
    assert S2 == sum(Fr(k, FS) ** 2 for k in range(K))
    print(f"    S_2 = sum_k t_k^2 = {S2} = {float(S2)}; sqrt(S_2) < "
          f"{(isqrt(int(S2)) + 1)}")
    # long record
    K2 = 1600
    print(f"    K = {K2}: threshold f_s/K = {Fr(FS, K2)} Hz = {float(Fr(FS, K2))} Hz")


def circ_reduce(f):
    """Reduce f (Fraction, Hz) into (-f_s/2, f_s/2]."""
    f = f % FS
    if f > Fr(FS, 2):
        f -= FS
    return f


def part_e():
    N = (Fr(23, 10), Fr(-17, 10))
    K = 200
    for B in (3, 4):
        S = lattice(2, B)
        lines = sorted({circ_reduce(m[0] * N[0] + m[1] * N[1]) for m in S})
        assert len(lines) == len(S), "lines coincide mod f_s"
        gaps = [lines[i + 1] - lines[i] for i in range(len(lines) - 1)]
        gaps.append(lines[0] + FS - lines[-1])          # wrap-around gap
        delta = min(gaps)
        lb = K - FS / delta
        print(f"(e) N = ({N[0]}, {N[1]}) Hz, Kmax = {B}: L = {len(S)} distinct "
              f"lines mod {FS} Hz, delta = {delta} Hz, K - f_s/delta = {lb}")
        if B == 3:
            print("    lines (Hz):", [str(x) for x in lines])
        if B == 4:
            close = [(lines[i], lines[i + 1]) for i in range(len(lines) - 1)
                     if lines[i + 1] - lines[i] == delta]
            print("    closest pairs:", [(str(a), str(b)) for a, b in close])
            # identify a difference vector responsible
            for m in S:
                for mp in S:
                    d = (m[0] - mp[0], m[1] - mp[1])
                    if d != (0, 0) and abs(circ_reduce(d[0] * N[0] + d[1] * N[1])) == delta:
                        print(f"    e.g. d = {d}, d.N = {d[0] * N[0] + d[1] * N[1]} Hz")
                        break
                else:
                    continue
                break


def part_f():
    """Second moments of the lattice set (Proposition 6 of the note):
    sum_m m_i m_j = Q_P(B) delta_ij with Q_2(B) = B(B+1)(B^2+B+1)/3."""
    for P in (2, 3):
        row = []
        for B in range(1, 7):
            S = lattice(P, B)
            for i in range(P):
                for j in range(P):
                    s = sum(m[i] * m[j] for m in S)
                    if i != j:
                        assert s == 0, (P, B, i, j)
                    else:
                        if i == 0:
                            Q = s
                        assert s == Q
            if P == 2:
                assert 3 * Q == B * (B + 1) * (B * B + B + 1), (B, Q)
            # crude comparison B^2 L used in the simple form of Prop. 6
            row.append((B, Q, B * B * L_formula(P, B)))
        print(f"(f) P = {P}: (Kmax, Q_P, Kmax^2 L) = {row}")


if __name__ == '__main__':
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
    part_f()
