"""Exact symbolic checks for note B (large sieve coefficient recovery).

Every check is an identity of rational functions, verified by sympy's
`cancel` (exact polynomial arithmetic). No floating point.

  (1) Geometric sum in closed form,
        sum_{n=M+1}^{M+N} e(n a) = e((M + (N+1)/2) a) sin(pi N a)/sin(pi a),
      as an identity in z = exp(i pi a) and w = exp(2 pi i M a), N = 1..12.
  (2) The cross-term decomposition used in Lemma 2 of the note:
        sum_{n=M+1}^{M+N} |sum_r b_r e(n x_r)|^2
          = N sum_r |b_r|^2
            + (1/(2i)) [ sum_{r != s} u_r conj(u_s) cosec(pi(x_r - x_s))
                        - sum_{r != s} v_r conj(v_s) cosec(pi(x_r - x_s)) ],
        u_r = b_r e((M + N + 1/2) x_r),  v_r = b_r e((M + 1/2) x_r),
      as an identity in z_r = exp(i pi x_r) (|z_r| = 1, so conj(z_r) = 1/z_r)
      and b_r = p_r + i q_r, for R = 2, 3, N = 1..4, M in {-1, 0, 2}.
  (3) cot(x/2) - cot(x) = csc(x), as an identity in w = exp(i x / 2).
      With the classical expansion pi cot(pi a) = sum_j 1/(a + j) this gives
      pi / sin(pi a) = sum_j (-1)^j / (a + j) (symmetric summation).

Run: python experiments/p2_theory_2026_09_28/B_identities_check.py
"""
import itertools
import sympy as sp

I = sp.I


def check_geometric_sum(nmax=12):
    z, w = sp.symbols('z w')          # z = exp(i pi a), w = exp(2 pi i M a)
    for N in range(1, nmax + 1):
        lhs = w * sum(z ** (2 * n) for n in range(1, N + 1))
        # e((M + (N+1)/2) a) = w * z^(N+1);  sin(pi N a) = (z^N - z^-N)/(2i)
        rhs = w * z ** (N + 1) * (z ** N - z ** (-N)) / (z - 1 / z)
        assert sp.cancel(lhs - rhs) == 0, N
    print(f"(1) geometric sum identity: exact for N = 1..{nmax}")


def check_cross_term(R_list=(2, 3), N_list=(1, 2, 3, 4), M_list=(-1, 0, 2)):
    count = 0
    for R in R_list:
        z = sp.symbols(f'z1:{R + 1}')
        p = sp.symbols(f'p1:{R + 1}', real=True)
        q = sp.symbols(f'q1:{R + 1}', real=True)
        b = [p[r] + I * q[r] for r in range(R)]
        bc = [p[r] - I * q[r] for r in range(R)]
        for N in N_list:
            for M in M_list:
                # LHS: sum over samples n = M+1..M+N of |S(n)|^2,
                # S(n) = sum_r b_r z_r^(2n),  conj(S(n)) = sum_s bc_s z_s^(-2n)
                lhs = 0
                for n in range(M + 1, M + N + 1):
                    S = sum(b[r] * z[r] ** (2 * n) for r in range(R))
                    Sc = sum(bc[s] * z[s] ** (-2 * n) for s in range(R))
                    lhs += S * Sc
                # RHS
                rhs = N * sum(b[r] * bc[r] for r in range(R))
                cross = 0
                for r, s in itertools.permutations(range(R), 2):
                    # cosec(pi (x_r - x_s)) = 2i / (z_r/z_s - z_s/z_r)
                    cosec = 2 * I / (z[r] / z[s] - z[s] / z[r])
                    eu = 2 * M + 2 * N + 1       # 2 (M + N + 1/2)
                    ev = 2 * M + 1               # 2 (M + 1/2)
                    uu = b[r] * z[r] ** eu * bc[s] * z[s] ** (-eu)
                    vv = b[r] * z[r] ** ev * bc[s] * z[s] ** (-ev)
                    cross += (uu - vv) * cosec
                rhs += cross / (2 * I)
                assert sp.cancel(sp.together(lhs - rhs)) == 0, (R, N, M)
                count += 1
    print(f"(2) cross-term decomposition: exact in {count} (R, N, M) cases, "
          f"R in {R_list}, N in {N_list}, M in {M_list}")


def check_cot_identity():
    w = sp.symbols('w')               # w = exp(i x / 2)
    cot_half = I * (w + 1 / w) / (w - 1 / w)                  # cot(x/2)
    cot_full = I * (w ** 2 + w ** -2) / (w ** 2 - w ** -2)    # cot(x)
    csc_full = 2 * I / (w ** 2 - w ** -2)                     # csc(x)
    assert sp.cancel(cot_half - cot_full - csc_full) == 0
    # and the coefficient bookkeeping 2*[j even] - 1 = (-1)^j for j in Z
    for j in range(-10, 11):
        assert 2 * (1 if j % 2 == 0 else 0) - 1 == (-1) ** j
    print("(3) cot(x/2) - cot(x) = csc(x): exact; parity bookkeeping exact")


if __name__ == '__main__':
    check_geometric_sum()
    check_cross_term()
    check_cot_identity()
    print("all exact checks passed")
