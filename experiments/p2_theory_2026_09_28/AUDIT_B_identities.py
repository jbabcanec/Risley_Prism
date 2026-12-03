"""Audit of note B: independent exact re-derivation of the identities.

Every check is an identity of rational functions (sympy `cancel` /
`together`, exact polynomial arithmetic over Q or Q(i)). No floating
point, no nsimplify, no numerical identification.

  (E1) Corollary E bookkeeping: for J = 0..12, as rational functions of a,
       sum_{|j|<=J} 1/(a/2 + j) - sum_{|i|<=2J} 1/(a + i) = s_{2J}(a),
       and s_{2J+1}(a) - s_{2J}(a) = -(1/(a+2J+1) + 1/(a-2J-1)).
  (E2) cot(u/2) - cot(u) = csc(u), via sympy's own exp rewrite.
  (L1a) Lemma 1, diagonal part: sum_{q != q'} (-1)^{q+q'}/(q - q') = 0,
       Q = 1..30 (exact rationals).
  (L1b) Lemma 1, off-diagonal pair count: for Q = 1..12,
       sum_{q,q'=1..Q} (-1)^{q+q'}/(a + q - q') = Q sigma_Q(a).
  (L1c) Lemma 1, Cesaro identity: sigma_Q(a) = (1/Q) sum_{J<Q} s_J(a),
       Q = 1..15.
  (L1d) Lemma 1, the whole split: with lambda_{r,q} = x_r + q and
       coefficients (-1)^q a_r, the Hilbert form S_Q equals
       Q sum_{r != s} a_r conj(a_s) sigma_Q(x_r - x_s), R = 2, 3, Q = 1..4,
       symbolic real x_r and complex a_r = p_r + i q_r.
  (L2a) Lemma 2, per-pair geometric identity for ALL integers M and N >= 1
       (induction on N with z^(2M+1) and z^(2N) as free symbols):
       sum_{n=M+1}^{M+N} z^(2n) = (z^(2M+2N+1) - z^(2M+1))/(z - 1/z)
       = (1/(2i)) [e((M+N+1/2)a) - e((M+1/2)a)] csc(pi a), z = exp(i pi a).
       Summing over pairs r != s this gives (4.2) for every R, N, M.
  (L2b) Spot check of (4.2) itself at R = 4, N = 5, M = 3 (outside the
       author's range).
  (R41) Remark 4.1: Gram matrix of x = (0, 1/2), n = 0..N-1, eigenvalues
       N - 1, N + 1 for odd N, N (double) for even N, N = 1..15.
  (T2i) Theorem 2 remark (i): exact least-squares on a small instance
       (x_m = m/4, m = -1, 0, 1, K = 6, real rational record): the estimate
       is conjugate-symmetric.
  (P5) Proposition 5: (G + lam I)^{-1} E^T (E c + n) - c
       = (G + lam I)^{-1} E^T n - lam (G + lam I)^{-1} c, generic 3 x 2.

Run: python experiments/p2_theory_2026_09_28/AUDIT_B_identities.py
"""
import itertools
from fractions import Fraction as Fr
import sympy as sp

I = sp.I
a = sp.symbols('a')


def s_J(J, a=a):
    return sum(sp.Integer(-1) ** abs(j) / (a + j) for j in range(-J, J + 1))


def sigma_Q(Q, a=a):
    return sum((1 - sp.Rational(abs(j), Q)) * sp.Integer(-1) ** abs(j) / (a + j)
               for j in range(-(Q - 1), Q))


def check_E1():
    for J in range(0, 13):
        lhs = (sum(1 / (a / 2 + j) for j in range(-J, J + 1))
               - sum(1 / (a + i) for i in range(-2 * J, 2 * J + 1)))
        assert sp.cancel(sp.together(lhs - s_J(2 * J))) == 0, J
        d = s_J(2 * J + 1) - s_J(2 * J)
        assert sp.cancel(sp.together(d + 1 / (a + 2 * J + 1) + 1 / (a - 2 * J - 1))) == 0
    print("(E1) Corollary E bookkeeping exact, J = 0..12")


def check_E2():
    u = sp.symbols('u')
    expr = (sp.cot(u / 2) - sp.cot(u) - 1 / sp.sin(u)).rewrite(sp.exp)
    w = sp.symbols('w')
    expr = expr.subs(sp.exp(I * u / 2), w).subs(sp.exp(-I * u / 2), 1 / w)
    expr = expr.subs(sp.exp(I * u), w ** 2).subs(sp.exp(-I * u), w ** -2)
    assert not expr.has(u), expr
    assert sp.cancel(sp.together(expr)) == 0
    print("(E2) cot(u/2) - cot(u) = csc(u) exact (exp rewrite, w = exp(iu/2))")


def check_L1a():
    for Q in range(1, 31):
        s = sum(Fr((-1) ** (q + qq), q - qq) for q in range(1, Q + 1)
                for qq in range(1, Q + 1) if q != qq)
        assert s == 0, Q
    print("(L1a) diagonal part vanishes exactly, Q = 1..30")


def check_L1b_c():
    for Q in range(1, 13):
        lhs = sum(sp.Integer(-1) ** (q + qq) / (a + q - qq)
                  for q in range(1, Q + 1) for qq in range(1, Q + 1))
        assert sp.cancel(sp.together(lhs - Q * sigma_Q(Q))) == 0, Q
    for Q in range(1, 16):
        ces = sum(s_J(J) for J in range(Q)) / Q
        assert sp.cancel(sp.together(ces - sigma_Q(Q))) == 0, Q
    print("(L1b) pair count Q - |j| exact, Q = 1..12;"
          " (L1c) Cesaro identity exact, Q = 1..15")


def check_L1d():
    count = 0
    for R in (2, 3):
        x = sp.symbols(f'x1:{R + 1}', real=True)
        p = sp.symbols(f'p1:{R + 1}', real=True)
        q_ = sp.symbols(f'q1:{R + 1}', real=True)
        ar = [p[r] + I * q_[r] for r in range(R)]
        ac = [p[r] - I * q_[r] for r in range(R)]
        for Q in range(1, 5):
            nodes = [(r, q) for r in range(R) for q in range(1, Q + 1)]
            S = 0
            for (r, q), (s, qq) in itertools.permutations(nodes, 2):
                S += (sp.Integer(-1) ** q * ar[r]) * (sp.Integer(-1) ** qq * ac[s]) / (
                    (x[r] + q) - (x[s] + qq))
            rhs = Q * sum(ar[r] * ac[s] * sigma_Q(Q, x[r] - x[s])
                          for r, s in itertools.permutations(range(R), 2))
            assert sp.cancel(sp.together(S - rhs)) == 0, (R, Q)
            count += 1
    print(f"(L1d) Lemma 1 split S_Q = Q sum a_r conj(a_s) sigma_Q exact, {count} cases")


def check_L2a():
    z, P, Z = sp.symbols('z P Z')   # P = z^(2M+1), Z = z^(2N)
    F = lambda Zn: P * (Zn - 1) / (z - 1 / z)          # F(N) = (z^(2M+2N+1) - z^(2M+1))/(z - 1/z)
    # base case N = 1: F(1) = z^(2M+2) = P z
    assert sp.cancel(F(z ** 2) - P * z) == 0
    # step: F(N+1) - F(N) = z^(2(M+N+1)) = P Z z
    assert sp.cancel(F(Z * z ** 2) - F(Z) - P * Z * z) == 0
    # the cosecant form: (1/(2i)) [z^(2M+2N+1) - z^(2M+1)] * 2i/(z - 1/z) = F(N)
    csc = 2 * I / (z - 1 / z)
    assert sp.cancel((P * Z - P) * csc / (2 * I) - F(Z)) == 0
    print("(L2a) per-pair identity proved for all integers M, N >= 1 (induction, exact)")


def check_L2b():
    R, N, M = 4, 5, 3
    z = sp.symbols(f'z1:{R + 1}')
    p = sp.symbols(f'p1:{R + 1}', real=True)
    q = sp.symbols(f'q1:{R + 1}', real=True)
    b = [p[r] + I * q[r] for r in range(R)]
    bc = [p[r] - I * q[r] for r in range(R)]
    lhs = 0
    for n in range(M + 1, M + N + 1):
        lhs += sum(b[r] * z[r] ** (2 * n) for r in range(R)) * \
               sum(bc[s] * z[s] ** (-2 * n) for s in range(R))
    rhs = N * sum(b[r] * bc[r] for r in range(R))
    for r, s in itertools.permutations(range(R), 2):
        csc = 2 * I / (z[r] / z[s] - z[s] / z[r])
        u = b[r] * bc[s] * (z[r] / z[s]) ** (2 * M + 2 * N + 1)
        v = b[r] * bc[s] * (z[r] / z[s]) ** (2 * M + 1)
        rhs += (u - v) * csc / (2 * I)
    assert sp.cancel(sp.together(lhs - rhs)) == 0
    print("(L2b) (4.2) exact at R = 4, N = 5, M = 3")


def check_R41():
    lam = sp.symbols('lam')
    for N in range(1, 16):
        off = sum((-1) ** n for n in range(N))
        G = sp.Matrix([[N, off], [off, N]])
        ev = sorted(G.eigenvals(multiple=True))
        if N % 2:
            assert ev == [N - 1, N + 1], (N, ev)
        else:
            assert ev == [N, N], (N, ev)
    print("(R41) Remark 4.1: eigenvalues N -+ 1 (N odd), N (N even), N = 1..15, exact")


def check_T2i():
    K = 6
    ms = [-1, 0, 1]
    # x_m = m/4, e(k x_m) = i^(k m)
    E = sp.Matrix(K, 3, lambda k, j: I ** (k * ms[j] % 4))
    y = sp.Matrix([sp.Rational(v) for v in ('3/7', '-2', '5/3', '1/11', '0', '-4/9')])
    G = E.H * E
    c = G.inv() * (E.H * y)
    c = c.applyfunc(sp.expand)
    assert sp.expand(c[0] - sp.conjugate(c[2])) == 0
    assert sp.im(c[1]) == 0
    # full column rank and Gram bounds of Theorem 1 at this instance:
    # delta' = 1/4 > 1/K = 1/6
    print("(T2i) least-squares estimate from a real record is conjugate-symmetric "
          f"(instance): c = {list(c)}")


def check_P5():
    e = sp.Matrix(3, 2, sp.symbols('e0:6', real=True))
    c = sp.Matrix(2, 1, sp.symbols('c0:2', real=True))
    n = sp.Matrix(3, 1, sp.symbols('n0:3', real=True))
    lam = sp.symbols('lam', positive=True)
    A = e.T * e + lam * sp.eye(2)
    Ai = A.inv()
    lhs = Ai * e.T * (e * c + n) - c
    rhs = Ai * e.T * n - lam * Ai * c
    assert (lhs - rhs).applyfunc(lambda t: sp.cancel(sp.together(t))) == sp.zeros(2, 1)
    s = sp.symbols('s', positive=True)
    # sigma/(sigma^2 + lam) <= 1/sigma  <=>  sigma^2 <= sigma^2 + lam
    assert sp.cancel(1 / s - s / (s ** 2 + lam) - lam / (s * (s ** 2 + lam))) == 0
    print("(P5) ridge error identity exact; 1/s - s/(s^2+lam) = lam/(s(s^2+lam)) >= 0")


if __name__ == '__main__':
    check_E1()
    check_E2()
    check_L1a()
    check_L1b_c()
    check_L1d()
    check_L2a()
    check_L2b()
    check_R41()
    check_T2i()
    check_P5()
    print("AUDIT_B_identities: all exact checks passed")
