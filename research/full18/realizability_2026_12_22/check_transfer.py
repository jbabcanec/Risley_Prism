"""Exact checks for the phase-to-spot transfer lemma. No scanner instances."""
from fractions import Fraction as F


def require(flag):
    if not flag:
        raise ArithmeticError("a claimed strict bound failed")


def verify():
    U, N = F(".325"), F("1.55")
    Q = tuple(map(F, (".050", ".238", ".445", ".6935")))
    Z = tuple(map(F, (".998", ".971", ".895", ".720")))
    K = tuple(map(F, ("1.051", "1.157", "1.390")))
    A = tuple(map(F, ("7.4", "11.9", "21")))
    E = tuple(map(F, (0, 30, 420, 20000)))
    X = tuple(map(F, (0, "1.25", 10, 33)))
    lambdas = (5, 32, 50)
    # tan^2(pi/10) = 1 - 2/sqrt(5). pi < 22/7.
    require(5 * (1 - U**2)**2 < 4)
    t = F(22, 7 * 90)
    require(2 * (t / (1 - t**2 / 2))**2 < Q[0]**2)
    require(50 < (A[0] - 6 * Q[0] / Z[0])**2 and A[0] > 6 * Q[0] / Z[0])
    for q, z in zip(Q, Z):
        require(q**2 + z**2 < 1)
    for j in range(3):
        q, z, k, a, e, x = Q[j], Z[j], K[j], A[j], E[j], X[j]
        qo, zo, lam = Q[j + 1], Z[j + 1], lambdas[j]
        lo, hi = (F(".5"), F(15)) if j < 2 else (F(20), F(200))
        c = k * (N - 1)
        for n in (F(1), N):
            rhs = (n + 1 + (1 + U**2) * k**2 * (n - 1)) / (2 * k) + U * q
            require(rhs > 0 and n**2 - q**2 > rhs**2)
        require(q + U * c < qo and z > c and zo > U * qo)
        if j < 2:
            require(a + (3 + hi) * qo / zo < A[j + 1])
        b, v, r = 1 / z**3, q / z, 1 + 3 / lo
        guard_a = (U * e + a * U) / 3
        guard_b = U * e / lo + U * r * b * x + (a / lo + r * v) * U
        require(max(guard_a, guard_b) < lam and lam < 100)
        w, R, B = U * (1 + lam), zo - U * qo, 1 - U * v
        require(B > 0 and R > 0)
        y = x + c * w + U * c / R * ((U + v) * x + (q + c * U) * w)
        D = (U * e + a * w + (3 + U * a) / B * (v * w + U * b * x)) / B
        pos = e + (v + qo / zo) * D + (3 + hi) * max(b * x, y / zo**3)
        require(y < X[j+1] and pos < E[j+1])
        print(f"stage {j+1}: guard {float(max(guard_a,guard_b)):.6f} < {lam}, "
              f"momentum {float(y):.6f} < {X[j+1]}, position {float(pos):.6f} < {E[j+1]}")
    print("All rational inequalities passed. Displayed decimals are informative only.")


if __name__ == "__main__":
    verify()
