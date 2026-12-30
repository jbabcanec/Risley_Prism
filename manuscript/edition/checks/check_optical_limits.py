"""Cross-check the manuscript's analytic limits against exact-form ray tracing.

Run from the repository root with python -B check_optical_limits.py.
Uses mpmath and two existing rational-arithmetic audit modules.
The high-precision computations here are consistency tests, not certificates.
"""

import sys
from pathlib import Path
import mpmath as m

sys.path.insert(0, str(Path("research/full18/passive_uniqueness_2026_12_13").resolve()))
import check_rank_bridge as bridge
import check_fold as fold

m.mp.dps = 105


def mp(x):
    return m.mpf(x.numerator) / int(x.denominator)


def q(x):
    return m.mpf(x)


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


def spin(a, x):
    return m.matrix(
        [m.cos(a) * x[0] - m.sin(a) * x[1], m.sin(a) * x[0] + m.cos(a) * x[1]]
    )


def exact(v, k, eps):
    """Trace the ray at time k with the launch correction from Eq. (43).

    v holds corrected source coordinates, launch direction cosines,
    horizontal and vertical amplitudes, indices, spacings and angular rates.
    """
    b = v[0:2]
    z = v[2:4]
    n = v[10:13]
    g = v[13]
    d = v[14]
    omega = v[15:]
    B0 = 6 + 2 * g + d + sum(3 / a for a in n)
    p = b - B0 * z + 6 * z / m.sqrt(1 - dot(z, z))
    for j in range(3):
        A = spin(k * omega[j], m.matrix([v[4 + j], v[7 + j]]))
        L = d + (2 - j) * g + sum(3 / a for a in n[j + 1 :])
        K = L * (n[j] - 1)
        w = eps * A / K
        u = w / m.sqrt(1 - dot(w, w))
        H = m.sqrt(n[j] ** 2 - dot(z, z))
        P = H - dot(u, z)
        D = 1 + dot(u, u)
        E = m.sqrt(P * P - D * (n[j] ** 2 - 1))
        lam = (P - E) / D
        x = p + (3 + dot(u, p)) / P * z
        z = z + lam * u
        p = x + ((g if j < 2 else d) - dot(u, x)) * z / (H - lam)
    return p


# Test both rank witnesses with the columns independently differentiated.
v = m.matrix(
    [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, q(4) / 3, q(7) / 5, q(3) / 2, 6, 100]
    + [2 * m.atan(1 / q(z)) for z in [20, 10, 4]]
)
eps = q("1e-16")
diff = q("1e-42")
M = m.matrix(34, 18)
for j in range(18):
    w = v.copy()
    w[j] += m.j * diff
    for k in range(17):
        spot = exact(w, k, eps)
        for z in (0, 1):
            M[2 * k + z, j] = (
                spot[z].imag / diff / (1 if j < 2 else eps**2 if 10 <= j < 15 else eps)
            )
R = bridge.matrix()
Q = m.matrix([[mp(a) for a in row] for row in R])
T = m.diag([k // 2 for k in range(34)])
Qm = m.matrix(34, 33)
Qm[:, :15] = M[:, :15]
Qm[:, 15:30] = T * M[:, :15]
Qm[:, 30:] = T * M[:, 15:]
Qn = m.matrix(34, 18)
Qn[:, :15] = Q[:, :15]
Qn[:, 15:] = Q[:, 22:25]
print("max normalized column discrepancy", m.nstr(max([abs(q) for q in Qn - M]), 10))
print(
    "relative determinant error. first 18",
    m.nstr(abs((m.det(M[:18, :]) - m.det(Qn[:18, :])) / m.det(Qn[:18, :])), 10),
)
print(
    "relative determinant error. first 33",
    m.nstr(abs((m.det(Qm[:33, :]) - m.det(Q[:33, :])) / m.det(Q[:33, :])), 10),
)
if max([abs(q) for q in Qn - M]) >= m.mpf("3e-17"):
    raise ArithmeticError("Normalized differential exceeds the reference discrepancy.")
if abs((m.det(M[:18, :]) - m.det(Qn[:18, :])) / m.det(Qn[:18, :])) >= m.mpf("3e-14"):
    raise ArithmeticError("First-nine determinant does not approach its limit.")
if abs((m.det(Qm[:33, :]) - m.det(Q[:33, :])) / m.det(Q[:33, :])) >= m.mpf("3e-13"):
    raise ArithmeticError("Augmented determinant does not approach its limit.")

# Reconstruct the two roots in the limiting map shown in Figure 3.
m.mp.dps = 175
vw = fold.rows()
cw, pw, nw = [fold.determinant(fold.jacobian(vw, q)) for q in (0, 1, -1)]
a, b, h = map(mp, [(pw + nw) / 2 - cw, (pw - nw) / 2, cw])
rx = (-b / a + m.sqrt((b / a) ** 2 - 4 * h / a)) / 2
print("fold", m.nstr(rx, 22))
V = m.matrix([[mp(x) for x in v] for v, w in vw])
W = m.matrix([[mp(x) for x in w] for v, w in vw])


def F(x):
    n = list(x[11:14])
    g, d = x[14], x[15]
    S = [d + (2 - j) * g + sum(3 / z for z in n[j + 1 :]) for j in range(3)]
    C = [
        1 / ((n[j] - 1 if j == i else n[j]) * S[i] * S[j])
        for j in range(3)
        for i in range(j + 1)
    ]
    C += [e / (n[j] * S[j]) for e in x[16:] for j in range(3)]
    return V * x[:11] + W * m.matrix(C)


x0 = m.matrix([0] * 11 + [m.mpf(4) / 3, m.mpf(7) / 5, m.mpf(3) / 2, 6, 100, rx, 0])
y0 = F(x0)
y0[8] -= m.mpf("0.00002")
J = m.matrix([[mp(x) for x in row] for row in fold.jacobian(vw, 0)]) + rx * (
    m.matrix([[mp(x) for x in row] for row in fold.jacobian(vw, 1)])
    - m.matrix([[mp(x) for x in row] for row in fold.jacobian(vw, 0)])
)
for j in range(18):
    J[8, j] = int(j == 11)
roots = []
for sign, n in [(-1, "1.30987"), (1, "1.35938")]:
    dx = m.matrix(18, 1)
    dx[8] = sign * m.mpf("0.025")
    x = x0 + m.lu_solve(J, dx)
    x = m.findroot(
        lambda *z: F(m.matrix(z)) - y0, tuple(x), tol=m.mpf("1e-45"), maxsteps=20
    )
    print("root", m.nstr(x[11], 22), "resid", m.nstr(m.norm(F(x) - y0), 4))
    if abs(x[11] - m.mpf(n)) > m.mpf("5e-6") or m.norm(F(x) - y0) > m.mpf("1e-42"):
        raise ArithmeticError("Fold caption value or residual check failed.")
    roots.append(x)
# Observe directly how the exact optics approach the Taylor limit.

A = [m.matrix([1, m.mpf(i + 1) / 10]) for i in range(3)]
lmb = [1, 5, 25]
T = [m.mpf(i - 4) / 4 for i in range(9)]
iv = m.matrix([[t**l for l in range(9)] for t in T]) ** -1


def finite(x, kap, eps):
    """Scale the experiment, trace it, and apply the inverse Vandermonde."""
    vv = m.matrix(
        [1 + eps**2 * x[0], eps**2 * x[1], eps * x[16], eps * x[17]]
        + [1 + eps * x[2 + j] for j in range(3)]
        + [A[j][1] + eps * x[5 + j] for j in range(3)]
        + list(x[11:16])
        + [kap * (lmb[j] + eps * x[8 + j]) for j in range(3)]
    )
    dif = []
    for tt in T:
        base = m.matrix([1, 0]) + eps * sum(
            [spin(kap * tt * lmb[j], A[j]) for j in range(3)], m.matrix(2, 1)
        )
        dif.append((exact(vv, tt, eps) - base) / eps**2)
    Y = iv * m.matrix([list(p) for p in dif])
    return m.matrix([Y[j, i] / kap**j for i in range(2) for j in range(9)])


for kap, eps in [("1e-8", "1e-8"), ("1e-14", "1e-14")]:
    for x in roots:
        y = finite(x, m.mpf(kap), m.mpf(eps))
        print(
            "scale",
            kap,
            "n",
            m.nstr(x[11], 8),
            "maximum row error",
            m.nstr(m.norm(y - F(x), m.inf), 8),
            "relative norm",
            m.nstr(m.norm(y - F(x)) / m.norm(F(x)), 8),
        )

        if m.norm(y - F(x)) / m.norm(F(x)) > m.mpf(45) * m.mpf(eps):
            raise ArithmeticError(
                "The finite chart disagrees with the fold calculation."
            )
print("All numerical cross-checks passed.")

