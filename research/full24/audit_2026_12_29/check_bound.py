"""Does the finite-error bound of Section 7.2 say anything at realistic noise?

Inequality (18) needs 4 K eps < c^2, with c the least singular value of the
scaled Jacobian L = DG(0) and K a Lipschitz constant of DG on a ball. This
script gives a lower bound for K at the Figure 8 scanner from the change of DG
along each coordinate axis and along the singular directions, and prints the
largest eps for which (18) can apply. It also prints the same quantities in
the affine-invariant form, where steps are measured by |L v| instead of |v|.

Second part: numerical check of the expansions (8) and (31)-(32).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sensitivity import reference, jac, SCALE, NAMES
from stack import spot


def lipschitz_lower(par, m):
    L = jac(par, m)
    U, S, Vt = np.linalg.svd(L, full_matrices=False)
    c = S[-1]
    best = (0.0, None)
    worst_inv = (0.0, None)
    dirs = [(NAMES[j], np.eye(18)[j]) for j in range(18)] + [(f"sv{k + 1}", Vt[k]) for k in range(18)]
    Linv = np.linalg.pinv(L)
    for name, v in dirs:
        t = 1e-5
        p = par + t * v * SCALE
        dL = (jac(p, m) - L) / t
        k = np.linalg.norm(dL, 2)                 # |DG(tv) - DG(0)| / |tv|, |v| = 1
        if k > best[0]:
            best = (k, name)
        # affine-invariant: the step and the test vector are both measured by |L x|.
        # In that metric L^+ (DG(tv) - DG(0)) has norm |U^T dL V S^-1| t, and the step has length |L v| t.
        lv = np.linalg.norm(L @ v)
        B = U.T @ dL @ (Vt.T / S)
        w = np.linalg.norm(B, 2) / lv
        if w > worst_inv[0]:
            worst_inv = (w, name)
    # curvature along the weakest direction: G(t v18) = t L v18 + t^2 q / 2 + ...
    v = Vt[-1]
    t = 1e-4
    q = (jac(par + t * v * SCALE, m) - jac(par - t * v * SCALE, m)) @ v / (2 * t)
    return c, best, worst_inv, np.linalg.norm(q)


par = reference()
for m in (17, 200):
    c, best, inv, curv = lipschitz_lower(par, m)
    K = best[0]
    print(f"m = {m}: c = {c:.4g} um/unit, K >= {K:.4g} um/unit^2 (largest along {best[1]})")
    print(f"   inequality (18) requires eps < c^2/(4K) <= {c * c / (4 * K):.3g} um RMS;"
          f" its ball has radius c/K <= {c / K:.3g} scaled units")
    print(f"   affine-invariant constant omega >= {inv[0]:.4g} per um (along {inv[1]});"
          f" linearization is trustworthy only for residual changes well below 1/omega = {1 / inv[0]:.3g} um")
    print(f"   along the weakest direction v18: |L v18| = c, second derivative |D2G[v18,v18]| = {curv:.4g} um/unit^2,"
          f" so the quadratic term equals the linear one at t = 2c/|D2G| = {2 * c / curv:.3g} units")

# expansions (8) and (31)-(32)
print()
print("Expansion check. eps scales the wedge sines and the launch direction cosines.")
h = 3.0
L0 = 6.0
n = np.array([1.475, 1.525, 1.5])
g, d = 8.0, 125.0
b = np.array([2.0, -3.0])
A = np.array([[0.21, 0.0], [0.11, 0.13], [-0.07, 0.17]])       # w_j = eps * A_j
q0dir = np.array([0.4, -0.3])                                   # q_0 = eps * q0dir
rho = n - 1
Lj = np.array([d + (2 - j) * g + sum(h / n[i] for i in range(j + 1, 3)) for j in range(3)])
B0 = L0 + 2 * g + d + sum(h / n[i] for i in range(3))
K = rho * Lj
for eps in (0.1, 0.05, 0.025, 0.0125):
    w = eps * A
    q0 = eps * q0dir
    sin_a = np.linalg.norm(w, axis=1)
    alpha = np.arcsin(sin_a)
    phi = np.arctan2(w[:, 1], w[:, 0])
    s0 = q0 / math.sqrt(1 - q0 @ q0)
    par2 = np.r_[0, 0, 0, alpha, phi, n, d, g, np.arctan(s0), b]
    y = np.array(spot(list(par2), 0.0, "FFF", (h, h, h), L0))
    first = b + B0 * q0 + (K[:, None] * w).sum(axis=0)
    H2 = np.zeros(2)
    for j in range(3):
        inner = (q0 + sum(rho[i] * w[i] for i in range(j))) / n[j] + w[j]
        H2 += rho[j] * inner * (w[j] @ b)
    e1 = np.linalg.norm(y - first)
    e2 = np.linalg.norm(y - (first - H2))
    print(f"  eps {eps:7.4f}  |f - first order| {e1:.3e}  |f - (first - H2)| {e2:.3e}")
print("  ratios should approach 4 and 8 when eps halves (second- and third-order remainders).")
