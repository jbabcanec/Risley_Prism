"""Float study (not a proof): shaft demands of the director scheme over its used region.

Director = one shaft (index d); the other two solve the exact two-shaft inverse.
Used region at target radius r: director misaligned from its lock direction by at most
M(r) = E(r) + omega_r*window/2, with E the pursuit envelope.  Reports the largest shaft
rate and acceleration bounds over the region for given (V, omega_r, window).
"""
import sys

import numpy as np

from proto import spot, wrap, A
from rim_design import Family


def fwd(d, g, rel):
    q = [0.0, 0.0, 0.0]
    others = [j for j in range(3) if j != d]
    q[d] = g
    q[others[0]] = g + rel[0]
    q[others[1]] = g + rel[1]
    return np.array(spot(q[0], q[1], q[2]))


def solve(d, rel, y):
    rel = np.array(rel, float)
    for _ in range(40):
        f = fwd(d, 0.0, rel) - y
        if f @ f < 1e-24:
            break
        h = 1e-6
        J = np.column_stack([(fwd(d, 0.0, rel + h * e) - fwd(d, 0.0, rel - h * e)) / (2 * h) for e in np.eye(2)])
        rel = rel - np.linalg.solve(J, f)
    return rel


def derivs(d, rel):
    """DP (2x2) and Hessians of P (2 x 2x2) at the pair angles rel, by finite differences of the forward map."""
    h = 1e-4
    E = np.eye(2)
    J = np.column_stack([(fwd(d, 0.0, rel + h * e) - fwd(d, 0.0, rel - h * e)) / (2 * h) for e in E])
    HG = np.zeros((2, 2, 2))
    f0 = fwd(d, 0.0, rel)
    for a in range(2):
        for b in range(2):
            HG[:, a, b] = (fwd(d, 0.0, rel + h * E[a] + h * E[b]) - fwd(d, 0.0, rel + h * E[a] - h * E[b])
                           - fwd(d, 0.0, rel - h * E[a] + h * E[b]) + fwd(d, 0.0, rel - h * E[a] - h * E[b])) / (4 * h * h)
    DP = np.linalg.inv(J)
    HP = np.zeros((2, 2, 2))
    for j in range(2):
        for k in range(2):
            HP[j] -= DP[j, k] * (DP.T @ HG[k] @ DP)
    return DP, HP


def envelope(r, V, omega_r, hyst, cprime):
    """Pursuit envelope E(r): E' = -(sqrt((omega_r/V)^2 - 1/r^2) - |c'|), E = pi + hyst inside."""
    rs = np.linspace(0.0, r.max(), 20001)
    rate = np.sqrt(np.maximum((omega_r / V) ** 2 - 1 / np.maximum(rs, 1e-9) ** 2, 0.0)) - np.abs(cprime(rs))
    rate = np.maximum(rate, 0.0)
    E = np.maximum(np.pi + hyst - np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(rs))]), 0.0)
    return np.interp(r, rs, E)


def study(V, omega_r, window, d=1, hyst=0.3, r_max=5.4, r_cmin=2.6, nr=55, nm=61, verbose=True):
    fam = Family()
    u = fam.u
    others = [j for j in range(3) if j != d]
    tau_of_r = lambda r: np.interp(fam.R - r, fam.depth, fam.tau)
    beta_of_tau = lambda t: np.interp(t, fam.tau, fam.beta)

    def c_raw(r):
        t = tau_of_r(r)
        return -(u[d] * t - beta_of_tau(t))          # lock direction of the target in the director frame

    h = 1e-4
    c0, c1 = c_raw(r_cmin), (c_raw(r_cmin + h) - c_raw(r_cmin - h)) / (2 * h)
    cfun = lambda r: np.where(r >= r_cmin, c_raw(np.maximum(r, r_cmin)), c0 + c1 * (r - r_cmin))
    cprime = lambda r: np.where(r >= r_cmin, (c_raw(np.maximum(r, r_cmin) + h) - c_raw(np.maximum(r, r_cmin) - h)) / (2 * h), c1)
    radii = np.linspace(0.02, r_max, nr)
    E = envelope(radii, V, omega_r, hyst, cprime)
    M = E + omega_r * window / 2
    gdd = 2 * omega_r / window
    worst = dict(rate=0.0, acc=0.0)
    table = []
    for r, m_max in zip(radii, M):
        m_max = min(m_max, np.pi)
        tau = float(tau_of_r(max(r, 0.5)))
        rel = np.array([(u[others[0]] - u[d]) * tau, (u[others[1]] - u[d]) * tau])
        c = float(cfun(r))
        row_rate, row_acc = 0.0, 0.0
        for sgn in (1, -1):
            cur = solve(d, rel, r * np.array([np.cos(c), np.sin(c)]))
            for m in np.linspace(0, m_max, nm) * sgn:
                y = r * np.array([np.cos(c + m), np.sin(c + m)])
                cur = solve(d, cur, y)
                DP, HP = derivs(d, cur)
                Jy = np.array([-y[1], y[0]])
                for j in range(2):
                    gz = np.hypot(*DP[j])
                    Qg = 1 - DP[j] @ Jy
                    Hn = np.abs(np.linalg.eigvalsh(HP[j])).max()
                    Qzg = np.hypot(*(-HP[j] @ Jy + np.array([DP[j, 1], -DP[j, 0]])))
                    Qgg = Jy @ HP[j] @ Jy - DP[j] @ y
                    rate = gz * V + abs(Qg) * omega_r
                    acc = gz * A + abs(Qg) * gdd + Hn * V * V + 2 * Qzg * V * omega_r + abs(Qgg) * omega_r ** 2
                    row_rate, row_acc = max(row_rate, rate), max(row_acc, acc)
        table.append((r, m_max, row_rate, row_acc))
        worst["rate"], worst["acc"] = max(worst["rate"], row_rate), max(worst["acc"], row_acc)
    if verbose:
        for r, m, ra, ac in table[::3]:
            print(f"   r={r:5.2f}  misalign<= {m:5.2f} rad   rate<= {ra:.3f}  acc<= {ac:.3f}")
    return worst


if __name__ == "__main__":
    V = float(sys.argv[1]) if len(sys.argv) > 1 else 0.18
    omega_r = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    window = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    w = study(V, omega_r, window, d=d)
    print(f"director shaft {d + 1}, V={V}, omega_r={omega_r}, window={window}: worst rate {w['rate']:.3f}, worst acc {w['acc']:.3f}")
