"""Float table (not a proof) of two-shaft-inverse sensitivities over (radius, misalignment)."""
import sys
import numpy as np
from inner_study import solve, derivs, envelope
from rim_design import Family

def build(d, r_max=5.6, nr=57, nm=121, r_cmin=2.6):
    fam = Family(); u = fam.u
    others = [j for j in range(3) if j != d]
    tau_of_r = lambda r: np.interp(fam.R - r, fam.depth, fam.tau)
    beta_of_tau = lambda t: np.interp(t, fam.tau, fam.beta)
    c_raw = lambda r: -(u[d] * tau_of_r(r) - beta_of_tau(tau_of_r(r)))
    h = 1e-4
    c0, c1 = c_raw(r_cmin), (c_raw(r_cmin + h) - c_raw(r_cmin - h)) / (2 * h)
    cfun = lambda r: c_raw(r) if r >= r_cmin else c0 + c1 * (r - r_cmin)
    radii = np.linspace(0.02, r_max, nr)
    ms = np.linspace(-np.pi, np.pi, nm)
    out = np.full((nr, nm, 2, 5), np.nan)       # gz, |Qg|, Hn, Qzg, |Qgg|
    for i, r in enumerate(radii):
        tau = float(tau_of_r(max(r, 0.5)))
        rel0 = np.array([(u[others[0]] - u[d]) * tau, (u[others[1]] - u[d]) * tau])
        c = float(cfun(r))
        mid = nm // 2
        start = solve(d, rel0, r * np.array([np.cos(c), np.sin(c)]))
        for rng_idx in (range(mid, nm), range(mid, -1, -1)):
            cur = start.copy()
            for k in rng_idx:
                m = ms[k]
                y = r * np.array([np.cos(c + m), np.sin(c + m)])
                try:
                    cur = solve(d, cur, y)
                    if not np.allclose(__import__("inner_study").fwd(d, 0.0, cur), y, atol=1e-8):
                        break
                    DP, HP = derivs(d, cur)
                except np.linalg.LinAlgError:
                    break
                Jy = np.array([-y[1], y[0]])
                for j in range(2):
                    out[i, k, j] = (np.hypot(*DP[j]), abs(1 - DP[j] @ Jy), np.abs(np.linalg.eigvalsh(HP[j])).max(),
                                    np.hypot(*(-HP[j] @ Jy + np.array([DP[j, 1], -DP[j, 0]]))), abs(Jy @ HP[j] @ Jy - DP[j] @ y))
    cp = np.gradient(np.array([cfun(r) for r in radii]), radii)
    return radii, ms, out, cp

if __name__ == "__main__":
    for d in (0, 1):
        radii, ms, out, cp = build(d)
        np.savez(f"inner_table_d{d}.npz", radii=radii, ms=ms, out=out, cp=cp)
        print("director shaft", d + 1, "table built; NaN fraction", np.isnan(out).mean())
