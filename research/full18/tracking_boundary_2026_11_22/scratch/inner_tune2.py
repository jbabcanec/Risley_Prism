"""Float tuning (not a proof): director pursuit that never crosses the back direction."""
import numpy as np
from rim_design import Family
A = 1.0

def lock_angle(d, radii, r_cmin=2.6):
    fam = Family(); u = fam.u
    tau_of_r = lambda r: np.interp(fam.R - r, fam.depth, fam.tau)
    beta_of_tau = lambda t: np.interp(t, fam.tau, fam.beta)
    c_raw = lambda r: -(u[d] * tau_of_r(r) - beta_of_tau(tau_of_r(r)))
    h = 1e-4
    c0, c1 = c_raw(r_cmin), (c_raw(r_cmin + h) - c_raw(r_cmin - h)) / (2 * h)
    return np.array([c_raw(r) if r >= r_cmin else c0 + c1 * (r - r_cmin) for r in radii])

def evaluate(tab, c, V, omega_r, window, r_stop=5.4, detail=False):
    radii, ms, out, cp = tab["radii"], tab["ms"], tab["out"], tab["cp"]
    rs = np.linspace(0.0, radii.max(), 20001)
    cpi = np.interp(rs, radii, np.abs(cp))
    rate = np.maximum(np.sqrt(np.maximum((omega_r / V) ** 2 - 1 / np.maximum(rs, 1e-9) ** 2, 0.0)) - cpi, 0.0)
    I = np.interp(radii, rs, np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(rs))]))
    lag = omega_r * window / 2
    gdd = 2 * omega_r / window
    worst_rate = worst_acc = 0.0
    rows = []
    for i, r in enumerate(radii):
        if r > r_stop: break
        mbad = (np.pi - c[i] + np.pi) % (2 * np.pi) - np.pi
        Lp, Lm = (mbad, 2 * np.pi - mbad) if mbad > 0 else (2 * np.pi - abs(mbad), abs(mbad))
        Ep, Em = max(0.0, Lp - I[i]) + lag, max(0.0, Lm - I[i]) + lag
        if Ep + Em >= 2 * np.pi:
            sel = np.ones(len(ms), bool)
        else:
            w = (ms[:, None] + 2 * np.pi * np.array([-1, 0, 1])[None, :])
            sel = ((w <= Ep + 1e-9) & (w >= -Em - 1e-9)).any(axis=1)
        blk = out[i, sel]
        if np.isnan(blk).any():
            return (np.inf, np.inf, None, rows) if detail else (np.inf, np.inf, None)
        gz, Qg, Hn, Qzg, Qgg = (blk[..., k] for k in range(5))
        ra = (gz * V + Qg * omega_r).max()
        ac = (gz * A + Qg * gdd + Hn * V * V + 2 * Qzg * V * omega_r + Qgg * omega_r ** 2).max()
        rows.append((r, Ep, Em, ra, ac))
        worst_rate, worst_acc = max(worst_rate, ra), max(worst_acc, ac)
    lockr = radii[np.argmax(I >= 2 * np.pi)] if (I >= 2 * np.pi).any() else np.inf
    full = np.interp(max(Lp, Lm), I, radii) if I.max() >= max(Lp, Lm) else np.inf
    return (worst_rate, worst_acc, full, rows) if detail else (worst_rate, worst_acc, full)

if __name__ == "__main__":
    for d in (0, 1):
        tab = np.load(f"inner_table_d{d}.npz")
        c = lock_angle(d, tab["radii"])
        print("director shaft", d + 1, " lock angle at r=3:", np.interp(3.0, tab["radii"], c))
        for V in (0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22):
            cands = []
            for omega_r in np.arange(0.10, 0.40, 0.01):
                for window in (0.75, 1.0, 1.5, 2.0, 3.0):
                    ra, ac, full = evaluate(tab, c, V, omega_r, window)
                    if full is not None and full < 5.0:
                        cands.append((max(ra / 0.4, ac / 1.0), omega_r, window, ra, ac, full))
            if cands:
                b = min(cands)
                print(f"   V={V:.2f}: least load {b[0]:.3f} at omega_r={b[1]:.2f} window={b[2]} rate={b[3]:.3f} acc={b[4]:.3f} locked by r={b[5]:.2f}")
            else:
                print(f"   V={V:.2f}: no feasible setting")
