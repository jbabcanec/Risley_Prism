"""Float tuning (not a proof) of the director scheme against the sensitivity tables."""
import numpy as np
A = 1.0
def evaluate(tab, V, omega_r, window, hyst=0.3, r_stop=5.4):
    radii, ms, out, cp = tab["radii"], tab["ms"], tab["out"], tab["cp"]
    rs = np.linspace(0.0, radii.max(), 20001)
    cpi = np.interp(rs, radii, np.abs(cp))
    rate = np.maximum(np.sqrt(np.maximum((omega_r / V) ** 2 - 1 / np.maximum(rs, 1e-9) ** 2, 0.0)) - cpi, 0.0)
    E = np.maximum(np.pi + hyst - np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(rs))]), 0.0)
    M = np.minimum(np.interp(radii, rs, E) + omega_r * window / 2, np.pi)
    gdd = 2 * omega_r / window
    worst_rate = worst_acc = 0.0
    for i, r in enumerate(radii):
        if r > r_stop: break
        sel = np.abs(ms) <= M[i] + 1e-9
        blk = out[i, sel]                      # (nm_sel, 2, 5)
        if np.isnan(blk).any():
            return np.inf, np.inf, None
        gz, Qg, Hn, Qzg, Qgg = (blk[..., k] for k in range(5))
        ra = gz * V + Qg * omega_r
        ac = gz * A + Qg * gdd + Hn * V * V + 2 * Qzg * V * omega_r + Qgg * omega_r ** 2
        worst_rate, worst_acc = max(worst_rate, ra.max()), max(worst_acc, ac.max())
    lock = rs[np.argmax(E <= 0)] if (E <= 0).any() else np.inf
    return worst_rate, worst_acc, lock

if __name__ == "__main__":
    for d in (0, 1):
        tab = np.load(f"inner_table_d{d}.npz")
        best = None
        for V in np.arange(0.06, 0.26, 0.01):
            for omega_r in np.arange(0.10, 0.40, 0.01):
                for window in (0.75, 1.0, 1.5, 2.0, 3.0):
                    ra, ac, lock = evaluate(tab, V, omega_r, window)
                    if ra <= 0.39 and ac <= 0.95 and lock is not None and lock < 4.9:
                        if best is None or V > best[0] + 1e-9 or (abs(V - best[0]) < 1e-9 and ra + ac < best[3] + best[4]):
                            best = (V, omega_r, window, ra, ac, lock)
        print("director shaft", d + 1, "best:", None if best is None else [round(float(v), 3) for v in best])
        # show the trade-off at a few speeds
        for V in (0.08, 0.10, 0.12, 0.14, 0.16):
            cands = []
            for omega_r in np.arange(0.10, 0.40, 0.01):
                for window in (0.75, 1.0, 1.5, 2.0, 3.0):
                    ra, ac, lock = evaluate(tab, V, omega_r, window)
                    if lock is not None and lock < 4.9:
                        cands.append((max(ra / 0.4, ac / 1.0), omega_r, window, ra, ac, lock))
            if cands:
                c = min(cands)
                print(f"   V={V:.2f}: least load {c[0]:.3f} at omega_r={c[1]:.2f} window={c[2]} rate={c[3]:.3f} acc={c[4]:.3f} lock radius={c[5]:.2f}")
