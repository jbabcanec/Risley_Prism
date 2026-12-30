"""Float search over director constants using the certified leaf data (selection aid only).

The final constants are re-checked in exact arithmetic by whole_field.py.
"""
import math
import pickle
import sys
from fractions import Fraction as Q

import numpy as np

sys.path.insert(0, "..")
sys.path.insert(0, ".")
import whole_field as W


def load(path=None):
    """Use a pickled WholeField if a path is given, otherwise build one (about four minutes)."""
    wf = pickle.load(open(path, "rb")) if path else W.WholeField()
    n = len(wf.leaves)
    r2min = np.array([float(p[0]) for p, _ in wf.leaves])
    r2max = np.array([float(p[1]) for p, _ in wf.leaves])
    alo = np.array([float(p[2][0]) if p[2] is not None else np.nan for p, _ in wf.leaves])
    ahi = np.array([float(p[2][1]) if p[2] is not None else np.nan for p, _ in wf.leaves])
    rec = np.array([[[float(v) for v in shaft] for shaft in r] for _, r in wf.leaves]) * (1 + 1e-12)
    return wf, dict(r2min=r2min, r2max=r2max, alo=alo, ahi=ahi, rec=rec)


def hit(d, lo, hi):
    if hi - lo >= 2 * math.pi:
        return np.ones(len(d["alo"]), bool)
    out = np.isnan(d["alo"])
    for k in range(-2, 3):
        out |= (d["alo"] + 2 * math.pi * k <= hi) & (d["ahi"] + 2 * math.pi * k >= lo)
    return out


def evaluate(wf, d, V, omega_r, window, hyst=0.3, r_cmin=3.4, r_t1=3.95, r_t2=4.5, band=0.1, verbose=False):
    lock = wf.outer.lock(Q(r_cmin).limit_denominator(1000), Q(r_t2 + V * window).limit_denominator(1000))
    C1, d2 = float(lock["d1"]), float(lock["d2"])
    c0, s0 = wf.lock_point(Q(r_cmin).limit_denominator(1000))
    c0 = (float(c0[0]), float(c0[1])); s0 = (float(s0[0]), float(s0[1]))
    ratio2 = (omega_r / V) ** 2
    if ratio2 <= C1 * C1:
        return None
    r_a = 1 / math.sqrt(ratio2 - C1 * C1)
    edges = np.arange(0, r_t1 + 1e-9, band)
    fine = np.linspace(r_a, r_t1 + 0.5, 4000)
    eta = np.sqrt(np.maximum(ratio2 - 1 / fine ** 2, 0)) - C1
    integ = np.concatenate([[0], np.cumsum(np.maximum(eta[:-1], 0) * np.diff(fine))])
    E = np.maximum(math.pi + 1e-9 + hyst - np.interp(edges, fine, integ, left=0.0), 0.0)
    locked = edges[E <= 0]
    if len(locked) == 0 or r_t1 - V * window < locked[0]:
        return None
    r_lock = locked[0]
    lag, gdd = omega_r * window / 2, 2 * omega_r / window
    worst_rate, worst_acc = omega_r, gdd
    for k in range(len(edges) - 1):
        r1, r2 = edges[k], edges[k + 1]
        # c range
        if r1 >= r_cmin:
            lk = wf.outer.lock(Q(r1).limit_denominator(1000), Q(r2).limit_denominator(1000))
            lo, hi = float(lk["c_lo"]), float(lk["c_hi"])
        else:
            vals = [c + s * (r - r_cmin) for c in c0 for s in s0 for r in (r1, min(r2, r_cmin))]
            lo, hi = min(vals), max(vals)
        if r1 - V * window >= r_lock:
            rmin = r1 - V * window
            K = math.sqrt(1 / rmin ** 2 + C1 ** 2)
            K2 = 1 / rmin ** 2 + max(d2, C1 / rmin)
            g1, g2, M = K * V, min(2 * K * V / window, K + K2 * V * V), K * V * window / 2
        else:
            g1, g2, M = omega_r, gdd, E[k] + lag
        a_lo, a_hi = -hi - M, -lo + M
        # containment in the certified region
        reg = wf.region
        full = a_hi - a_lo >= 2 * math.pi
        has_pi = full or any(a_lo <= (2 * j + 1) * math.pi <= a_hi for j in range(-3, 3))
        has_0 = full or any(a_lo <= 2 * j * math.pi <= a_hi for j in range(-3, 3))
        cmin = -1.0 if has_pi else min(math.cos(a_lo), math.cos(a_hi))
        cmax = 1.0 if has_0 else max(math.cos(a_lo), math.cos(a_hi))
        cx, R2, xm = float(reg.cx), float(reg.r2), float(reg.xmax)
        if r2 * max(cmax, 0) > xm or any(r * r + cx * cx - 2 * r * cx * cmin > R2 * R2 for r in (r1, r2)):
            return None
        sel = (d["r2min"] <= r2 * r2) & (d["r2max"] >= r1 * r1) & hit(d, a_lo, a_hi)
        if not sel.any():
            return None
        rec = d["rec"][sel]
        gz, Qg, Hn, Qzg, Qgg = (rec[..., i] for i in range(5))
        rate = (gz * V + Qg * g1).max()
        acc = (gz + Qg * g2 + Hn * V * V + 2 * Qzg * V * g1 + Qgg * g1 * g1).max()
        if verbose:
            print(f"   r [{r1:.2f},{r2:.2f}] M={M:.3f} rate {rate:.4f} acc {acc:.4f}")
        worst_rate, worst_acc = max(worst_rate, rate), max(worst_acc, acc)
    return worst_rate, worst_acc, r_lock


if __name__ == "__main__":
    wf, d = load(sys.argv[1] if len(sys.argv) > 1 else None)
    for V in (0.09, 0.10, 0.11, 0.12, 0.13):
        best = None
        for omega_r in np.arange(0.12, 0.30, 0.005):
            for window in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
                for r_t1 in (3.95, 4.0):
                    res = evaluate(wf, d, V, float(omega_r), window, r_t1=r_t1)
                    if res is None:
                        continue
                    load_ = max(res[0] / 0.4, res[1] / 1.0)
                    if best is None or load_ < best[0]:
                        best = (load_, float(omega_r), window, r_t1, res[0], res[1], res[2])
        print("V =", V, "->", None if best is None else [round(float(v), 4) for v in best], flush=True)
