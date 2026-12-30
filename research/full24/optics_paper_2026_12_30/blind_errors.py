"""Errors of the bend, the wedge and the index in the 193 accepted fits of the December 29 blind test.

Reads the stored results of recover24_2026_12_29. No search is run, and the records without an accepted
fit are skipped. The wedge of prism j is the vector w = b - a (exit slope minus entrance slope), its bend
is q = (n - 1) w, the first-order change of direction of the beam.

    python -B blind_errors.py        writes blind_errors.json
"""
import json

import numpy as np

import trace
from trace import HERE

SOURCE = HERE.parent / "recover24_2026_12_29"


def split(x):
    a, b = x[3:9:2] + 1j * x[4:9:2], x[9:15:2] + 1j * x[10:15:2]
    n = x[15:18]
    return n, b - a, (n - 1) * (b - a)


def line(label, v):
    v = np.sort(np.ravel(v))
    print("  %-42s median %9.3g   90 percent %9.3g   largest %9.3g" % (label, np.median(v), np.percentile(v, 90), v[-1]))
    return dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), largest=float(v[-1]))


def main():
    rows = []
    for part in range(4):
        rows += json.loads((SOURCE / f"realistic24_results_20261230_part{part}of4.json").read_text(encoding="utf-8"))["rows"]
    fits = [(np.array(r["truth"], float), np.array(r["found"], float)) for r in rows if r["solved"]]
    print("accepted fits:", len(fits), "of", len(rows))
    n0, w0, q0 = (np.array(v) for v in zip(*(split(t) for t, _ in fits)))
    n1, w1, q1 = (np.array(v) for v in zip(*(split(f) for _, f in fits)))
    out = {}
    out["index"] = line("index error", abs(n1 - n0))
    out["power"] = line("relative error of n - 1", abs(n1 - n0) / (n0 - 1))
    out["wedge"] = line("relative error of the wedge vector", abs(w1 - w0) / abs(w0))
    out["bend"] = line("relative error of the bend vector", abs(q1 - q0) / abs(q0))
    out["bend_absolute"] = line("error of the bend vector (rad)", abs(q1 - q0))
    lever0 = [np.array([t[18] + 2 * t[19] + 3 / t[16] + 3 / t[17], t[18] + t[19] + 3 / t[17], t[18]]) / 3 for t, _ in fits]
    lever1 = [np.array([t[18] + 2 * t[19] + 3 / t[16] + 3 / t[17], t[18] + t[19] + 3 / t[17], t[18]]) / 3 for _, t in fits]
    A0, A1 = q0 * np.array(lever0), q1 * np.array(lever1)
    out["circle"] = line("relative error of bend times lever arm", abs(A1 - A0) / abs(A0))
    d0, d1 = (np.array([p[k][18] for p in fits]) / 3 for k in (0, 1))
    out["distance"] = line("relative error of the screen distance", abs(d1 - d0) / d0)
    strong = abs(q0) > 0.02
    print("  prisms with a bend above 0.02 rad: %d of %d" % (strong.sum(), strong.size))
    out["bend_strong"] = line("the same, bends above 0.02 rad", (abs(q1 - q0) / abs(q0))[strong])
    print("  median of (relative wedge error) / (relative bend error): %.1f" % np.median((abs(w1 - w0) / abs(w0)) / (abs(q1 - q0) / abs(q0))))
    print("  correlation of fitted and true: index %.3f, bend size %.6f, wedge size %.3f"
          % tuple(np.corrcoef(np.ravel(u), np.ravel(v))[0, 1] for u, v in ((n0, n1), (abs(q0), abs(q1)), (abs(w0), abs(w1)))))
    out["relative"] = dict(bend=(abs(q1 - q0) / abs(q0)).ravel().tolist(), wedge=(abs(w1 - w0) / abs(w0)).ravel().tolist())
    out["fits"] = dict(index_true=n0.ravel().tolist(), index_fit=n1.ravel().tolist(), bend_true=abs(q0).ravel().tolist(), bend_fit=abs(q1).ravel().tolist(),
                       wedge_true=abs(w0).ravel().tolist(), wedge_fit=abs(w1).ravel().tolist())
    trace.save("blind_errors.json", out)


if __name__ == "__main__":
    main()
