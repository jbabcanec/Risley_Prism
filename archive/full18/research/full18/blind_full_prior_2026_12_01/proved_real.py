"""The proved yes or no of November 30 with the wedge angles UNKNOWN and a realistic tilt.

Class (what the solver may assume; everything else it has to find or to exclude):
    three wedges, each with its own unknown wedge angle between 1 and 8 degrees, any orientation
    glass index 1.51509 (fixed: the mathematics of this solver is worked out for one glass)
    beam tilt up to 2 degrees in each direction, beam offset up to 5 mm in each direction
    gap 2 to 15 mm, screen 50 to 200 mm, speeds up to 2 turns per second
Against the class of November 30: wedge angle 1 to 8 degrees instead of 3.875 to 3.892, tilt 2
degrees instead of 0.35.

The solver is joint.decide of guarantee_2026_11_30, unchanged. Only the class it is given is
new, and the list of combination tones it models is closed under exchange of the wedges (for
the old classes that list already was). A YES is checked in bracketed arithmetic
(airtight.replay). A NO is a proof for this class.

One test: draw a setting of the class, trace 225 to 320 spots at 16 per second with timing
jitter, round to 1 um, add up to 5 um to each coordinate; tolerance 10 um. For a NO test one
coordinate of one spot is then moved by 30 um.

    python -B proved_real.py [count] [seed] [max wedge angle]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from fractions import Fraction
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "guarantee_2026_11_30"))
import certified                                         # noqa: E402
import joint                                             # noqa: E402
import model                                             # noqa: E402
import solve_scan                                        # noqa: E402

EPS = 0.010
FLOOR = 1e-4                    # combination tones whose proved size exceeds this (mm) are modelled one by one


def real_class(max_wedge_deg=8.0, min_wedge_deg=1.0, tilt_deg=2.0):
    r_hi = float(np.tan(np.deg2rad(max_wedge_deg)))
    t = float(np.tan(np.deg2rad(tilt_deg)))
    ru = Fraction(int(np.ceil(r_hi * 200)), 200)
    rq = Fraction(int(np.ceil(np.sqrt(2) * t * 400)), 400)
    return dict(certified.WIDE, r_lo=float(np.tan(np.deg2rad(min_wedge_deg))), r_hi=r_hi, t_max=t, b_max=5.0,
                radii=dict(ru=ru, rq=rq, cmax=Fraction(20), gmax=Fraction(16), dmax=Fraction(210)))


def mode_constants_closed(cls):
    """joint.mode_constants with the list of modelled modes closed under permutations of the
    wedges (the original asserts that it already is, which holds for the classes of November 30)."""
    ex = certified.expansion(cls)
    con = certified.class_constants(cls)
    r = np.array([cls["r_hi"]] * 3)
    size = (ex.coef * np.prod(r[None, :] ** ex.m, axis=1) * con["qmax"] ** ex.pq * con["cmax"] ** ex.pc
            * cls["g_hi"] ** ex.pg * cls["d_hi"] ** ex.pd)
    per = {}
    for k, s in zip(map(tuple, ex.k[ex.tone]), size[ex.tone]):
        per[k] = per.get(k, 0.0) + float(s)
    chosen = set()
    for k, v in per.items():
        if v > FLOOR:
            chosen |= set(itertools.permutations(k))
    listed = sorted(chosen)
    orbit = {k: max(per.get(p, 0.0) for p in set(itertools.permutations(k))) * (1 + 1e-12) for k in listed}
    rest = sum(v for k, v in per.items() if k not in chosen) * (1 + 1e-12) + ex.tail + 1e-12
    assert cls.get("wedges", 3) == 3
    return dict(modes=np.array(listed, dtype=float), rho=np.array([orbit[k] for k in listed]), rest=float(rest),
                per_slot={k: per.get(k, 0.0) for k in listed})


def draw(rng, cls, noise=5):
    n = int(rng.integers(225, 321))
    t = rng.uniform(0.001, 0.499) + np.arange(n) / 16 + np.r_[0, rng.integers(-2400, 2401, n - 1) * 1e-6]
    th = np.r_[rng.uniform(-cls["f_cap"], cls["f_cap"], 3) * 0.999, rng.uniform(-np.pi, np.pi, 3),
               np.tan(np.deg2rad(rng.uniform(np.rad2deg(np.arctan(cls["r_lo"])), np.rad2deg(np.arctan(cls["r_hi"])), 3))),
               rng.uniform(-cls["t_max"], cls["t_max"], 2), rng.uniform(-cls["b_max"], cls["b_max"], 2),
               rng.uniform(cls["g_lo"], cls["g_hi"]), rng.uniform(cls["d_lo"], cls["d_hi"])]
    tc = 0.5 * (t[0] + t[-1])
    trace = model.trace(th, t, tc)
    data = (np.round(trace * 1000) + rng.integers(-noise, noise + 1, trace.shape)) / 1000
    return t, data, th


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261208
    max_wedge = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    joint.mode_constants = mode_constants_closed
    cls = real_class(max_wedge)
    mc = mode_constants_closed(cls)
    con = certified.class_constants(cls)
    print("class: wedges 1 to %.0f deg unknown, tilt 2 deg; modelled combination tones %d, the rest at most %.1f um, beyond ninth order %.2f um"
          % (max_wedge, len(mc["modes"]), 1000 * mc["rest"], 1000 * certified.expansion(cls).tail), flush=True)
    rng = np.random.default_rng(seed)
    rows = []
    out_file = HERE / f"proved_real_{int(max_wedge)}deg_{seed}.json"
    for i in range(count):
        t, data, th = draw(rng, cls)
        wedges = np.round(np.rad2deg(np.arctan(th[6:9])), 2).tolist()
        fit = solve_scan.answer(t, data, EPS, cls, effort=3, seconds=seconds)
        moved = data.copy()
        k, c = int(rng.integers(len(t))), int(rng.integers(2))
        moved[k, c] += 0.030 * (1 if rng.integers(2) else -1)
        no = solve_scan.answer(t, moved, EPS, cls, effort=3, seconds=seconds)
        row = dict(index=i, wedges_deg=wedges, speeds=np.round(th[:3], 4).tolist(), tilt_deg=np.round(np.rad2deg(np.arctan(th[9:11])), 2).tolist(),
                   fit=dict(status=fit["status"], seconds=round(fit["seconds"], 1), reason=fit.get("reason"), programs=fit.get("programs")),
                   moved=dict(status=no["status"], seconds=round(no["seconds"], 1), reason=no.get("reason"), programs=no.get("programs")))
        if fit["status"] == "YES":
            found = np.array(fit["native"])
            row["fit"]["error_um"] = 1000 * fit["error_mm"]
            row["fit"]["wedges_found_deg"] = np.round(np.rad2deg(np.arctan(abs(found[6:9]))), 3).tolist()
        rows.append(row)
        print("scan %2d wedges %s deg  with a fit: %s %.0f s   one spot moved: %s %.0f s  %s" % (
            i, wedges, fit["status"], fit["seconds"], no["status"], no["seconds"],
            (no.get("reason") or "")[:60] if no["status"] != "NO" else ""), flush=True)
        out_file.write_text(json.dumps(dict(seed=seed, max_wedge_deg=max_wedge, rows=rows), indent=1), encoding="utf-8")
    yes = sum(r["fit"]["status"] == "YES" for r in rows)
    nos = sum(r["moved"]["status"] == "NO" for r in rows)
    wrong = sum(r["fit"]["status"] == "NO" for r in rows) + sum(r["moved"]["status"] == "YES" for r in rows)
    print("DONE: with a fit: YES in %d of %d; one spot moved: NO proved in %d of %d; wrong answers %d" % (yes, count, nos, count, wrong), flush=True)


if __name__ == "__main__":
    main()
