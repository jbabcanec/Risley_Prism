"""Evidence runs for airtight mode (airtight.decide). Rules were fixed here before running.

Target of the sprint (November 30, 2026): a NO from the certified decision for three wedges with
clearly different speeds rests only on correctly rounded additions, subtractions,
multiplications, divisions and square roots (PROOFS.md, section 14).

Criterion, fixed before the runs: on the 30 moved-spot scans of run C of evidence.py (seed
20261132), where the ordinary solver answered NO 30 times, airtight mode answers NO at least 27
times; no answer anywhere in these runs changes direction (a NO where the ordinary solver says
YES, or a YES where it says NO); and the checks against 50-digit arithmetic (test_rigor.py,
test_airtight.py) report no failure.

The scans are those of evidence.py, drawn again from the same seeds. Tolerance 10 um.

K1  the 30 scans of run C with one coordinate of one spot moved by 30 um.        Expect NO.
K2  the same 30 scans unmoved.              Expect YES, replayed exactly, truth inside the boxes.
K3  the first 12 scans of run C at two tolerances taken from the stored run: 0.0002 um below the
    largest tolerance with a stored NO, and 0.05 percent above the best error found.
    Expect NO and YES.
K4  the first 40 scans of run A (seed 20261130, speeds unrestricted).  Expect the answer of the
    ordinary solver (YES or OUT).

    python -B evidence_airtight.py [K1|K2|K3|K4|all]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
try:                                                   # below normal priority on Windows
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass
import json
from pathlib import Path
import sys
import time

import numpy as np

import airtight
import certified
import chart
from evidence import CLS, EPS, contains_truth, exact_replay
from explore1 import draw

HERE = Path(__file__).resolve().parent


def both(t, data, eps):
    start = time.perf_counter()
    plain = certified.decide(t, data, eps)
    mid = time.perf_counter()
    tight = airtight.decide(t, data, eps)
    return plain, tight, round(mid - start, 2), round(time.perf_counter() - mid, 2)


def um(value):
    return None if value is None else round(1000 * value, 4)


def scans_c(count):
    rng = np.random.default_rng(20261132)
    out = []
    for i in range(count):
        t, data, th = draw(rng, 2.6, 5)
        row_i, col = int(rng.integers(len(t))), int(rng.integers(2))
        moved = data.copy()
        moved[row_i, col] += 0.030
        out.append((t, data, moved, th))
    return out


def run_k1():
    rows = []
    for i, (t, data, moved, th) in enumerate(scans_c(30)):
        plain, tight, s0, s1 = both(t, moved, EPS)
        row = dict(run="K1", index=i, ordinary=plain["status"], airtight=tight["status"], ordinary_seconds=s0,
                   airtight_seconds=s1, ordinary_lps=plain["lps"], airtight_lps=tight["lps"])
        rows.append(row)
        print("K1", i, row, flush=True)
    return rows


def run_k2():
    rows = []
    for i, (t, data, moved, th) in enumerate(scans_c(30)):
        clock = certified.Clock(t)
        truth = chart.from_native(th, clock.half)
        plain, tight, s0, s1 = both(t, data, EPS)
        row = dict(run="K2", index=i, ordinary=plain["status"], airtight=tight["status"], ordinary_seconds=s0,
                   airtight_seconds=s1, ordinary_bracket_um=[um(plain.get("error_lower")), um(plain.get("error_upper"))],
                   airtight_bracket_um=[um(tight.get("error_lower")), um(tight.get("error_upper"))],
                   enclosed_error_um=um(tight.get("error_upper_enclosed")),
                   truth_in_boxes=contains_truth(tight, truth),
                   exact_replay=exact_replay(t, data, tight) if tight["status"] == "YES" else None)
        rows.append(row)
        print("K2", i, row, flush=True)
    return rows


def run_k3():
    stored = json.loads((HERE / "evidence_results.json").read_text(encoding="utf-8"))["C"]
    rows = []
    for i, (t, data, moved, th) in enumerate(scans_c(12)):
        low_eps = (stored[i]["certified_no_up_to_um"] - 0.0002) / 1000
        high_eps = stored[i]["best_found_um"] * 1.0005 / 1000
        plain_lo, tight_lo, _, s_lo = both(t, data, low_eps)
        plain_hi, tight_hi, _, s_hi = both(t, data, high_eps)
        row = dict(run="K3", index=i, low_tolerance_um=round(1000 * low_eps, 4), ordinary_low=plain_lo["status"],
                   airtight_low=tight_lo["status"], high_tolerance_um=round(1000 * high_eps, 4),
                   ordinary_high=plain_hi["status"], airtight_high=tight_hi["status"],
                   exact_replay_high=exact_replay_at(t, data, tight_hi, high_eps) if tight_hi["status"] == "YES" else None,
                   airtight_seconds=[s_lo, s_hi])
        rows.append(row)
        print("K3", i, row, flush=True)
    return rows


def exact_replay_at(t, data, rep, eps):
    """Exact replay at a tolerance that is not 10 um: the largest error of the exact model on the
    1 um data, as a fraction, compared with the tolerance."""
    from fractions import Fraction
    import exact
    times = [Fraction(float(x)) for x in t]
    pairs = [(Fraction(int(round(1000 * x)), 1000), Fraction(int(round(1000 * y)), 1000)) for x, y in data]
    return exact.replay(times, pairs, Fraction(float(eps)), rep["native"], rep["tc"])


def run_k4():
    rng = np.random.default_rng(20261130)
    rows = []
    for i in range(40):
        t, data, th = draw(rng, None, 5)
        clock = certified.Clock(t)
        truth = chart.from_native(th, clock.half)
        plain, tight, s0, s1 = both(t, data, EPS)
        row = dict(run="K4", index=i, ordinary=plain["status"], airtight=tight["status"], ordinary_seconds=s0,
                   airtight_seconds=s1, truth_in_boxes=contains_truth(tight, truth),
                   exact_replay=exact_replay(t, data, tight) if tight["status"] == "YES" else None)
        rows.append(row)
        print("K4", i, row, flush=True)
    return rows


def flips(a, b):
    return (a == "NO" and b == "YES") or (a == "YES" and b == "NO")


def summary(results):
    k1, k2, k3, k4 = (results.get(k, []) for k in ("K1", "K2", "K3", "K4"))
    changed = 0
    if k1:
        changed += sum(flips(r["ordinary"], r["airtight"]) for r in k1)
        print("K1 moved spot: airtight", {s: sum(r["airtight"] == s for r in k1) for s in ("NO", "YES", "UNDECIDED", "OUT")},
              "| ordinary NO:", sum(r["ordinary"] == "NO" for r in k1),
              "| seconds airtight: median %.1f max %.1f" % (float(np.median([r["airtight_seconds"] for r in k1])), max(r["airtight_seconds"] for r in k1)),
              "| ordinary: median %.1f" % float(np.median([r["ordinary_seconds"] for r in k1])))
    if k2:
        changed += sum(flips(r["ordinary"], r["airtight"]) for r in k2)
        yes = [r for r in k2 if r["airtight"] == "YES"]
        print("K2 unmoved: airtight", {s: sum(r["airtight"] == s for r in k2) for s in ("NO", "YES", "UNDECIDED", "OUT")},
              "| replayed exactly:", sum(bool(r["exact_replay"]) for r in yes), "of", len(yes),
              "| truth outside claimed boxes:", sum(r["truth_in_boxes"] is False for r in k2),
              "| seconds airtight: median %.1f max %.1f" % (float(np.median([r["airtight_seconds"] for r in k2])), max(r["airtight_seconds"] for r in k2)))
    if k3:
        changed += sum(flips(r["ordinary_low"], r["airtight_low"]) + flips(r["ordinary_high"], r["airtight_high"]) for r in k3)
        print("K3 just below the best error: airtight NO", sum(r["airtight_low"] == "NO" for r in k3), "of", len(k3),
              "(ordinary NO %d)" % sum(r["ordinary_low"] == "NO" for r in k3),
              "| just above: airtight YES", sum(r["airtight_high"] == "YES" for r in k3), "of", len(k3),
              "(ordinary YES %d)" % sum(r["ordinary_high"] == "YES" for r in k3),
              "| replayed exactly:", sum(bool(r["exact_replay_high"]) for r in k3))
    if k4:
        changed += sum(flips(r["ordinary"], r["airtight"]) for r in k4)
        print("K4 unrestricted speeds: same answer as the ordinary solver on", sum(r["ordinary"] == r["airtight"] for r in k4), "of", len(k4),
              "| airtight", {s: sum(r["airtight"] == s for r in k4) for s in ("NO", "YES", "UNDECIDED", "OUT")},
              "| truth outside claimed boxes:", sum(r["truth_in_boxes"] is False for r in k4),
              "| replayed exactly:", sum(bool(r["exact_replay"]) for r in k4), "of", sum(r["airtight"] == "YES" for r in k4))
    print("answers that changed direction:", changed)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = HERE / "evidence_airtight_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for tag, run in (("K1", run_k1), ("K2", run_k2), ("K3", run_k3), ("K4", run_k4)):
        if which in (tag, "all"):
            results[tag] = run()
            out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    summary(results)
    print("DONE", flush=True)
