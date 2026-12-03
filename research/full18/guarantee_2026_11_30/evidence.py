"""Evidence runs for the certified decision. Rules and seeds were fixed here before running.
Every draw is kept.

One test: draw a setting of the bench class, trace its spots with the exact model, round to 1 um
and add a bounded error to every coordinate. The solver gets the times, the spots and the tolerance,
nothing else.  Scans: 225 to 320 spots at 16 Hz with timing jitter up to 2.4 ms (the November 24
three-wedge clock).

A  200 scans, each rotor speed uniform in +-2 Hz with no restriction, error up to 5 um, tolerance
   10 um.  Seed 20261130.  Expect YES or OUT, never NO (a fit exists by construction).
B  100 scans whose speeds (and zero) are at least 2.6 turns apart over the record, error up to 9 um,
   tolerance 10 um.  Seed 20261131.  Expect YES.
C  30 scans as in B with error up to 5 um.  Seed 20261132.  For each:
   C1  one coordinate of one spot moved by 30 um, tolerance 10 um.           Expect NO.
   C2  the best error any setting reaches is searched by repeated polishing (e_up), then the
       tolerance is bisected for the largest value with a certified NO (e_no).
       A NO at a tolerance >= e_up is a soundness failure.  e_up - e_no is the width of the bracket.

Checks on every run: the generating setting must lie inside the boxes the solver claims contain
all fits; every YES is replayed by the exact stock verifier.

    python -B evidence.py [A|B|C|all]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

import numpy as np

import certified
import chart
import exact
from explore1 import draw

HERE = Path(__file__).resolve().parent
EPS = 0.010
CLS = certified.BENCH


def exact_replay(t, data, rep):
    times = [Fraction(float(x)) for x in t]
    pairs = [(Fraction(int(round(1000 * x)), 1000), Fraction(int(round(1000 * y)), 1000)) for x, y in data]
    return exact.replay(times, pairs, Fraction(1, 100), rep["native"], rep["tc"])


def contains_truth(rep, truth):
    if "regions" not in rep:
        return None
    return any(bool(np.all((truth >= r.lo - 1e-12) & (truth <= r.hi + 1e-12))) for r in rep["regions"])


def run_plain(tag, count, seed, sep, noise):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        t, data, th = draw(rng, sep, noise)
        clock = certified.Clock(t)
        truth = chart.from_native(th, clock.half)
        start = time.perf_counter()
        rep = certified.decide(t, data, EPS)
        seconds = time.perf_counter() - start
        row = dict(run=tag, index=i, status=rep["status"], separation_turns=round(float(rep["separation_turns"]), 3),
                   lps=rep["lps"], cells=rep["cells"], seconds=round(seconds, 2),
                   truth_error_um=round(1000 * certified.worst(truth, clock.tau, data), 4),
                   error_lower_um=None if rep.get("error_lower") is None else round(1000 * rep["error_lower"], 4),
                   error_upper_um=None if rep.get("error_upper") is None else round(1000 * rep["error_upper"], 4),
                   unbounded=rep.get("unbounded_assignments", 0), truth_in_boxes=contains_truth(rep, truth),
                   exact_replay=exact_replay(t, data, rep) if rep["status"] == "YES" else None)
        rows.append(row)
        print(tag, i, row["status"], "sep %.2f" % row["separation_turns"], "bracket", row["error_lower_um"], row["error_upper_um"],
              "truth in boxes:", row["truth_in_boxes"], "replay:", row["exact_replay"], "%.1fs" % seconds, flush=True)
    return rows


def best_found(t, data, start, region, clock):
    tau = clock.tau
    x, err = start, certified.worst(start, tau, data)
    width = region.half.copy()
    for _ in range(40):
        local = certified.Region(np.maximum(region.lo, x - width), np.minimum(region.hi, x + width))
        _, cand, _ = certified.lower_bound(local, tau, data, CLS, inner=True)
        if cand is not None and certified.in_class(cand, CLS, clock.half, clock.tc):
            new = certified.worst(cand, tau, data)
            if new < err - 1e-10:
                x, err = cand, new
                continue
        width = width / 2
        if width.max() < 1e-12:
            break
    return err


def run_no(count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        t, data, th = draw(rng, 2.6, 5)
        clock = certified.Clock(t)
        base = certified.decide(t, data, EPS)
        moved = data.copy()
        row_i, col = int(rng.integers(len(t))), int(rng.integers(2))
        moved[row_i, col] += 0.030
        start = time.perf_counter()
        one = certified.decide(t, moved, EPS)
        one_s = time.perf_counter() - start
        row = dict(run="C", index=i, plain=base["status"], moved_spot=one["status"], moved_spot_seconds=round(one_s, 2),
                   moved_spot_lps=one["lps"])
        if base["status"] == "YES":
            e_up = best_found(t, data, base["chart"], base["regions"][0], clock)
            above = certified.decide(t, data, e_up * 1.0005)["status"]
            lo, hi = 0.5 * e_up, e_up
            status_lo = certified.decide(t, data, lo)["status"]
            steps = 0
            while status_lo == "NO" and hi - lo > 1e-5 and steps < 14:
                mid = 0.5 * (lo + hi)
                if certified.decide(t, data, mid)["status"] == "NO":
                    lo = mid
                else:
                    hi = mid
                steps += 1
            row.update(best_found_um=round(1000 * e_up, 4), just_above=above, no_at_half=status_lo,
                       certified_no_up_to_um=round(1000 * lo, 4) if status_lo == "NO" else None,
                       soundness_failure=above == "NO")
        rows.append(row)
        print("C", i, row, flush=True)
    return rows


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = HERE / "evidence_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if which in ("A", "all"):
        results["A"] = run_plain("A", 200, 20261130, None, 5)
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if which in ("B", "all"):
        results["B"] = run_plain("B", 100, 20261131, 2.6, 9)
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if which in ("C", "all"):
        results["C"] = run_no(30, 20261132)
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    for tag in ("A", "B"):
        rows = results.get(tag, [])
        if rows:
            tally = {}
            for r in rows:
                tally[r["status"]] = tally.get(r["status"], 0) + 1
            yes = [r for r in rows if r["status"] == "YES"]
            print(tag, tally, "| YES exactly replayed:", sum(bool(r["exact_replay"]) for r in yes), "of", len(yes),
                  "| truth outside claimed boxes:", sum(r["truth_in_boxes"] is False and not r["unbounded"] for r in rows),
                  "| seconds per YES: median %.1f max %.1f" % (float(np.median([r["seconds"] for r in yes])), max(r["seconds"] for r in yes)))
    rows = results.get("C", [])
    if rows:
        widths = [r["best_found_um"] - r["certified_no_up_to_um"] for r in rows if r.get("certified_no_up_to_um") is not None]
        print("C moved spot:", {s: sum(r["moved_spot"] == s for r in rows) for s in ("NO", "YES", "UNDECIDED", "OUT")},
              "| soundness failures:", sum(bool(r.get("soundness_failure")) for r in rows),
              "| bracket width um: median %.3f max %.3f" % (float(np.median(widths)), max(widths)) if widths else "")
