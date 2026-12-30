"""Certified decision on the three-wedge scans of the November 24 batch (same generators, same seeds).

Tier 1   realistic_yes_2026_11_18/study.prospective_cases, seeds 20261124 .. 20261133
Tier 2b  realistic_batch_2026_11_24/fresh_batch.stock_scans, seeds 20261324 .. 20261333
Only the three-wedge scans are used (thirty per tier). The solver sees the timestamps, the spots
and the 10 um tolerance. A YES is replayed by the exact stock verifier on the exact rationals.

    python -B run_nov24_scans.py [tier1|tier2b|both]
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

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
sys.path[:0] = [str(FULL18 / "realistic_batch_2026_11_24"), str(FULL18 / "realistic_yes_2026_11_18")]
import certified                                             # noqa: E402
import exact                                                 # noqa: E402


def scans(which):
    import fresh_batch
    import study
    if which in ("tier1", "both"):
        for seed in fresh_batch.TIER1_SEEDS:
            for name, case in study.prospective_cases(seed).items():
                if name.startswith("triple"):
                    record, _ = study.workpiece(case, study.chart(case))
                    yield "tier1", seed, name, record
    if which in ("tier2b", "both"):
        for seed in fresh_batch.TIER2B_SEEDS:
            for name, profile, desc, record in fresh_batch.stock_scans(seed):
                if profile == "triple" and record is not None:
                    yield "tier2b", seed, name, record


def parse(record):
    if "timestamps" in record:
        times = [Fraction(v) for v in record["timestamps"]]
        pairs = [(Fraction(x), Fraction(y)) for x, y in record["observations"]]
        eps = Fraction(record["epsilon"])
    else:
        times = [Fraction(s["time_exact"]) for s in record["samples"]]
        pairs = [(Fraction(s["x"]), Fraction(s["y"])) for s in record["samples"]]
        eps = Fraction(record.get("observation_error_per_coordinate_exact", record.get("epsilon")))
    order = sorted(range(len(times)), key=lambda i: times[i])
    return [times[i] for i in order], [pairs[i] for i in order], eps


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    rows = []
    for tier, seed, name, record in scans(which):
        times, pairs, eps = parse(record)
        t = np.array([float(v) for v in times])
        data = np.array([[float(x), float(y)] for x, y in pairs])
        start = time.perf_counter()
        rep = certified.decide(t, data, float(eps))
        solve_s = time.perf_counter() - start
        replayed = None
        if rep["status"] == "YES":
            replayed = exact.replay(times, pairs, eps, rep["native"], rep["tc"])
        row = dict(tier=tier, seed=seed, name=name, spots=len(times), status=rep["status"],
                   separation_turns=round(float(rep["separation_turns"]), 3), lps=rep["lps"], cells=rep["cells"],
                   error_lower_um=None if rep.get("error_lower") is None else round(1000 * rep["error_lower"], 4),
                   error_upper_um=None if rep.get("error_upper") is None else round(1000 * rep["error_upper"], 4),
                   exact_replay=replayed, seconds=round(solve_s, 2), reason=rep.get("reason"))
        rows.append(row)
        print(tier, seed, name, row["status"], "sep %.2f turns" % row["separation_turns"],
              "best error in [%s, %s] um" % (row["error_lower_um"], row["error_upper_um"]),
              "exact replay:", replayed, "%.1fs" % solve_s, flush=True)
        (HERE / f"nov24_scans_{which}.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for tier in ("tier1", "tier2b"):
        part = [r for r in rows if r["tier"] == tier]
        if part:
            yes = [r for r in part if r["status"] == "YES" and r["exact_replay"]]
            out = [r for r in part if r["status"] == "OUT"]
            print(tier, ":", len(part), "scans;", len(yes), "YES and exactly replayed;", len(out), "outside the scope;",
                  len(part) - len(yes) - len(out), "other")
