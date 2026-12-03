"""The two-wedge scans of the November 24 batch with joint.decide and the class certified.PAIR.

Tier 1   realistic_yes_2026_11_18/study.prospective_cases, seeds 20261124 .. 20261133
Tier 2b  realistic_batch_2026_11_24/fresh_batch.stock_scans, seeds 20261324 .. 20261333
Only the two-wedge scans are used (thirty per tier). The solver sees the timestamps, the spots and
the 10 um tolerance. A YES is replayed by the exact stock verifier with the pair profile.

    python -B run_nov24_pairs.py [tier1|tier2b|both]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
import time

import numpy as np

from run_nov24_scans import HERE, parse
import certified
import exact
import joint


def scans(which):
    import fresh_batch
    import study
    if which in ("tier1", "both"):
        for seed in fresh_batch.TIER1_SEEDS:
            for name, case in study.prospective_cases(seed).items():
                if name.startswith("pair"):
                    record, _ = study.workpiece(case, study.chart(case))
                    yield "tier1", seed, name, record
    if which in ("tier2b", "both"):
        for seed in fresh_batch.TIER2B_SEEDS:
            for name, profile, desc, record in fresh_batch.stock_scans(seed):
                if profile == "pair" and record is not None:
                    yield "tier2b", seed, name, record


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    rows = []
    for tier, seed, name, record in scans(which):
        times, pairs, eps = parse(record)
        t = np.array([float(v) for v in times])
        data = np.array([[float(x), float(y)] for x, y in pairs])
        start = time.perf_counter()
        rep = joint.decide(t, data, float(eps), certified.PAIR)
        solve_s = time.perf_counter() - start
        replayed = None
        if rep["status"] == "YES":
            replayed = exact.replay(times, pairs, eps, rep["native"], rep["tc"], profile="pair")
        row = dict(tier=tier, seed=seed, name=name, spots=len(times), status=rep["status"], lps=rep["lps"],
                   error_upper_um=None if rep.get("error_upper") is None else round(1000 * rep["error_upper"], 4),
                   exact_replay=replayed, seconds=round(solve_s, 2), reason=rep.get("reason"),
                   attempts=[list(a) for a in rep.get("attempts", [])])
        rows.append(row)
        print(tier, seed, name, row["status"], "exact replay:", replayed, "%.1fs" % solve_s, row["reason"] or "", flush=True)
        (HERE / f"nov24_pairs_{which}.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for tier in ("tier1", "tier2b"):
        part = [r for r in rows if r["tier"] == tier]
        if part:
            yes = [r for r in part if r["status"] == "YES" and r["exact_replay"]]
            print(tier, ":", len(part), "two-wedge scans;", len(yes), "YES and exactly replayed;",
                  {s: sum(r["status"] == s for r in part) for s in ("NO", "UNDECIDED", "OUT")},
                  "| seconds: median %.1f max %.1f" % (float(np.median([r["seconds"] for r in part])), max(r["seconds"] for r in part)))
