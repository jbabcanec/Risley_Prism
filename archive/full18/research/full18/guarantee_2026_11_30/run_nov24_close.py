"""The three-wedge scans of the November 24 batch again, now with joint.decide (close speeds).

Same generators and seeds as run_nov24_scans.py. A YES is replayed by the exact stock verifier.

    python -B run_nov24_close.py [tier1|tier2b|both]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
import time

import numpy as np

from run_nov24_scans import HERE, parse, scans
import exact
import joint

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    rows = []
    for tier, seed, name, record in scans(which):
        times, pairs, eps = parse(record)
        t = np.array([float(v) for v in times])
        data = np.array([[float(x), float(y)] for x, y in pairs])
        start = time.perf_counter()
        rep = joint.decide(t, data, float(eps))
        solve_s = time.perf_counter() - start
        replayed = None
        if rep["status"] == "YES":
            replayed = exact.replay(times, pairs, eps, rep["native"], rep["tc"])
        row = dict(tier=tier, seed=seed, name=name, spots=len(times), status=rep["status"], stage=rep["stage"],
                   separation_turns=round(float(rep["separation_turns"]), 3), lps=rep["lps"], cells=rep["cells"],
                   error_upper_um=None if rep.get("error_upper") is None else round(1000 * rep["error_upper"], 4),
                   exact_replay=replayed, seconds=round(solve_s, 2), reason=rep.get("reason"))
        rows.append(row)
        print(tier, seed, name, row["status"], row["stage"], "sep %.2f turns" % row["separation_turns"],
              "exact replay:", replayed, "%.1fs" % solve_s, row["reason"] or "", flush=True)
        (HERE / f"nov24_scans_close_{which}.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for tier in ("tier1", "tier2b"):
        part = [r for r in rows if r["tier"] == tier]
        if part:
            yes = [r for r in part if r["status"] == "YES" and r["exact_replay"]]
            print(tier, ":", len(part), "scans;", len(yes), "YES and exactly replayed;",
                  {s: sum(r["status"] == s for r in part) for s in ("NO", "UNDECIDED", "OUT")})
