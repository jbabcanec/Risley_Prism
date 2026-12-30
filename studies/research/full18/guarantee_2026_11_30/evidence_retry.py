"""Second pass over the scans that evidence_close.py left without an answer.

After runs A2, D and F a retry rule was added to joint.decide: when the answer is OUT, the boxes
are formed again from the same cells with another block size. The rule runs only after an OUT, so
answered scans keep their answers; this script checks that on a sample and reruns every scan
that was OUT (same seeds, same draws). The rule was written after seeing which scans were OUT,
so these numbers are not a blind test; run G is.

G   100 new scans drawn as in run D. Seed 20261205, fixed before running.

    python -B evidence_retry.py [pass2|G|all]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys

import numpy as np

import certified
import evidence_close
import joint
from evidence_close import EPS, HERE, draw_close, one, run_d, summary
from explore1 import draw

evidence_close.RETRY = True


def streams():
    """Every scan of runs A2, D and F, in the order drawn."""
    rng = np.random.default_rng(20261130)
    for i in range(200):
        t, data, th = draw(rng, None, 5)
        span = t[-1] - t[0]
        lines = np.r_[0.0, th[:3]]
        gap = float((abs(lines[:, None] - lines[None, :])[np.triu_indices(4, 1)] * span).min())
        yield "A2", i, t, data, th, dict(gap_turns=round(gap, 3))
    for tag, seed, count, noise in (("D", 20261201, 150, 5), ("F", 20261203, 60, 9)):
        rng = np.random.default_rng(seed)
        for i in range(count):
            t, data, th, gap, kind = draw_close(rng, noise)
            yield tag, i, t, data, th, dict(gap_turns=round(gap, 3), kind=kind)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    first = json.loads((HERE / "evidence_close_results.json").read_text(encoding="utf-8"))
    out = HERE / "evidence_retry_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if which in ("pass2", "all"):
        rows, same, checked = [], 0, 0
        for tag, i, t, data, th, extra in streams():
            old = first[tag][i]
            assert old["gap_turns"] == extra["gap_turns"], "the draws do not match the first pass"
            if old["status"] == "OUT":
                row = one(tag, i, t, data, th, extra)
                row["first_pass"] = "OUT"
                rows.append(row)
            elif i % 25 == 7:                          # sample of answered scans: must be unchanged
                row = one(tag, i, t, data, th, extra)
                checked += 1
                same += (row["status"], row["lps"], row["error_upper_um"]) == (old["status"], old["lps"], old["error_upper_um"])
        results["pass2"] = rows
        results["unchanged_sample"] = dict(checked=checked, identical=same)
        # the moved-spot scans of run E that were left without NO
        moved = []
        rng = np.random.default_rng(20261202)
        for old in first.get("E", []):
            t, data, th, gap, kind = draw_close(rng)
            row_i, col = int(rng.integers(len(t))), int(rng.integers(2))
            assert (row_i, col) == (old["moved_row"], old["moved_col"]), "the draws do not match run E"
            if old["moved_spot"] != "NO":
                data = data.copy()
                data[row_i, col] += 0.030
                rep = joint.decide(t, data, EPS, retry=True, split=False)
                moved.append(dict(index=old["index"], gap_turns=old["gap_turns"], kind=kind, first_pass=old["moved_spot"],
                                  status=rep["status"], lps=rep["lps"], reason=rep.get("reason")))
                print("E moved spot", old["index"], "gap %.3f" % old["gap_turns"], kind, old["moved_spot"], "->", rep["status"], flush=True)
        results["E_moved_pass2"] = moved
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if which in ("G", "all"):
        results["G"] = run_d("G", 100, 20261205, 5)
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    rows = results.get("pass2", [])
    if rows:
        print("second pass over", len(rows), "scans that were OUT:", {s: sum(r["status"] == s for r in rows)
                                                                      for s in ("YES", "NO", "UNDECIDED", "OUT")},
              "| YES exactly replayed:", sum(bool(r["exact_replay"]) for r in rows if r["status"] == "YES"),
              "| answered scans rechecked:", results["unchanged_sample"])
        for r in rows:
            print("   ", r["run"], r["index"], "gap %.3f" % r["gap_turns"], r.get("kind", ""), "->", r["status"], "%.1fs" % r["seconds"])
    moved = results.get("E_moved_pass2", [])
    if moved:
        print("second pass over", len(moved), "moved-spot scans of run E without NO:",
              {s: sum(r["status"] == s for r in moved) for s in ("NO", "YES", "UNDECIDED", "OUT")})
    if results.get("G"):
        summary({"D": results["G"]})
