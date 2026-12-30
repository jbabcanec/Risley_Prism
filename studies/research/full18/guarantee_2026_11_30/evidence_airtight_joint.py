"""Evidence for airtight mode of the close-speed and two-wedge stages (airtight_joint.py).
Rules and seeds were fixed here before running. Every draw is kept.

Target of the sprint (November 30, 2026, night): a NO from the close-speed stage (three wedges)
and from the two-wedge class, pair boxes excepted, rests in airtight mode only on correctly
rounded basic operations.

One test: the same scan goes to the ordinary solver (joint.decide) and to the airtight one
(airtight_joint.decide). The scans are those of earlier runs, drawn again from the same seeds.

J1  the 40 two-wedge scans of run S (seed 20261212): one coordinate of one spot moved by 30 um.
J2  the first 40 two-wedge scans of run Q (seed 20261210): scans that have a fit.
J3  the 40 three-wedge scans of run E (seed 20261202), one gap forced between 0 and 2.2 turns,
    one coordinate of one spot moved by 30 um. Ordinary solver as in run E (no retry, no pair
    boxes); airtight solver without retry.
J4  the first 30 three-wedge scans of run D (seed 20261201): such scans with a fit.
The four measured scans are run in airtight mode by real_scans/run_real.py.

Criterion, fixed before the runs:
    J1  airtight NO in at least 34 of the scans in which the ordinary solver proves NO
    J3  airtight NO in at least 30 of the scans in which the ordinary solver proves NO
    J2, J4  airtight YES in at least nine of ten scans in which the ordinary solver says YES
    all runs  no answer that changes direction (YES in one mode and NO in the other), every
              airtight YES passes the interval replay (it is part of the answer) and the exact
              stock verifier
Airtight mode has no pair boxes. A scan that the ordinary solver answers only with pair boxes is
expected to be OUT in airtight mode, and is counted.

    python -B evidence_airtight_joint.py [J1|J2|J3|J4|all]

Single thread, below normal priority.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass
import json
from pathlib import Path
import sys
import time

import numpy as np

import airtight_joint
import certified
import joint
from evidence import exact_replay
from evidence_close import draw_close
from evidence_two import draw_pair, replay as pair_replay

HERE = Path(__file__).resolve().parent
EPS = 0.010


def both(tag, i, t, data, cls, ordinary, airtight, stock):
    start = time.perf_counter()
    ref = ordinary(t, data)
    mid = time.perf_counter()
    air = airtight(t, data)
    end = time.perf_counter()
    pairs = any(a[0] == "pairs" for a in ref.get("attempts", []) or [])
    row = dict(run=tag, index=i, spots=int(len(t)), ordinary=ref["status"], airtight=air["status"],
               ordinary_seconds=round(mid - start, 2), airtight_seconds=round(end - mid, 2),
               ordinary_lps=int(ref.get("lps", 0)), airtight_lps=int(air.get("lps", 0)),
               ordinary_used_pair_boxes=bool(pairs), airtight_reason=air.get("reason"),
               interval_replay=bool(air["replay"]["ok"]) if air["status"] == "YES" else None,
               stock_replay=bool(stock(t, data, air)) if (air["status"] == "YES" and stock is not None) else None,
               flip={ref["status"], air["status"]} == {"YES", "NO"})
    print(tag, i, "ordinary %-9s %5.1fs | airtight %-9s %6.1fs" % (ref["status"], mid - start, air["status"], end - mid),
          "| replays:", row["interval_replay"], row["stock_replay"], "| pair boxes" if pairs else "", row["airtight_reason"] or "", flush=True)
    return row


def summary(tag, rows):
    count = lambda a, b: sum(r["ordinary"] == a and r["airtight"] == b for r in rows)
    states = ("YES", "NO", "UNDECIDED", "OUT")
    print("%s: %d scans. ordinary/airtight:" % (tag, len(rows)),
          ", ".join("%s/%s %d" % (a, b, count(a, b)) for a in states for b in states if count(a, b)),
          "| flips %d | airtight YES failing a replay %d | seconds: ordinary median %.1f, airtight median %.1f, slowest %.1f"
          % (sum(r["flip"] for r in rows), sum(r["airtight"] == "YES" and not (r["interval_replay"] and r["stock_replay"] is not False) for r in rows),
             float(np.median([r["ordinary_seconds"] for r in rows])), float(np.median([r["airtight_seconds"] for r in rows])),
             max(r["airtight_seconds"] for r in rows)), flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = HERE / "evidence_airtight_joint_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}

    def save():
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    pair = certified.PAIR
    if which in ("J1", "all"):
        rng = np.random.default_rng(20261212)
        rows = []
        for i in range(40):
            t, data, th, gap = draw_pair(rng, 5)
            data = data.copy()
            data[int(rng.integers(len(t))), int(rng.integers(2))] += 0.030
            rows.append(dict(both("J1", i, t, data, pair, lambda a, b: joint.decide(a, b, EPS, pair),
                                  lambda a, b: airtight_joint.decide(a, b, EPS, pair), pair_replay), gap_turns=round(gap, 3)))
        results["J1"] = rows
        save()
    if which in ("J2", "all"):
        rng = np.random.default_rng(20261210)
        rows = []
        for i in range(40):
            t, data, th, gap = draw_pair(rng, 5)
            rows.append(dict(both("J2", i, t, data, pair, lambda a, b: joint.decide(a, b, EPS, pair),
                                  lambda a, b: airtight_joint.decide(a, b, EPS, pair), pair_replay), gap_turns=round(gap, 3)))
        results["J2"] = rows
        save()
    if which in ("J3", "all"):
        rng = np.random.default_rng(20261202)
        rows = []
        for i in range(40):
            t, data, th, gap, kind = draw_close(rng)
            data = data.copy()
            data[int(rng.integers(len(t))), int(rng.integers(2))] += 0.030
            rows.append(dict(both("J3", i, t, data, certified.BENCH, lambda a, b: joint.decide(a, b, EPS, retry=False, split=False),
                                  lambda a, b: airtight_joint.decide(a, b, EPS, retry=False), exact_replay),
                             gap_turns=round(gap, 3), kind=kind))
        results["J3"] = rows
        save()
    if which in ("J4", "all"):
        rng = np.random.default_rng(20261201)
        rows = []
        for i in range(30):
            t, data, th, gap, kind = draw_close(rng, 5)
            rows.append(dict(both("J4", i, t, data, certified.BENCH, lambda a, b: joint.decide(a, b, EPS, retry=False, split=False),
                                  lambda a, b: airtight_joint.decide(a, b, EPS, retry=False), exact_replay),
                             gap_turns=round(gap, 3), kind=kind))
        results["J4"] = rows
        save()
    for tag in ("J1", "J2", "J3", "J4"):
        if results.get(tag):
            summary(tag, results[tag])
    print("DONE", flush=True)
