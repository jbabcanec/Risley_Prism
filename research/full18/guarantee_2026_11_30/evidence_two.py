"""Evidence runs for two-wedge scans. Rules and seeds were fixed here before running.
Every draw is kept.

In the stock model a two-wedge scan has the same three elements as a three-wedge scan, with one
of them flat (any one of the three), and the slow motor profile: speeds up to 5/72 Hz. The clock
is the pair clock of the November 24 batch: 145 to 200 spots, one every 0.75 s, timing jitter up
to 20 ms. Bench ranges as before, tolerance 10 um. The solver is joint.decide with the class
certified.PAIR; it gets the times, the spots and the tolerance, nothing else (not which element
is flat).

Target of the sprint (November 30, 2026, fourth of the day): two-wedge scans get a proven answer.
Criterion, fixed before the runs: no wrong answer, and at least 95 percent of run Q answered YES
and replayed exactly by the stock verifier with the pair profile.

Q   200 scans, both speeds uniform over the motor range, error up to 5 um. Seed 20261210.
R   60 scans as Q with error up to 9 um (0.5 um to spare after rounding). Seed 20261211.
S   40 scans as Q with one coordinate of one spot moved by 30 um. Seed 20261212. Expected: NO,
    or no claim.

    python -B evidence_two.py [Q|R|S|all]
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
import joint
import model

HERE = Path(__file__).resolve().parent
EPS = 0.010
CLS = certified.PAIR
CAP = 5 / 72


def draw_pair(rng, noise=5):
    n = int(rng.integers(145, 201))
    t = rng.uniform(0.001, 0.749) + 0.75 * np.arange(n) + np.r_[0, rng.integers(-20000, 20001, n - 1) * 1e-6]
    active = [(0, 1), (0, 2), (1, 2)][int(rng.integers(3))]
    f, p, r = np.zeros(3), np.zeros(3), np.zeros(3)
    for k in active:
        f[k] = rng.uniform(-CAP, CAP) * 0.999
        p[k] = rng.uniform(-np.pi, np.pi)
        r[k] = rng.uniform(certified.R_LO, certified.R_HI)
    th = np.r_[f, p, r, rng.uniform(-CLS["t_max"], CLS["t_max"], 2), rng.uniform(-CLS["b_max"], CLS["b_max"], 2),
               rng.uniform(CLS["g_lo"], CLS["g_hi"]), rng.uniform(CLS["d_lo"], CLS["d_hi"])]
    tc = 0.5 * (t[0] + t[-1])
    trace = model.trace(th, t, tc)
    data = (np.round(trace * 1000) + rng.integers(-noise, noise + 1, trace.shape)) / 1000
    lines = np.r_[0.0, f[list(active)]]
    gap = float((abs(lines[:, None] - lines[None, :])[np.triu_indices(3, 1)] * (t[-1] - t[0])).min())
    return t, data, th, gap


def replay(t, data, rep):
    times = [Fraction(float(x)) for x in t]
    pairs = [(Fraction(int(round(1000 * x)), 1000), Fraction(int(round(1000 * y)), 1000)) for x, y in data]
    return exact.replay(times, pairs, Fraction(1, 100), rep["native"], rep["tc"], profile="pair")


def one(tag, i, t, data, th, gap, moved=False):
    clock = certified.Clock(t)
    truth = chart.from_native(th, clock.half)
    start = time.perf_counter()
    rep = joint.decide(t, data, EPS, CLS)
    seconds = time.perf_counter() - start
    inside = None
    if "regions" in rep and not moved:
        inside = any(bool(np.all((truth >= r.lo - 1e-12) & (truth <= r.hi + 1e-12))) for r in rep["regions"])
    row = dict(run=tag, index=i, gap_turns=round(gap, 3), status=rep["status"], lps=rep["lps"], seconds=round(seconds, 2),
               error_upper_um=None if rep.get("error_upper") is None else round(1000 * rep["error_upper"], 4),
               unbounded=rep.get("unbounded_assignments", 0), truth_in_boxes=inside,
               exact_replay=replay(t, data, rep) if rep["status"] == "YES" else None, reason=rep.get("reason"),
               attempts=[list(a) for a in rep.get("attempts", [])])
    if not moved:
        row["truth_error_um"] = round(1000 * certified.worst(truth, clock.tau, data), 4)
    print(tag, i, row["status"], "gap %.3f" % gap, "truth in boxes:", inside, "replay:", row["exact_replay"],
          "%.1fs" % seconds, row["reason"] or "", flush=True)
    return row


def tally(rows):
    return {s: sum(r["status"] == s for r in rows) for s in ("YES", "NO", "UNDECIDED", "OUT")}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = HERE / "evidence_two_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for tag, count, seed, noise in (("Q", 200, 20261210, 5), ("R", 60, 20261211, 9)):
        if which in (tag, "all"):
            rng = np.random.default_rng(seed)
            results[tag] = [one(tag, i, *draw_pair(rng, noise)) for i in range(count)]
            out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if which in ("S", "all"):
        rng = np.random.default_rng(20261212)
        rows = []
        for i in range(40):
            t, data, th, gap = draw_pair(rng, 5)
            data = data.copy()
            data[int(rng.integers(len(t))), int(rng.integers(2))] += 0.030
            rows.append(one("S", i, t, data, th, gap, moved=True))
        results["S"] = rows
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    for tag in ("Q", "R"):
        rows = results.get(tag, [])
        if rows:
            yes = [r for r in rows if r["status"] == "YES"]
            print(tag, len(rows), "scans:", tally(rows), "| YES exactly replayed:", sum(bool(r["exact_replay"]) for r in yes),
                  "| truth outside claimed boxes:", sum(r["truth_in_boxes"] is False and not r["unbounded"] for r in rows),
                  "| seconds per YES: median %.1f max %.1f" % (float(np.median([r["seconds"] for r in yes])),
                                                             max(r["seconds"] for r in yes)) if yes else "")
            for lo, hi in ((0, 0.1), (0.1, 0.25), (0.25, 1.0), (1.0, 99)):
                part = [r for r in rows if lo <= r["gap_turns"] < hi]
                if part:
                    print("   gap %.2f to %.2f turns:" % (lo, hi), len(part), tally(part))
    rows = results.get("S", [])
    if rows:
        print("S", len(rows), "moved-spot scans:", tally(rows), "| a YES that fails the replay:",
              sum(r["status"] == "YES" and not r["exact_replay"] for r in rows))
        for lo, hi in ((0, 0.25), (0.25, 1.0), (1.0, 99)):
            part = [r for r in rows if lo <= r["gap_turns"] < hi]
            if part:
                print("   gap %.2f to %.2f turns:" % (lo, hi), len(part), tally(part))
