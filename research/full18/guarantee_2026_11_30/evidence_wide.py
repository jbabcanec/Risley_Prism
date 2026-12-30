"""Evidence for the wide classes: the lengths and the source offset of the full stock family.
Rules and seeds were fixed here before running. Every draw is kept.

Target of the sprint (December 1, 2026): the solver decides scans from the class with gap 2 to 15 mm,
screen distance 50 to 200 mm and source offset up to 5 mm (certified.WIDE for three wedges,
certified.WIDE_PAIR for two), with the launch within 0.35 degrees as before.

One test: draw a setting of the wide class, trace its spots with the exact model at every
exposure time, round to 1 um and add an error of up to 5 um to every coordinate. The solver gets
the times, the spots, the tolerance 10 um and the class, nothing else.

W1  100 three-wedge scans, any speeds up to 2 turns per second (clock of run A: 225 to 320 spots
    at 16 Hz with jitter). Seed 20261301. Expect YES.
W2  40 three-wedge scans whose speeds and zero are at least 2.6 turns apart over the record, one
    coordinate of one spot moved by 30 um. Seed 20261302. Expect NO.
W3  60 two-wedge scans, any speeds within the motor limit (clock of run Q: 145 to 200 spots, one
    every 0.75 s). Seed 20261303. Expect YES.
W4  30 two-wedge scans, one coordinate of one spot moved by 30 um. Seed 20261304. Expect NO.
W5  the first 10 scans of each of W1 to W4 once more with the airtight solver.

Solver: joint.decide with effort 3 and at most 300 s per scan (airtight: effort 3, 900 s).

Criterion, fixed before the runs:
    W1  YES in at least 85 of 100, each replayed by the exact stock verifier
    W2  NO in at least 32 of 40
    W3  YES in at least 51 of 60, each replayed by the exact stock verifier
    W4  NO in at least 24 of 30
    W5  the airtight answer equals the ordinary one on at least 36 of 40
    all runs  nothing wrong: no YES that fails the exact replay or the interval replay, no NO for
              a scan of W1 or W3, no kept region that misses the setting a scan of W1 or W3 was
              made from, no answer that changes direction between the two solvers

    python -B evidence_wide.py [W1|W2|W3|W4|W5|all]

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
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

import numpy as np

import airtight
import airtight_joint
import certified
import chart
import exact
import joint
import model
from explore1 import draw

HERE = Path(__file__).resolve().parent
EPS = 0.010
WIDE, WIDE_PAIR = certified.WIDE, certified.WIDE_PAIR
BOX = dict(t=WIDE["t_max"], b=WIDE["b_max"], g=(WIDE["g_lo"], WIDE["g_hi"]), d=(WIDE["d_lo"], WIDE["d_hi"]))
CAP = WIDE_PAIR["f_cap"]


def draw_pair(rng, noise=5):
    """A two-wedge scan of the wide class on the clock of run Q."""
    n = int(rng.integers(145, 201))
    t = rng.uniform(0.001, 0.749) + 0.75 * np.arange(n) + np.r_[0, rng.integers(-20000, 20001, n - 1) * 1e-6]
    active = [(0, 1), (0, 2), (1, 2)][int(rng.integers(3))]
    f, p, r = np.zeros(3), np.zeros(3), np.zeros(3)
    for k in active:
        f[k] = rng.uniform(-CAP, CAP) * 0.999
        p[k] = rng.uniform(-np.pi, np.pi)
        r[k] = rng.uniform(certified.R_LO, certified.R_HI)
    th = np.r_[f, p, r, rng.uniform(-WIDE["t_max"], WIDE["t_max"], 2), rng.uniform(-WIDE["b_max"], WIDE["b_max"], 2),
               rng.uniform(WIDE["g_lo"], WIDE["g_hi"]), rng.uniform(WIDE["d_lo"], WIDE["d_hi"])]
    tc = 0.5 * (t[0] + t[-1])
    trace = model.trace(th, t, tc)
    data = (np.round(trace * 1000) + rng.integers(-noise, noise + 1, trace.shape)) / 1000
    return t, data, th


def stock_replay(t, data, rep, profile):
    times = [Fraction(float(x)) for x in t]
    pairs = [(Fraction(int(round(1000 * x)), 1000), Fraction(int(round(1000 * y)), 1000)) for x, y in data]
    return bool(exact.replay(times, pairs, Fraction(1, 100), rep["native"], rep["tc"], profile=profile))


def gap_turns(th, t):
    lines = np.r_[0.0, [f for f, r in zip(th[0:3], th[6:9]) if r != 0]]
    span = t[-1] - t[0]
    return float((abs(lines[:, None] - lines[None, :])[np.triu_indices(len(lines), 1)] * span).min())


def one(tag, i, t, data, th, cls, profile, moved):
    clock = certified.Clock(t)
    truth = chart.from_native(th, clock.half)
    start = time.perf_counter()
    rep = joint.decide(t, data, EPS, cls, effort=3, seconds=300)
    seconds = time.perf_counter() - start
    inside = None
    if "regions" in rep and not moved:
        inside = any(bool(np.all((truth >= r.lo - 1e-12) & (truth <= r.hi + 1e-12))) for r in rep["regions"])
    row = dict(run=tag, index=i, spots=int(len(t)), gap_turns=round(gap_turns(th, t), 3), status=rep["status"], stage=rep.get("stage"),
               lps=int(rep.get("lps", 0)), seconds=round(seconds, 2), unbounded=rep.get("unbounded_assignments", 0),
               truth_in_boxes=inside, reason=rep.get("reason"), g=round(float(th[13]), 3), d=round(float(th[14]), 2),
               offset=[round(float(v), 3) for v in th[11:13]],
               error_upper_um=None if rep.get("error_upper") is None else round(1000 * rep["error_upper"], 4))
    if rep["status"] == "YES":
        row["exact_replay"] = stock_replay(t, data, rep, profile)
        check = airtight.replay(t, data, EPS, rep["chart"], cls)
        if not check["ok"]:
            check = airtight.replay(t, data, EPS, airtight.interior(rep["chart"], cls, clock), cls)
        row["interval_replay"] = bool(check["ok"])
    if not moved:
        row["truth_error_um"] = round(1000 * certified.worst(truth, clock.tau, data), 4)
    print(tag, i, "%-9s" % row["status"], "gap %.2f" % row["gap_turns"], "g %.1f d %.0f" % (th[13], th[14]), "%.1fs" % seconds,
          "| replays:", row.get("exact_replay"), row.get("interval_replay"), "| truth in boxes:", inside, row["reason"] or "", flush=True)
    return row


def scans(tag):
    """The scans of one run, in order: (times, spots, setting, class, verifier profile, moved)."""
    if tag == "W1":
        rng = np.random.default_rng(20261301)
        for _ in range(100):
            t, data, th = draw(rng, None, 5, box=BOX)
            yield t, data, th, WIDE, "triple", False
    elif tag == "W2":
        rng = np.random.default_rng(20261302)
        for _ in range(40):
            t, data, th = draw(rng, 2.6, 5, box=BOX)
            data = data.copy()
            data[int(rng.integers(len(t))), int(rng.integers(2))] += 0.030
            yield t, data, th, WIDE, "triple", True
    elif tag == "W3":
        rng = np.random.default_rng(20261303)
        for _ in range(60):
            t, data, th = draw_pair(rng)
            yield t, data, th, WIDE_PAIR, "pair", False
    elif tag == "W4":
        rng = np.random.default_rng(20261304)
        for _ in range(30):
            t, data, th = draw_pair(rng)
            data = data.copy()
            data[int(rng.integers(len(t))), int(rng.integers(2))] += 0.030
            yield t, data, th, WIDE_PAIR, "pair", True


def tally(rows, key="status"):
    return {s: sum(r[key] == s for r in rows) for s in ("YES", "NO", "UNDECIDED", "OUT") if sum(r[key] == s for r in rows)}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = HERE / "evidence_wide_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for tag in ("W1", "W2", "W3", "W4"):
        if which in (tag, "all"):
            results[tag] = [one(tag, i, *scan) for i, scan in enumerate(scans(tag))]
            out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if which in ("W5", "all"):
        rows = []
        for tag in ("W1", "W2", "W3", "W4"):
            for i, (t, data, th, cls, profile, moved) in enumerate(scans(tag)):
                if i >= 10:
                    break
                old = results[tag][i]
                start = time.perf_counter()
                air = airtight_joint.decide(t, data, EPS, cls, effort=3, seconds=900)
                seconds = time.perf_counter() - start
                row = dict(run=tag, index=i, ordinary=old["status"], airtight=air["status"], seconds=round(seconds, 2),
                           ordinary_seconds=old["seconds"], reason=air.get("reason"),
                           flip={old["status"], air["status"]} == {"YES", "NO"},
                           interval_replay=bool(air["replay"]["ok"]) if air["status"] == "YES" else None,
                           exact_replay=stock_replay(t, data, air, profile) if air["status"] == "YES" else None)
                rows.append(row)
                print("W5", tag, i, "ordinary %-9s %5.1fs | airtight %-9s %6.1fs" % (old["status"], old["seconds"], air["status"], seconds),
                      "| replays:", row["exact_replay"], row["interval_replay"], row["reason"] or "", flush=True)
        results["W5"] = rows
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    for tag in ("W1", "W2", "W3", "W4"):
        rows = results.get(tag)
        if rows:
            yes = [r for r in rows if r["status"] == "YES"]
            print("%s: %d scans %s | YES passing both replays: %d of %d | truth outside kept boxes: %d | seconds median %.1f, slowest %.1f"
                  % (tag, len(rows), tally(rows), sum(bool(r.get("exact_replay")) and bool(r.get("interval_replay")) for r in yes), len(yes),
                     sum(r["truth_in_boxes"] is False and not r["unbounded"] for r in rows),
                     float(np.median([r["seconds"] for r in rows])), max(r["seconds"] for r in rows)), flush=True)
    rows = results.get("W5")
    if rows:
        print("W5: %d scans; same answer in both solvers: %d; flips: %d; airtight %s; airtight seconds median %.1f, slowest %.1f"
              % (len(rows), sum(r["ordinary"] == r["airtight"] for r in rows), sum(r["flip"] for r in rows), tally(rows, "airtight"),
                 float(np.median([r["seconds"] for r in rows])), max(r["seconds"] for r in rows)), flush=True)
    print("DONE", flush=True)
