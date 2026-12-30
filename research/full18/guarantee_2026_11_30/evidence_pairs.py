"""Evidence runs for very close speeds and a parked wedge (pair cells, PROOFS.md section 11).
Rules and seeds were fixed here before running. Every draw is kept.

Target of the sprint (November 30, 2026, third of the day): scans whose two closest speeds, zero counted as
a speed, are less than a quarter turn apart over the record. This includes a wedge that stands
still and two wedges that turn at exactly the same rate. Criterion, fixed before the runs:
  1. no wrong answer anywhere (a NO for a scan that a known setting fits, a kept region that
     misses the generating setting, or a YES that fails the exact replay);
  2. finding a fit: at least 90 percent of runs H and P answered YES and replayed exactly.
Proofs of NO are reported as measured. The trials before these runs showed that a NO is reached
for a wedge that barely turns and is not reached for two wedges with nearly equal speeds, so no
criterion is set for it.

One test as in evidence.py: tolerance 10 um, error up to 5 um, same clock. The solver is
joint.decide with all its stages (retry and pair boxes switched on).

H   80 scans, one gap forced as in run D of evidence_close.py but drawn uniformly from 0 to 0.25
    turns. Seed 20261206.
P   40 scans with the gap exactly zero: 20 with one wedge standing still, 20 with two wedges at
    exactly the same speed. Seed 20261207.
M   The no side. 30 scans drawn as in H (seed 20261208), 10 with a wedge standing still and 10 with
    two wedges at the same speed (seed 20261209); in each, one coordinate of one spot is moved by
    30 um. Expected: NO, or no claim.
T   Third pass: every scan left OUT by evidence_close.py and evidence_retry.py (runs A2, D, F, G),
    and the moved-spot scans of run E without a NO, with all stages.

    python -B evidence_pairs.py [H|P|M|T|all]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys
import time

import numpy as np

import evidence_close
import joint
import model
from evidence import EPS, exact_replay
from evidence_close import draw_close, one
from explore1 import draw

HERE = Path(__file__).resolve().parent
evidence_close.RETRY = True
evidence_close.SPLIT = True


def draw_gap(rng, lo, hi, kind=None, noise=5):
    """A bench scan with one forced gap in [lo, hi] turns. kind: "pair", "slow" or None (drawn)."""
    while True:
        t, _, th = draw(rng, None, 5)
        span = t[-1] - t[0]
        f = rng.uniform(-2, 2, 3)
        gap = rng.uniform(lo, hi)
        which = kind or ("slow" if rng.integers(3) == 0 else "pair")
        sign = rng.choice([-1.0, 1.0])
        if which == "slow":
            f[rng.integers(3)] = sign * gap / span
        else:
            i, k = rng.choice(3, 2, replace=False)
            f[k] = f[i] + sign * gap / span
        lines = np.r_[0.0, f]
        gaps = np.sort(abs(lines[:, None] - lines[None, :])[np.triu_indices(4, 1)] * span)
        if abs(f).max() <= 2 and gaps[1] >= 3.0:
            break
    th = th.copy()
    th[:3] = f
    tc = 0.5 * (t[0] + t[-1])
    exact = model.trace(th, t, tc)
    data = (np.round(exact * 1000) + rng.integers(-noise, noise + 1, exact.shape)) / 1000
    return t, data, th, float(gaps[0]), which


def moved_row(tag, i, t, data, th, gap, kind, rng):
    moved = data.copy()
    row_i, col = int(rng.integers(len(t))), int(rng.integers(2))
    moved[row_i, col] += 0.030
    start = time.perf_counter()
    rep = joint.decide(t, moved, EPS)
    seconds = time.perf_counter() - start
    row = dict(run=tag, index=i, gap_turns=round(gap, 3), kind=kind, status=rep["status"], seconds=round(seconds, 1),
               lps=rep["lps"], reason=rep.get("reason"), attempts=[list(a) for a in rep.get("attempts", [])],
               exact_replay=exact_replay(t, moved, rep) if rep["status"] == "YES" else None)
    print(tag, i, "gap %.3f" % gap, kind, row["status"], "%.1fs" % seconds, row["reason"] or "", flush=True)
    return row


def tally(rows, key="status"):
    return {s: sum(r[key] == s for r in rows) for s in ("YES", "NO", "UNDECIDED", "OUT")}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = HERE / "evidence_pairs_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}

    def save():
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    if which in ("H", "all"):
        rng = np.random.default_rng(20261206)
        rows = []
        for i in range(80):
            t, data, th, gap, kind = draw_gap(rng, 0.0, 0.25)
            rows.append(one("H", i, t, data, th, dict(gap_turns=round(gap, 3), kind=kind)))
        results["H"] = rows
        save()
    if which in ("P", "all"):
        rng = np.random.default_rng(20261207)
        rows = []
        for i in range(40):
            kind = "slow" if i < 20 else "pair"
            t, data, th, gap, kind = draw_gap(rng, 0.0, 0.0, kind)
            rows.append(one("P", i, t, data, th, dict(gap_turns=round(gap, 3), kind=kind)))
        results["P"] = rows
        save()
    if which in ("M", "all"):
        rows = []
        rng = np.random.default_rng(20261208)
        for i in range(30):
            t, data, th, gap, kind = draw_gap(rng, 0.0, 0.25)
            rows.append(moved_row("M", i, t, data, th, gap, kind, rng))
        rng = np.random.default_rng(20261209)
        for i in range(30, 50):
            kind = "slow" if i < 40 else "pair"
            t, data, th, gap, kind = draw_gap(rng, 0.0, 0.0, kind)
            rows.append(moved_row("M", i, t, data, th, gap, kind, rng))
        results["M"] = rows
        save()
    if which in ("T", "all"):
        from evidence_retry import streams
        retry = json.loads((HERE / "evidence_retry_results.json").read_text(encoding="utf-8"))
        first = json.loads((HERE / "evidence_close_results.json").read_text(encoding="utf-8"))
        left = {(r["run"], r["index"]) for r in retry["pass2"] if r["status"] == "OUT"}
        rows = []
        for tag, i, t, data, th, extra in streams():
            if (tag, i) in left:
                rows.append(one(tag, i, t, data, th, extra))
        rng = np.random.default_rng(20261205)
        for i in range(100):
            t, data, th, gap, kind = draw_close(rng, 5)
            if retry["G"][i]["status"] == "OUT":
                rows.append(one("G", i, t, data, th, dict(gap_turns=round(gap, 3), kind=kind)))
        results["T"] = rows
        moved = []
        rng = np.random.default_rng(20261202)
        for old in first["E"]:
            t, data, th, gap, kind = draw_close(rng)
            row_i, col = int(rng.integers(len(t))), int(rng.integers(2))
            assert (row_i, col) == (old["moved_row"], old["moved_col"])
            if old["moved_spot"] != "NO":
                data = data.copy()
                data[row_i, col] += 0.030
                start = time.perf_counter()
                rep = joint.decide(t, data, EPS)
                moved.append(dict(index=old["index"], gap_turns=old["gap_turns"], kind=kind, first_pass=old["moved_spot"],
                                  status=rep["status"], seconds=round(time.perf_counter() - start, 1), reason=rep.get("reason")))
                print("E moved spot", old["index"], "gap %.3f" % old["gap_turns"], kind, old["moved_spot"], "->", rep["status"], flush=True)
        results["T_moved"] = moved
        save()

    for tag in ("H", "P", "T"):
        rows = results.get(tag, [])
        if rows:
            yes = [r for r in rows if r["status"] == "YES"]
            print(tag, len(rows), "scans:", tally(rows), "| YES exactly replayed:", sum(bool(r["exact_replay"]) for r in yes),
                  "| truth outside claimed boxes:", sum(r["truth_in_boxes"] is False and not r["unbounded"] for r in rows),
                  "| seconds per YES: median %.1f max %.1f" % (float(np.median([r["seconds"] for r in yes])),
                                                             max(r["seconds"] for r in yes)) if yes else "")
            for kind in ("pair", "slow"):
                part = [r for r in rows if r.get("kind") == kind]
                if part:
                    print("   ", kind, len(part), tally(part))
    rows = results.get("M", [])
    if rows:
        print("M", len(rows), "moved-spot scans:", tally(rows), "| a YES that fails the replay:",
              sum(r["status"] == "YES" and not r["exact_replay"] for r in rows))
        for kind in ("pair", "slow"):
            for zero in (False, True):
                part = [r for r in rows if r["kind"] == kind and (r["index"] >= 30) == zero]
                if part:
                    print("   ", kind, "gap exactly zero" if zero else "gap 0 to 0.25", len(part), tally(part),
                          "median %.0f s" % float(np.median([r["seconds"] for r in part])))
    if results.get("T_moved"):
        print("T moved-spot scans of run E:", tally(results["T_moved"]))
