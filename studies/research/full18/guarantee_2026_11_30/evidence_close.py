"""Evidence runs for close speeds (joint first stage). Rules and seeds were fixed here before running.
Every draw is kept.

Target of the sprint (November 30, 2026, afternoon): scans in which two wedges turn at nearly the same rate, or
a wedge barely turns, get a proven answer too. Criterion, fixed before the runs: among scans with
unrestricted speeds (run A of evidence.py, seed 20261130) fewer than 5 percent are left without a
proven answer, and no answer is wrong. "Wrong" means a NO or an excluded region for a scan that a
known class setting fits, or a YES that fails the exact replay.

One test: draw a setting of the bench class, trace its spots with the exact model, round to 1 um
and add a bounded error to every coordinate. The solver gets the times, the spots and the tolerance,
nothing else.  Tolerance 10 um, error up to 5 um, clock as in evidence.py.

A2  the 200 scans of run A again, now with joint.decide.
D   150 scans with a forced close pair: two rotor speeds (2 of 3 scans) or one rotor speed and zero
    (1 of 3 scans) differ by a gap drawn uniformly from 0 to 2.2 turns over the record; everything
    else is at least 3 turns away. Seed 20261201.
F   60 scans drawn as in D but with error up to 9 um (0.5 um to spare after rounding). Seed 20261203.
E   40 scans drawn as in D, seed 20261202. For each:
    E1  one coordinate of one spot moved by 30 um.                           Expect NO.
    E2  the best error any setting reaches is searched by repeated polishing (e_up), then the
        tolerance is bisected for the largest value with a certified NO (e_no).
        A NO at a tolerance >= e_up is a soundness failure.
        E2 is done for the first 12 scans only. This limit was set after the first run of E had
        finished two scans (about six minutes per scan, nearly all of it bisection); that run was
        stopped and E was started again with the same seed. Its two results are reproduced.

All runs here use joint.decide without its retry rule (RETRY = False), which was added after runs
A2, D and F. evidence_retry.py reruns the scans left without an answer with the rule switched on.

Checks on every run: the generating setting must lie inside the boxes the solver claims contain
all fits; every YES is replayed by the exact stock verifier.

    python -B evidence_close.py [A2|D|F|E|all]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys
import time

import numpy as np

import certified
import chart
import joint
import model
from evidence import CLS, EPS, best_found, contains_truth, exact_replay
from explore1 import draw

HERE = Path(__file__).resolve().parent
RETRY = False
SPLIT = False
BISECT = 12


def draw_close(rng, noise=5):
    """A bench scan with one forced gap. Returns times, spots, native setting, gap in turns, kind."""
    while True:
        t, _, th = draw(rng, None, 5)
        span = t[-1] - t[0]
        f = rng.uniform(-2, 2, 3)
        gap = rng.uniform(0.0, 2.2)
        kind = "slow" if rng.integers(3) == 0 else "pair"
        sign = rng.choice([-1.0, 1.0])
        if kind == "slow":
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
    return t, data, th, float(gaps[0]), kind


def one(tag, i, t, data, th, extra):
    clock = certified.Clock(t)
    truth = chart.from_native(th, clock.half)
    start = time.perf_counter()
    rep = joint.decide(t, data, EPS, retry=RETRY, split=SPLIT)
    seconds = time.perf_counter() - start
    row = dict(run=tag, index=i, status=rep["status"], stage=rep["stage"], lps=rep["lps"], cells=rep["cells"],
               seconds=round(seconds, 2), truth_error_um=round(1000 * certified.worst(truth, clock.tau, data), 4),
               error_lower_um=None if rep.get("error_lower") is None else round(1000 * rep["error_lower"], 4),
               error_upper_um=None if rep.get("error_upper") is None else round(1000 * rep["error_upper"], 4),
               unbounded=rep.get("unbounded_assignments", 0), truth_in_boxes=contains_truth(rep, truth),
               exact_replay=exact_replay(t, data, rep) if rep["status"] == "YES" else None,
               reason=rep.get("reason"), **extra)
    print(tag, i, row["status"], row["stage"], extra, "bracket", row["error_lower_um"], row["error_upper_um"],
          "truth in boxes:", row["truth_in_boxes"], "replay:", row["exact_replay"], "%.1fs" % seconds,
          row["reason"] or "", flush=True)
    return row


def run_a2():
    rng = np.random.default_rng(20261130)
    rows = []
    for i in range(200):
        t, data, th = draw(rng, None, 5)
        span = t[-1] - t[0]
        lines = np.r_[0.0, th[:3]]
        gap = float((abs(lines[:, None] - lines[None, :])[np.triu_indices(4, 1)] * span).min())
        rows.append(one("A2", i, t, data, th, dict(gap_turns=round(gap, 3))))
    return rows


def run_d(tag, count, seed, noise):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        t, data, th, gap, kind = draw_close(rng, noise)
        rows.append(one(tag, i, t, data, th, dict(gap_turns=round(gap, 3), kind=kind)))
    return rows


def run_e(count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        t, data, th, gap, kind = draw_close(rng)
        clock = certified.Clock(t)
        base = joint.decide(t, data, EPS, retry=RETRY, split=SPLIT)
        moved = data.copy()
        row_i, col = int(rng.integers(len(t))), int(rng.integers(2))
        moved[row_i, col] += 0.030
        start = time.perf_counter()
        one_rep = joint.decide(t, moved, EPS, retry=RETRY, split=SPLIT)
        one_s = time.perf_counter() - start
        row = dict(run="E", index=i, gap_turns=round(gap, 3), kind=kind, plain=base["status"], stage=base["stage"],
                   moved_spot=one_rep["status"], moved_spot_seconds=round(one_s, 2), moved_spot_lps=one_rep["lps"],
                   moved_spot_reason=one_rep.get("reason"), moved_row=row_i, moved_col=col)
        if base["status"] == "YES" and i < BISECT:
            point = base["chart"]
            home = next((r for r in base["regions"] if np.all((point >= r.lo - 1e-12) & (point <= r.hi + 1e-12))),
                        base["regions"][0])
            e_up = best_found(t, data, point, home, clock)
            above = joint.decide(t, data, e_up * 1.0005, retry=RETRY, split=SPLIT)["status"]
            lo, hi = 0.5 * e_up, e_up
            status_lo = joint.decide(t, data, lo, retry=RETRY, split=SPLIT)["status"]
            steps = 0
            while status_lo == "NO" and hi - lo > 1e-5 and steps < 12:
                mid = 0.5 * (lo + hi)
                if joint.decide(t, data, mid, retry=RETRY, split=SPLIT)["status"] == "NO":
                    lo = mid
                else:
                    hi = mid
                steps += 1
            row.update(best_found_um=round(1000 * e_up, 4), just_above=above, no_at_half=status_lo,
                       certified_no_up_to_um=round(1000 * lo, 4) if status_lo == "NO" else None,
                       soundness_failure=above == "NO")
        rows.append(row)
        print("E", i, row, flush=True)
    return rows


def summary(results):
    for tag in ("A2", "D", "F"):
        rows = results.get(tag, [])
        if not rows:
            continue
        tally = {}
        for r in rows:
            tally[r["status"]] = tally.get(r["status"], 0) + 1
        yes = [r for r in rows if r["status"] == "YES"]
        joint_yes = [r for r in yes if r["stage"] == "joint"]
        print(tag, tally, "| YES exactly replayed:", sum(bool(r["exact_replay"]) for r in yes), "of", len(yes),
              "| truth outside claimed boxes:", sum(r["truth_in_boxes"] is False and not r["unbounded"] for r in rows),
              "| YES through the joint stage:", len(joint_yes),
              "| seconds per joint YES: median %.1f max %.1f" % (float(np.median([r["seconds"] for r in joint_yes])),
                                                                   max(r["seconds"] for r in joint_yes)) if joint_yes else "")
        for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 2.2), (2.2, 99)):
            part = [r for r in rows if lo <= r["gap_turns"] < hi]
            if part:
                print("   gap %.1f to %.1f turns:" % (lo, hi), {s: sum(r["status"] == s for r in part)
                                                               for s in ("YES", "NO", "UNDECIDED", "OUT")})
    rows = results.get("E", [])
    if rows:
        widths = [r["best_found_um"] - r["certified_no_up_to_um"] for r in rows if r.get("certified_no_up_to_um") is not None]
        for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 2.2)):
            part = [r for r in rows if lo <= r["gap_turns"] < hi]
            if part:
                print("   moved spot, gap %.1f to %.1f turns:" % (lo, hi), {s: sum(r["moved_spot"] == s for r in part)
                                                                           for s in ("NO", "YES", "UNDECIDED", "OUT")})
        print("E moved spot:", {s: sum(r["moved_spot"] == s for r in rows) for s in ("NO", "YES", "UNDECIDED", "OUT")},
              "| soundness failures:", sum(bool(r.get("soundness_failure")) for r in rows),
              "| bracket width um: median %.3f max %.3f over %d" % (float(np.median(widths)), max(widths), len(widths)) if widths else "")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = HERE / "evidence_close_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if which in ("A2", "all"):
        results["A2"] = run_a2()
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if which in ("D", "all"):
        results["D"] = run_d("D", 150, 20261201, 5)
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if which in ("F", "all"):
        results["F"] = run_d("F", 60, 20261203, 9)
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if which in ("E", "all"):
        results["E"] = run_e(40, 20261202)
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    summary(results)
