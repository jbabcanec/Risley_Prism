"""Exploration only: how the spectrum-plus-linear-programs method behaves on simulated bench scans.

    python -B explore1.py SEP NOISE COUNT [SEED]
SEP is the smallest allowed gap, in turns over the record, between any two of the lines
0, f1, f2, f3 ("none" = no restriction). NOISE is the bounded error in microns.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import time

import numpy as np

import method
import model


def min_gap_turns(f, span):
    lines = np.r_[0.0, f]
    gaps = abs(lines[:, None] - lines[None, :])[np.triu_indices(len(lines), 1)]
    return float(gaps.min() * span)


def draw(rng, sep=None, noise=5, box=method.BENCH):
    n = int(rng.integers(225, 321))
    t = rng.uniform(0.001, 0.499) + np.arange(n) / 16 + np.r_[0, rng.integers(-2400, 2401, n - 1) * 1e-6]
    span = t[-1] - t[0]
    while True:
        f = rng.uniform(-2, 2, 3)
        if sep is None or min_gap_turns(f, span) >= sep:
            break
    th = np.r_[f, rng.uniform(-np.pi, np.pi, 3), rng.uniform(*method.R_TOL, 3),
               rng.uniform(-box["t"], box["t"], 2), rng.uniform(-box["b"], box["b"], 2),
               rng.uniform(*box["g"]), rng.uniform(*box["d"])]
    tc = 0.5 * (t[0] + t[-1])
    exact = model.trace(th, t, tc)
    data = (np.round(exact * 1000) + rng.integers(-noise, noise + 1, exact.shape)) / 1000
    return t, data, th


if __name__ == "__main__":
    sep = None if sys.argv[1] == "none" else float(sys.argv[1])
    noise, count = int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 7)
    solved, lps, misses, start = 0, [], [], time.perf_counter()
    for i in range(count):
        t, data, th = draw(rng, sep, noise)
        got, info = method.solve(t, data, 0.010)
        if got is not None:
            solved += 1
            lps.append(info["lps"])
        else:
            misses.append((i, round(min_gap_turns(th[:3], t[-1] - t[0]), 2), info.get("seed_error"), info.get("error")))
    print("sep >=", sep, "turns, noise", noise, "um:", solved, "of", count, "solved;",
          "LPs max", max(lps) if lps else None, "mean", round(float(np.mean(lps)), 2) if lps else None,
          "; %.1f s" % (time.perf_counter() - start))
    for m in misses[:15]:
        print("   miss (index, min gap in turns, seed error mm, final error mm):", m)
