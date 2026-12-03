"""Did any stored proof of NO use the class row that was wrong in a corner case?

Until November 30, 2026 certified.class_rows added the row "proj_s >= 0" when the square of a
tone reached around the origin (half diagonal >= size of the centre). That row is not valid for
every class setting (PROOFS.md, section 14, correction to Lemma 8). It is now left out.

This script replays every stored NO of the runs with one moved spot (C, E, M, S) with the
corrected code, counts the calls of the outer class rows in which the corner case occurs, and
compares answer and number of linear programs with the stored run. If the count is zero and the
answers agree, no stored NO depended on the wrong row.

    python -B check_class_rows.py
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

import numpy as np

import certified
import joint
from evidence_close import draw_close
from evidence_pairs import draw_gap
from evidence_two import draw_pair
from explore1 import draw

HERE = Path(__file__).resolve().parent
EPS = 0.010
count = dict(calls=0, corner=0, widest=0.0)
plain_rows = certified.class_rows


def counting_rows(region, cls, inner=False):
    if not inner:
        c, h = region.centre, region.half
        count["calls"] += 1
        for s in range(3):
            size = abs(c[3 + s] + 1j * c[6 + s])
            if size > 0:
                ratio = float(np.hypot(h[3 + s], h[6 + s]) / size)
                count["widest"] = max(count["widest"], ratio)
                count["corner"] += ratio >= 1
    return plain_rows(region, cls, inner)


certified.class_rows = counting_rows


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def compare(tag, rows):
    same = sum(r["same"] for r in rows)
    print("%s: %d stored NO replayed, same answer and same number of programs in %d; calls of the class rows so far %d, corner case %d, widest ratio %.3f"
          % (tag, len(rows), same, count["calls"], count["corner"], count["widest"]), flush=True)


if __name__ == "__main__":
    out = {}
    # C: first solver
    stored = load("evidence_results.json")["C"]
    rng = np.random.default_rng(20261132)
    rows = []
    for old in stored:
        t, data, th = draw(rng, 2.6, 5)
        data = data.copy()
        data[int(rng.integers(len(t))), int(rng.integers(2))] += 0.030
        if old["moved_spot"] == "NO":
            rep = certified.decide(t, data, EPS)
            rows.append(dict(index=old["index"], status=rep["status"], lps=rep["lps"],
                             same=rep["status"] == "NO" and rep["lps"] == old["moved_spot_lps"]))
    out["C"] = rows
    compare("C", rows)
    # E: close speeds, first pass settings (no retry, no pair cells)
    stored = load("evidence_close_results.json")["E"]
    rng = np.random.default_rng(20261202)
    rows = []
    for old in stored:
        t, data, th, gap, kind = draw_close(rng)
        row_i, col = int(rng.integers(len(t))), int(rng.integers(2))
        assert (row_i, col) == (old["moved_row"], old["moved_col"])
        if old["moved_spot"] == "NO":
            data = data.copy()
            data[row_i, col] += 0.030
            rep = joint.decide(t, data, EPS, retry=False, split=False)
            rows.append(dict(index=old["index"], status=rep["status"], lps=rep["lps"],
                             same=rep["status"] == "NO" and rep["lps"] == old["moved_spot_lps"]))
    out["E"] = rows
    compare("E", rows)
    # M: very close speeds, all stages
    stored = load("evidence_pairs_results.json")["M"]
    rows = []
    for seed, span in ((20261208, range(30)), (20261209, range(30, 50))):
        rng = np.random.default_rng(seed)
        for i in span:
            if seed == 20261208:
                t, data, th, gap, kind = draw_gap(rng, 0.0, 0.25)
            else:
                t, data, th, gap, kind = draw_gap(rng, 0.0, 0.0, "slow" if i < 40 else "pair")
            data = data.copy()
            data[int(rng.integers(len(t))), int(rng.integers(2))] += 0.030
            if stored[i]["status"] == "NO":
                rep = joint.decide(t, data, EPS)
                rows.append(dict(index=i, status=rep["status"], lps=rep["lps"],
                                 same=rep["status"] == "NO" and rep["lps"] == stored[i]["lps"]))
    out["M"] = rows
    compare("M", rows)
    # S: two-wedge class
    stored = load("evidence_two_results.json")["S"]
    rng = np.random.default_rng(20261212)
    rows = []
    for old in stored:
        t, data, th, gap = draw_pair(rng, 5)
        data = data.copy()
        data[int(rng.integers(len(t))), int(rng.integers(2))] += 0.030
        if old["status"] == "NO":
            rep = joint.decide(t, data, EPS, certified.PAIR)
            rows.append(dict(index=old["index"], status=rep["status"], lps=rep["lps"],
                             same=rep["status"] == "NO" and rep["lps"] == old["lps"]))
    out["S"] = rows
    compare("S", rows)
    out["count"] = dict(calls=int(count["calls"]), corner=int(count["corner"]), widest=count["widest"])
    (HERE / "check_class_rows_results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    total = sum(len(out[k]) for k in "CEMS")
    print("stored NO answers replayed: %d, identical: %d; corner case occurred %d times in %d calls"
          % (total, sum(r["same"] for k in "CEMS" for r in out[k]), count["corner"], count["calls"]))
    print("DONE", flush=True)
