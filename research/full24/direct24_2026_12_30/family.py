"""Are the 200 random setups of the test in the family that Theorem 1 covers?

The theorem covers every setup that can be reached from the reference setup by a continuous change
of the 24 numbers with the light passing all faces at the 23 ticks. Route tried for each setup:
shrink all slopes to 2 percent, slide straight to the shrunken reference setup, grow its slopes back.
Checked at many points of the route in floating point. This is evidence and not a proof.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
from pathlib import Path

if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)

import numpy as np

FOLDER = Path(__file__).resolve().parent.parent / "recover24_2026_12_29"
sys.path.insert(0, str(FOLDER))
import model24
from one_scan import X0

np.seterr(all="ignore")
rows = []
for p in range(4):
    rows += json.loads((FOLDER / f"realistic24_results_20261230_part{p}of4.json").read_text(encoding="utf-8"))["rows"]
rows.sort(key=lambda r: r["index"])
truth = np.array([r["truth"] for r in rows])
TICKS = np.arange(23) / 20
POINTS = 1000
SLOPES = list(range(3, 15)) + [20, 21]


def passes(batch):
    return bool(np.all(model24.forward_batch(batch, check_physical=True, times=TICKS)[1]))


def shrink(x, f):
    y = np.repeat(np.asarray(x, float)[None, :], len(f), axis=0)
    y[:, SLOPES] *= f[:, None]
    return y


f = np.linspace(1.0, 0.02, POINTS)
reference_leg = passes(shrink(X0, f))
small_x0 = shrink(X0, np.array([0.02]))[0]
good_shrink = good_slide = 0
bad = []
for i, x in enumerate(truth):
    a = passes(shrink(x, f))
    small = shrink(x, np.array([0.02]))[0]
    u = np.linspace(0, 1, POINTS)[:, None]
    b = passes(small + u * (small_x0 - small))
    good_shrink += a
    good_slide += b
    if not (a and b):
        bad.append(rows[i]["index"])
print("reference setup shrinks with the light passing all the way:", reference_leg)
print("random setups: %d" % len(truth))
print("  slopes shrink with the light passing all the way: %d" % good_shrink)
print("  slide of the shrunken setup to the shrunken reference: %d" % good_slide)
print("  whole route passes: %d   setups where it does not: %s" % (len(truth) - len(bad), bad))
