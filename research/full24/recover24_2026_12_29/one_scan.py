"""One scan through the blind 24-number search.

Two setups, both chosen before any run. "reference" is the reference setup of the proof note.
"crooked" is the same three wedges, each tilted as a whole in its mount by 9 to 11 degrees
(the same vector added to both face slopes of a prism). The second is the hard case for the
search, because the tilt of a prism as a whole does not show in the first-order trace.

The search is told the 200 spots, their times, the tolerance, the prism thickness and the limits
of the search class in checker24.py. It is not told any of the 24 numbers.

    python -B one_scan.py noisy [setup]    spots rounded to 1 um plus an error of up to 5 um, tolerance 10 um
    python -B one_scan.py exact [setup]    spots as traced (double precision), tolerance 0.000001 um
"""
from fractions import Fraction as Q
import json
from pathlib import Path
import sys

import numpy as np

import finder24
import model24

HERE = Path(__file__).resolve().parent
X0 = np.array([1.3, -1.9, 0.7,
               0.020, 0.035, -0.030, 0.015, 0.025, -0.020,
               0.205, 0.080, 0.110, -0.120, 0.150, 0.095,
               1.475, 1.525, 1.500, 125.0, 8.0, 0.0175, -0.0262, 2.0, -3.0])
MOUNT = np.array([-0.10, 0.12, 0.14, 0.08, -0.12, -0.15])
CROOKED = X0.copy()
CROOKED[3:9] += MOUNT
CROOKED[9:15] += MOUNT
SETUPS = {"reference": X0, "crooked": CROOKED}
NAMES = (["rate %d (turns/s)" % j for j in (1, 2, 3)]
         + ["entrance slope %d%s" % (j, c) for j in (1, 2, 3) for c in "xy"]
         + ["exit slope %d%s" % (j, c) for j in (1, 2, 3) for c in "xy"]
         + ["index %d" % j for j in (1, 2, 3)] + ["screen distance (mm)", "gap (mm)", "incident slope x", "incident slope y",
                                                  "offset x (mm)", "offset y (mm)"])


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "noisy"
    which = sys.argv[2] if len(sys.argv) > 2 else "reference"
    X0 = SETUPS[which]
    assert model24.is_physical(X0)
    spots = model24.forward(X0).reshape(200, 2)
    if mode == "noisy":
        rng = np.random.default_rng(20261229)
        data = (np.round(spots * 1000) + rng.integers(-5, 6, spots.shape)) / 1000
        epsilon, pairs = Q(1, 100), None
    else:
        data = spots
        epsilon = Q(1, 10 ** 9)
        pairs = [(Q.from_float(float(a)), Q.from_float(float(b))) for a, b in data]
    answer, report = finder24.recover(data, epsilon, say=lambda e: print("  tried", e, flush=True), seconds=1500, pairs=pairs)
    out = dict(mode=mode, setup=which, truth=X0.tolist(), report=report, answer=answer)
    tag = mode if which == "reference" else f"{which}_{mode}"
    (HERE / f"one_scan_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if answer is None:
        print("NO SETUP FOUND in %.0f s" % report["seconds"])
        return
    x = np.array(answer["x"])
    print("FOUND in %.0f s, exact check YES, largest error %.6g um" % (report["seconds"], 1000 * answer["max_error_mm"]))
    print("%-22s %14s %14s %12s" % ("number", "true", "found", "difference"))
    for name, t, f in zip(NAMES, X0, x):
        print("%-22s %14.6f %14.6f %12.2e" % (name, t, f, f - t))


if __name__ == "__main__":
    import os
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    main()
