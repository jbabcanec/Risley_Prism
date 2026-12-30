"""The December 29 search on one scan, step by step, for comparison with direct24.py.

Reference setup, exact spots. Uses the frozen search code unchanged, sends each of its 60 starting
points as far as it goes, and prints the misfit at every step of the first one that arrives.

    python -B old_solver_trace.py
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import itertools
import sys
import time

import numpy as np
from scipy.optimize import least_squares

if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "recover24_2026_12_29"))
import finder24
import model24
from one_scan import X0

np.seterr(all="ignore")
finder24.use_search_ranges()
data = model24.forward(X0).reshape(200, 2)
z = data[:, 0] + 1j * data[:, 1]
target = data.ravel()

name, speeds = next(iter(finder24.finder18.proposal_stream(data, z, target)))
print("speeds read from the scan (%s): %s   true: %s" % (name, np.round(np.sort(speeds), 6), np.sort(X0[:3])))
modes = finder24.finder18.tones(z, speeds)
orders = list(itertools.permutations(range(3)))
starts = [(split, nominal, order, finder24.starting_point(*modes, order, nominal, split))
          for split in finder24.SPLITS for nominal in finder24.NOMINAL for order in orders]

NAMES = (["N1", "N2", "N3"] + [f"in{j}{c}" for j in (1, 2, 3) for c in "xy"] + [f"out{j}{c}" for j in (1, 2, 3) for c in "xy"]
         + ["n1", "n2", "n3", "d", "g", "sx", "sy", "bx", "by"])


def rms(x):
    return 1000 * np.sqrt(np.mean((model24.forward(x) - target) ** 2))


def run(start, nfev):
    trail = []

    def jac(t):
        trail.append((rms(t), t.copy()))
        return model24.jacobian(t)

    sol = least_squares(lambda t: model24.forward(t) - target, start, jac=jac, bounds=(finder24.LOW, finder24.HIGH),
                        x_scale="jac", max_nfev=nfev, ftol=5e-14, xtol=5e-14, gtol=1e-13)
    trail.append((rms(sol.x), sol.x.copy()))
    return sol.x, trail


print("\nall 60 starts, each followed for up to 1500 steps")
rows = []
clock = time.perf_counter()
for i, (split, nominal, order, start) in enumerate(starts):
    right_order = np.allclose(start[:3], X0[:3], atol=1e-2)
    x, trail = run(start, 1500)
    away = np.max(abs(x - X0) / np.array([1] * 3 + [1] * 12 + [1] * 3 + [1, 1] + [1] * 4))
    rows.append((i, split, nominal, right_order, trail[0][0], trail[-1][0], away, len(trail) - 1, model24.is_physical(x)))
    print("  start %2d  split %.1f  guess n=%.2f d=%5.1f g=%4.1f  %s order  misfit %10.2f um -> %10.3g um   largest difference from the truth %8.2g   steps %d"
          % (i, split, *nominal, "right" if right_order else "wrong", rows[-1][4], rows[-1][5], away, rows[-1][7]), flush=True)
print("seconds: %.0f" % (time.perf_counter() - clock))
hit = [r for r in rows if r[5] < 1e-6]
print("starts that reached a misfit below 1e-6 um: %d of 60 (right order %d of 10, wrong order %d of 50)"
      % (len(hit), sum(r[3] for r in hit), sum(not r[3] for r in hit)))
print("largest difference from the truth among those: %.2g" % max(r[6] for r in hit))
miss = [r for r in rows if r[5] >= 1e-6]
if miss:
    print("the others stop at misfits from %.3g to %.3g um; within the search limits all along" % (min(r[5] for r in miss), max(r[5] for r in miss)))

print("\nthe first start that got there, step by step")
i = hit[0][0]
x, trail = run(starts[i][3], 1500)
print("  start:", ", ".join("%s %.4g (true %.4g)" % (NAMES[k], starts[i][3][k], X0[k]) for k in range(24)))
print("  step   RMS misfit (um)   first index   screen distance")
for k, (r, t) in enumerate(trail):
    if k < 12 or k == len(trail) - 1 or k % 5 == 0:
        print("  %4d   %14.6g   %11.8f   %15.9f" % (k, r, t[15], t[18]))
