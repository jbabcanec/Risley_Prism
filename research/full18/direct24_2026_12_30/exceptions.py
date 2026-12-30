"""How many of the 24 unknowns 23 exact spots fix locally, at special setups (50 digits).

    python -B exceptions.py PART PARTS

Rank 24 means no other setup close by gives the same spots. It says
nothing about a far-away setup.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import sys

if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)

import mpmath as mp
import numpy as np

from pathlib import Path
FULL18 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FULL18 / "recover24_2026_12_29"))
sys.path.insert(0, str(FULL18 / "audit_2026_12_29"))
from one_scan import X0
from stack import MP
from wedge import spot_wedges
import model24

mp.mp.dps = 50
STEP = mp.mpf(10) ** -30
TIMES = [mp.mpf(k) / 20 for k in range(23)]


def rank(label, x):
    cols, zero = [], []
    for j in range(24):
        y = [mp.mpf(float(v)) for v in x]
        y[j] = mp.mpc(y[j], STEP)
        col = []
        for t in TIMES:
            p = spot_wedges(y, t, ops=MP, check=False)
            col.extend([mp.im(p[0]) / STEP, mp.im(p[1]) / STEP])
        n = mp.sqrt(sum(v * v for v in col))
        if n < mp.mpf(10) ** -25:
            zero.append(j)
            cols.append([mp.mpf(0)] * len(col))
        else:
            cols.append([v / n for v in col])
    s = sorted([abs(v) for v in mp.svd_r(mp.matrix(cols).T, compute_uv=False)], reverse=True)
    r = sum(1 for v in s if v / s[0] > mp.mpf(10) ** -25)
    print("  %-66s rank %2d   smallest kept over largest %s   columns that vanish: %s   light passes: %s"
          % (label, r, mp.nstr(s[r - 1] / s[0], 3), zero, model24.is_physical(np.array(x, float))), flush=True)


def wedge_at(tilt, degrees):
    a = np.deg2rad(degrees)
    return tilt * np.cos(a), tilt * np.sin(a)


CASES = []
x = X0.copy(); CASES.append(("reference setup", x))
x = X0.copy(); x[7:9] = 0; x[13:15] = 0; CASES.append(("third prism is a flat window (both faces square to the axis)", x))
x = X0.copy(); x[3:5] = 0; x[9:11] = 0; CASES.append(("first prism is a flat window", x))
x = X0.copy(); x[3:9] = 0; CASES.append(("all three entrance faces square, rest as reference", x))
x = X0.copy(); x[15:18] = 1.515; CASES.append(("same glass in all three", x))
cat = X0.copy(); cat[3:9] = 0; cat[15:18] = 1.515
for j, angle in enumerate((10.0, -13.0, 6.0)):
    cat[9 + 2 * j: 11 + 2 * j] = wedge_at(np.tan(np.deg2rad(3 + 53 / 60)), angle)
CASES.append(("three identical catalogue wedges, 3 deg 53 min, beam off the axis", cat))
x = cat.copy(); x[20:24] = 0; CASES.append(("the same three wedges, beam exactly on the axis", x))
x = cat.copy(); x[3:5] = -cat[9:11]; x[9:11] = 0; CASES.append(("the same three wedges, first one turned round", x))
x = cat.copy(); x[0:3] = 1.0, -1.0, 2.0; CASES.append(("the same three wedges, speeds 1, -1, 2", x))

part, parts = int(sys.argv[1]), int(sys.argv[2])
for i, (label, setup) in enumerate(CASES):
    if i % parts == part:
        rank(label, setup)
