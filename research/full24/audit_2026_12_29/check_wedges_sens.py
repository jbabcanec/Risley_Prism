"""Sensitivity of the record to the 24 unknowns of three general wedges.

Units: 1 Hz, slope of 1 degree (0.017455) for every face slope and for the
launch slopes, 0.01 of index, 1 mm. Record in micrometres over sqrt(2m), as in
Eq. (16) of the manuscript. Setup: the Figure 8 values with the first face of
every prism square to the axis, then the same wedges tilted in their mounts.
"""
import cmath
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sensitivity import reference, CX
from wedge import spot_wedges, from_word, NAMES

DEG = math.tan(math.radians(1.0))
UNIT = np.r_[np.ones(3), DEG * np.ones(12), 0.01 * np.ones(3), 1, 1, DEG, DEG, 1, 1]


def jac(W, m, s=20.0, cols=range(24)):
    times = [k / s for k in range(m)]
    step = 1e-20
    out = []
    for j in cols:
        y = [complex(v) for v in W]
        y[j] += 1j * step * UNIT[j]
        col = []
        for t in times:
            p = spot_wedges(y, t, ops=CX, check=False)
            col.extend([p[0].imag / step, p[1].imag / step])
        out.append(col)
    return np.array(out).T * 1000 / math.sqrt(2 * m)


def show(v, names):
    order = np.argsort(-np.abs(v))[:5]
    return ", ".join(f"{names[i]} {v[i]:+.2f}" for i in order)


def report(label, W, m):
    J = jac(W, m)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    print(f"{label}, m = {m}")
    print("   singular values:", " ".join(f"{x:.3g}" for x in S))
    for k in (23, 22, 21):
        print(f"   direction {k + 1} ({S[k]:.3g} um/unit): {show(Vt[k], NAMES)}")
    # the 18 unknowns of the manuscript are the columns other than the entrance slopes
    keep = [j for j in range(24) if not 3 <= j < 9]
    S18 = np.linalg.svd(J[:, keep], compute_uv=False)
    print(f"   with the six entrance slopes held at their true values: smallest {S18[-1]:.3g} um/unit")
    return S


par = reference()
W0 = from_word(list(par), "FFF")
for m in (30, 200):
    report("Figure 8 wedges, first faces square (unknown to the fit)", W0, m)

W1 = list(W0)
tilts = [(0.5, 40.0), (0.3, 200.0), (0.8, -75.0)]          # mount tilt in degrees and its azimuth
for j, (deg, az) in enumerate(tilts):
    c = math.tan(math.radians(deg))
    cx, cy = c * math.cos(math.radians(az)), c * math.sin(math.radians(az))
    W1[3 + 2 * j] += cx
    W1[4 + 2 * j] += cy
    W1[9 + 2 * j] += cx
    W1[10 + 2 * j] += cy
report("Same wedges tilted in their mounts by 0.5, 0.3 and 0.8 degrees", W1, 200)

W2 = list(W0)
for j in range(3):                                           # isosceles: half the wedge on each face
    ux, uy = W0[9 + 2 * j], W0[10 + 2 * j]
    W2[3 + 2 * j], W2[4 + 2 * j] = -ux / 2, -uy / 2
    W2[9 + 2 * j], W2[10 + 2 * j] = ux / 2, uy / 2
report("Same wedge angles split equally between the two faces", W2, 200)
