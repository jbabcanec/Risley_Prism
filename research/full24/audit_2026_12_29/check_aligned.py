"""Aligned beam: a ray along the rotation axis through the first vertex.

For the FFF order the first prism then acts only through its deviation, so its
index and wedge angle cannot be separated. This script prints the two smallest
singular values of the scaled 200-exposure Jacobian (units of Eq. 16) for each
orientation as the beam approaches the axis, and the exact rank at 60 digits
on the axis itself for 17 exposures.
"""
import itertools
import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sensitivity import reference, spectrum, NAMES
from check_rank import jacobian, normalized, svals

ORIENTS = ["".join(p) for p in itertools.product("FT", repeat=3)]
base = reference()

print("Scaled Jacobian, m = 200. Beam offset and tilt multiplied by f.")
print("orient   f=1 (s17, s18)        f=0.1               f=0.01              f=0 (on axis)")
for o in ORIENTS:
    row = []
    for f in (1.0, 0.1, 0.01, 0.0):
        p = base.copy()
        for i in (14, 15, 16, 17):
            p[i] = base[i] * f
        # reference plane at the first vertex, so f = 0 is exactly on axis
        S, Vt = spectrum(p, 200, orient=o, L0=0.0)
        row.append(f"{S[16]:.3g}, {S[17]:.3g}")
    print(f"{o}     " + "      ".join(f"{r:>16s}" for r in row))

print()
print("Exact-rank check on the axis, 17 exposures, 60 digits. Ratios of normalized singular values.")
mp.mp.dps = 60
times = [mp.mpf(k) / 20 for k in range(17)]
p = base.copy()
for i in (14, 15, 16, 17):
    p[i] = 0.0
for o in ORIENTS:
    J = jacobian(list(p), times, o)
    s = svals(normalized(J))
    print(f"{o}   s17/s1 {mp.nstr(s[16] / s[0], 4)}   s18/s1 {mp.nstr(s[17] / s[0], 4)}")
