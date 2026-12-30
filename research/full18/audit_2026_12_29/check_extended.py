"""Rank when the two air gaps differ and when thicknesses are unknown.

The 18-parameter model assumes one common gap and prescribed thicknesses.
Extended vector: the 18 parameters, then g2 (second air gap), then h1, h2, h3.
The first gap is entry 13. Twenty-four exposures at 20 samples/s, 60 digits,
normalized columns. A ratio near 1e-60 marks an exact rank loss.
"""
import itertools
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sensitivity import reference
from check_rank import normalized, svals
from stack import spot, MP

mp.mp.dps = 60
STEP = mp.mpf(10) ** -30
M = 24
times = [mp.mpf(k) / 20 for k in range(M)]


def spot_ext(x, t, orient):
    par = x[:18]
    return spot(par, t, orient, h=(x[19], x[20], x[21]), L0=6, ops=MP, check=False,
                gaps=(x[13], x[18]))


def jacobian(x0, cols, orient):
    x = [mp.mpf(v) for v in x0]
    out = []
    for j in cols:
        y = list(x)
        y[j] = mp.mpc(x[j], STEP)
        col = []
        for t in times:
            p = spot_ext(y, t, orient)
            col.extend([mp.im(p[0]) / STEP, mp.im(p[1]) / STEP])
        out.append(col)
    return mp.matrix(out).T


base = list(reference()) + [5.5, 3.0, 3.4, 2.7]        # g1 = 8 (entry 13), g2 = 5.5, h = 3.0, 3.4, 2.7
SETS = {
    "18 published parameters": list(range(18)),
    "19: two separate gaps": list(range(19)),
    "21: common gap, three thicknesses": list(range(18)) + [19, 20, 21],
    "22: two gaps, three thicknesses": list(range(22)),
}
print("word   parameter set                               rank / columns   two smallest ratios")
for orient in ("FFF", "TFF", "FTF", "FFT", "TTT"):
    for name, cols in SETS.items():
        J = jacobian(base, cols, orient)
        s = svals(normalized(J))
        rank = sum(1 for v in s if v / s[0] > mp.mpf(10) ** -40)
        print(f"{orient}    {name:42s}  {rank:2d} / {len(cols):2d}        "
              f"{mp.nstr(s[-2] / s[0], 3)}  {mp.nstr(s[-1] / s[0], 3)}")
