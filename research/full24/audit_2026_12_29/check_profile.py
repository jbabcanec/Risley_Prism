"""How far can one parameter move while the record stays within a tolerance?

Fixed scanner: Figure 8 of the manuscript with A = 10 degrees, FFF order,
200 exact positions at 20 samples/s. For a list of shifts of the first glass
index, the other 17 parameters are re-fitted by least squares, starting from
the previous solution (continuation). The printed numbers are the RMS and the
largest coordinate difference, in micrometres, between the exact record and
the record of the shifted scanner.

Every row is an explicit scanner, so the row proves that the stated index
shift is compatible with the stated tolerance. The rows are lower bounds on
the uncertainty. They are not upper bounds, because a better compensating
fit may exist. One scanner, one direction: this is an illustration of the
size of the effect and it is not a survey.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sensitivity import reference, CX, SCALE, NAMES
from stack import spot, Unphysical

M = 200
TIMES = [k / 20 for k in range(M)]
FIX = 9            # index of n1 in the parameter vector
FREE = [j for j in range(18) if j != FIX]


def record(par, check=False):
    out = []
    for t in TIMES:
        p = spot(list(par), t, "FFF", check=check)
        out.extend(p)
    return np.array(out) * 1000.0          # micrometres


def jac_free(par):
    step = 1e-20
    cols = []
    for j in FREE:
        y = [complex(v) for v in par]
        y[j] += 1j * step * SCALE[j]
        col = []
        for t in TIMES:
            p = spot(y, t, "FFF", ops=CX, check=False)
            col.extend([p[0].imag / step, p[1].imag / step])
        cols.append(col)
    return np.array(cols).T * 1000.0


base = reference()
target = record(base, check=True)


def fit(start, n1):
    def unpack(v):
        par = np.array(start, dtype=float)
        par[FIX] = n1
        par[FREE] = start[FREE] + v * SCALE[FREE]
        return par

    def res(v):
        try:
            return record(unpack(v), check=True) - target
        except Unphysical:
            return np.full(2 * M, 1e6)

    sol = least_squares(res, np.zeros(17), jac=lambda v: jac_free(unpack(v)),
                        method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=60)
    par = unpack(sol.x)
    r = record(par, check=True) - target
    return par, math.sqrt(np.mean(r * r)), np.abs(r).max()


print("shift of n1    RMS (um)   max (um)   alpha1 (deg)   n2        n3        d (mm)     g (mm)")
for sign in (+1, -1):
    par = base.copy()
    for shift in (0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20):
        try:
            par, rms, mx = fit(par, base[FIX] + sign * shift)
        except Exception as exc:                      # report and stop this branch
            print(f"{sign * shift:+.3f}   stopped: {exc}")
            break
        print(f"{sign * shift:+.3f}        {rms:9.4f}  {mx:9.4f}   {math.degrees(par[3]):9.4f}"
              f"     {par[10]:.5f}   {par[11]:.5f}   {par[12]:9.4f}  {par[13]:8.4f}", flush=True)
