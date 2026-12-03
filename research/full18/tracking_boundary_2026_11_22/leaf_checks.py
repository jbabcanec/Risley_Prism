"""Numerical cross-check (not a proof) of the certified two-shaft leaf bounds.

For random points inside random leaf cells, compare the interval bounds with the same
quantities computed in floating point by finite differences of the float Snell trace.
"""
import math
from fractions import Fraction as Q

import numpy as np

import pair_zone as pz
import whole_field as W
from controller import spot


def fwd(a, b):
    return np.array(spot(0.0, a, b))


def float_record(a, b):
    h = 1e-4
    E = np.eye(2)
    p = np.array([a, b])
    J = np.column_stack([(fwd(*(p + h * e)) - fwd(*(p - h * e))) / (2 * h) for e in E])
    HG = np.zeros((2, 2, 2))
    for i in range(2):
        for j in range(2):
            HG[:, i, j] = (fwd(*(p + h * E[i] + h * E[j])) - fwd(*(p + h * E[i] - h * E[j]))
                           - fwd(*(p - h * E[i] + h * E[j])) + fwd(*(p - h * E[i] - h * E[j]))) / (4 * h * h)
    DP = np.linalg.inv(J)
    y = fwd(a, b)
    Jy = np.array([-y[1], y[0]])
    out = []
    for j in range(2):
        HP = -sum(DP[j, k] * (DP.T @ HG[k] @ DP) for k in range(2))
        out.append((math.hypot(*DP[j]), abs(1 - DP[j] @ Jy), np.linalg.norm(HP, 2),
                    math.hypot(*(-HP @ Jy + np.array([-DP[j, 1], DP[j, 0]]))), abs(Jy @ HP @ Jy - DP[j] @ y)))
    return y, out


def run(leaf=Q(1, 40), samples=400, seed=1):
    cov = pz.cover(pz.Region(**W.REGION), leaf=leaf)
    rng = np.random.default_rng(seed)
    worst = 0.0
    tight = []
    for k in rng.choice(len(cov["leaves"]), size=min(samples, len(cov["leaves"])), replace=False):
        (xlo, xhi, ylo, yhi), rec = cov["leaves"][k]
        (c2, m2, w2), (c3, m3, w3) = cov["cells"][k]
        a = c2 * math.pi / 2 + float(m2) + rng.uniform(-1, 1) * float(w2)
        b = c3 * math.pi / 2 + float(m3) + rng.uniform(-1, 1) * float(w3)
        y, fl = float_record(a, b)
        assert float(xlo) - 1e-9 <= y[0] <= float(xhi) + 1e-9 and float(ylo) - 1e-9 <= y[1] <= float(yhi) + 1e-9, "spot outside its box"
        for j in range(2):
            for name, got, bound in zip(("gz", "Qg", "Hn", "Qzg", "Qgg"), fl[j], rec[j]):
                ratio = got / float(bound) if float(bound) > 0 else 0.0
                worst = max(worst, ratio)
                tight.append(ratio)
                assert got <= float(bound) * (1 + 1e-5) + 1e-7, (name, got, float(bound))
    return dict(leaves=len(cov["leaves"]), checked=len(tight), largest_float_over_bound=worst,
                median_float_over_bound=float(np.median(tight)))


if __name__ == "__main__":
    print(run())
