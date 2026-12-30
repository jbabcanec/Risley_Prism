"""Chains of one and two general wedges: is the record locally one-to-one?

The stripping argument (remove the last prism by continuing its angle to
imaginary infinity) leads from three wedges to two, to one, to the bare beam.
This script checks that the shorter chains are themselves locally determined,
which the way back up needs. Removed prisms are air (index one, zero slopes).
30 exposures at 20 samples/s, 50 digits, normalized columns.
"""
import random
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wedges import draw_general, physical, jacobian, normalized, svals

mp.mp.dps = 50


def report(label, W, cols):
    def fun(v):
        X = [mp.mpf(x) for x in W]
        for c, val in zip(cols, v):
            X[c] = val
        return X
    J = jacobian(fun, [W[c] for c in cols])
    s = svals(normalized(J))
    rank = sum(1 for x in s if x / s[0] > mp.mpf(10) ** -35)
    print(f"{label:58s} rank {rank}/{len(cols)}   two smallest ratios {mp.nstr(s[-2] / s[0], 3)}  {mp.nstr(s[-1] / s[0], 3)}")


rng = random.Random(5)
for trial in range(2):
    while True:
        W = draw_general(rng)
        if physical(W):
            break
    one = list(W)
    for j in (1, 2):
        one[15 + j] = 1.0
        one[3 + 2 * j] = one[4 + 2 * j] = one[9 + 2 * j] = one[10 + 2 * j] = 0.0
    # one wedge: rate, four slopes, index, distance to screen, launch (4)
    report(f"one general wedge, setup {trial + 1}", one, [0, 3, 4, 9, 10, 15, 18, 20, 21, 22, 23])
    # the same wedge with its first face square and known to be square
    sq = list(one)
    sq[9], sq[10] = one[9] - one[3], one[10] - one[4]
    sq[3] = sq[4] = 0.0
    report("  first face square and assumed square (manuscript model)", sq, [0, 9, 10, 15, 18, 20, 21, 22, 23])
    report("  first face square, not assumed", sq, [0, 3, 4, 9, 10, 15, 18, 20, 21, 22, 23])
    two = list(W)
    two[17] = 1.0
    two[7] = two[8] = two[13] = two[14] = 0.0
    # two wedges: two rates, eight slopes, two indices, gap, distance, launch
    report(f"two general wedges, setup {trial + 1}", two, [0, 1, 3, 4, 5, 6, 9, 10, 11, 12, 15, 16, 18, 19, 20, 21, 22, 23])
