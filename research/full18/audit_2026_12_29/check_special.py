"""Rank of the 17-exposure Jacobian on physically natural special families.

Generic identification leaves out a lower-dimensional exceptional set. This
script asks which familiar operating conditions lie inside it, by computing
the rank of the Jacobian (60 digits, normalized columns) at the Figure 8
scanner modified as stated. A ratio near 1e-60 is an exact rank loss.
Orientation FFF unless stated.
"""
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sensitivity import reference
from check_rank import jacobian, normalized, svals

mp.mp.dps = 60
times = [mp.mpf(k) / 20 for k in range(17)]


def report(label, par, orient="FFF"):
    J = jacobian(list(par), times, orient)
    s = svals(normalized(J))
    ratios = [s[k] / s[0] for k in (14, 15, 16, 17)]
    rank = sum(1 for x in s if x / s[0] > mp.mpf(10) ** -40)
    print(f"{label:58s} rank {rank}   s15..s18 over s1: " + "  ".join(mp.nstr(r, 3) for r in ratios))


base = reference()
report("Figure 8 scanner (generic)", base)

p = base.copy(); p[1] = p[0]
report("equal rates N1 = N2", p)
p = base.copy(); p[2] = p[1]
report("equal rates N2 = N3", p)
p = base.copy(); p[1] = p[0]; p[2] = p[0]
report("all three rates equal", p)
p = base.copy(); p[1] = -p[0]
report("counter-rotating pair N2 = -N1", p)
p = base.copy(); p[2] = 0.0
report("third rotor stationary N3 = 0", p)
p = base.copy(); p[0] = 0.0
report("first rotor stationary N1 = 0", p)
p = base.copy(); p[1] = 2 * p[0]
report("commensurate rates N2 = 2 N1", p)
p = base.copy(); p[0], p[1], p[2] = 1.0, 2.0, 3.0
report("rates 1, 2, 3 Hz (closed curve, period 1 s = 20 ticks)", p)
p = base.copy(); p[0], p[1], p[2] = 5.0, 10.0, -5.0
report("rates 5, 10, -5 Hz at 20 samples/s (4-tick period)", p)
p = base.copy(); p[14] = p[15] = p[16] = p[17] = 0.0
report("aligned beam on the axis", p)
report("aligned beam, first prism reversed (TFF)", p, "TFF")
p = base.copy(); p[16] = p[17] = 0.0
p[16], p[17] = -6 * float(mp.tan(base[14])), -6 * float(mp.tan(base[15]))
report("tilted beam aimed at the first vertex (p0 = 0)", p)
p = base.copy(); p[14] = p[15] = 0.0
report("beam parallel to the axis, offset (2, -3) mm", p)
p = base.copy(); p[9] = p[10] = p[11] = 1.5
report("equal indices 1.5", p)
p = base.copy(); p[3] = p[4] = p[5] = base[3]
report("equal wedge angles 12 deg", p)
p = base.copy(); p[9] = p[10] = p[11] = 1.5; p[3] = p[4] = p[5] = base[3]
report("three identical prisms", p)
