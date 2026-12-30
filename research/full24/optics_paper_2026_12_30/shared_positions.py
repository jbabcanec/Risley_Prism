"""Two scanners that agree at twelve consecutive exposures: distance between their spots against time.

The pair is certified in timed_positions_2026_12_30 (exposures3.json, certify_example3.log).

    python -B shared_positions.py        writes shared_positions.json
"""
import json

import gmpy2
import numpy as np

import trace
from trace import HERE

gmpy2.get_context().precision = 200


def main():
    d = json.loads((HERE.parent / "timed_positions_2026_12_30" / "exposures3.json").read_text(encoding="utf-8"))
    A, B = ([float(v) for v in d[k]] for k in ("first", "second"))
    for v in (A, B):
        v[:3] = [r / (2 * np.pi) for r in v[:3]]          # stored in radians per exposure
    A, B = np.array(A), np.array(B)
    print("setup 1:", " ".join("%.4f" % v for v in A))
    print("setup 2:", " ".join("%.4f" % v for v in B))
    t = np.round(np.arange(0, 20.0001, 0.02), 2)
    print("both physical on the whole interval:", trace.physical(A, t), trace.physical(B, t))
    P, Q = (np.array([c[:, 0] for c in trace.spots(v, t)]) for v in (A, B))
    gap = np.hypot(*(P - Q))
    whole = np.isclose(t, np.round(t))
    for k, g in zip(t[whole], gap[whole]):
        print("   exposure %2d   distance %.3e" % (k, g))
    inside = (t > 0) & (t < 11)
    print("largest distance between exposures 0 and 11: %.3e" % gap[inside].max())
    print("extent of the scan: %.2f" % np.abs(P).max())
    trace.save("shared_positions.json", dict(t=t.tolist(), distance=gap.tolist(), path1=P.tolist(), path2=Q.tolist(), first=A.tolist(), second=B.tolist()))


if __name__ == "__main__":
    main()
