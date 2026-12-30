"""Rebuild the blind demonstration input by a separate 3D vector-Snell trace."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "certificate_engine"))
from independent_reference import trace_point


def main():
    chart = {"r1": "1/20", "r2": "1/16", "r3": "1/24", "n1": "7/5", "n2": "3/2", "n3": "8/5",
             "tx": 0, "ty": 0, "bx": "-7/15", "by": "5/8", "g": 7, "d": "1307/12"}
    chart.update({f"v{j}": "-1/8" for j in (1, 2, 3)})
    chart.update({f"p{j}": "1/21" for j in (1, 2, 3)})
    trace = trace_point(chart, bits=140)
    rows = []
    for k, point in enumerate(trace["screen"]):
        row = []
        for axis, value in enumerate(point):
            center = (value.lo + value.hi)/2
            noise = Q(((7*k + 3*axis) % 19)-9, 3_000_000)
            obs = Q(round(10**7*(center+noise)), 10**7)
            assert max(abs(obs-value.lo), abs(obs-value.hi)) < Q(1, 100000)
            row.append(str(obs))
        rows.append(row)
    data = {"model": "coupled_vector_snell_three_prism",
            "observation_error_per_coordinate_exact": "1/100000",
            "timestamps": [str(Q(k, 20)) for k in range(200)], "observations": rows}
    path = HERE / "corotation_scan.json"
    path.write_bytes((json.dumps(data, indent=2)+"\n").encode("utf-8"))
    print(f"Wrote {len(rows)} independently traced positions to {path.name}")


if __name__ == "__main__":
    main()
