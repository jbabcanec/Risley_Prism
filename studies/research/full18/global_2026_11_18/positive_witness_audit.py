"""Independently trace two distant systems from the co-rotation NO certificate.

This uses the archived 3D ray/plane reference at two exact rational points.
It does not import the fitting, harmonic, or meridional propagation code.
"""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "certificate_engine"))
from independent_reference import trace_point
from interval import tan_pi_fraction


def check():
    scan = json.loads((HERE / "corotation_scan.json").read_text(encoding="utf8"))
    candidate = json.loads((HERE / "corotation_witness.json").read_text(encoding="utf8"))
    proposal = candidate["proposal"]
    allowance = Q(scan["observation_error_per_coordinate_exact"])
    assert scan["model"] == "coupled_vector_snell_three_prism"
    assert list(map(Q, scan["timestamps"])) == [Q(k, 20) for k in range(200)]
    assert len(scan["observations"]) == 200
    chart = {
        "r1": "1/20", "r2": "1/16", "r3": "1/24",
        "n1": "7/5", "n2": "3/2", "n3": "8/5", "tx": 0, "ty": 0,
        "bx": proposal["b_x"], "by": proposal["b_y"],
    }
    assert max(abs(Q(chart[k])) for k in ("bx", "by")) <= 5
    for j in (1, 2, 3):
        chart[f"p{j}"] = proposal["phase_chart"]
        chart[f"v{j}"] = proposal["speed_chart"]
        assert abs(Q(chart[f"r{j}"])) < tan_pi_fraction(1, 10, bits=132).lo
        assert abs(Q(chart[f"p{j}"])) < tan_pi_fraction(1, 20, bits=132).lo
        assert abs(Q(chart[f"v{j}"])) < tan_pi_fraction(7, 40, bits=132).lo
        assert Q(13, 10) <= Q(chart[f"n{j}"]) <= Q(9, 5)
    distances = []
    results = []
    for gap in (3, 13):
        lo, hi = map(Q, candidate["endpoint_distance_enclosures"][f"gap_{gap}"])
        distance = (lo + hi) / 2
        assert 50 <= distance <= 200 and lo <= distance <= hi
        distances.append(distance)
        trace = trace_point(dict(chart, g=gap, d=distance), bits=132)
        residual = max(
            abs(endpoint-Q(observed))
            for output, row in zip(trace["screen"], scan["observations"], strict=True)
            for box, observed in zip(output, row, strict=True)
            for endpoint in (box.lo, box.hi)
        )
        least_guard = min(trace["minimum_strict_lower_bounds"].values())
        assert least_guard > 0 and residual < allowance
        results.append({"gap": gap, "distance": str(distance),
                        "maximum_coordinate_residual_upper": str(residual),
                        "minimum_strict_guard_lower": str(least_guard),
                        "display_maximum_residual_upper": float(residual)})
    assert distances[0]-distances[1] > 8
    return {"verified": True, "epsilon": str(allowance), "systems": results,
            "gap_separation": "10", "distance_separation": str(distances[0]-distances[1])}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
