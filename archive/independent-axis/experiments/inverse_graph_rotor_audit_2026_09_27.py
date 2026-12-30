"""Independent exact small-input audit of the rotor disk solver.

Reference enumerates every feasible edge foot and vertex; it does not use
the incremental projection or its multiplier construction. No optical inputs.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT/"risley_lattice/rotor_disk_feasibility.py"
spec = importlib.util.spec_from_file_location("rotor_disk_audit_target", TARGET)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def reference_minimum_squared_norm(rows):
    candidates = [(F(0), F(0))]
    for a, b, c in rows:
        norm = a*a+b*b
        if norm:
            candidates.append((F(c*a, norm), F(c*b, norm)))
    for i, (a, b, c) in enumerate(rows):
        for d, e, f in rows[:i]:
            det = a*e-b*d
            if det:
                candidates.append((F(c*e-b*f, det), F(a*f-c*d, det)))
    feasible = [x*x+y*y for x, y in candidates
                if all(a*x+b*y <= c for a, b, c in rows)]
    return min(feasible) if feasible else None


def main():
    alphabet = list(product((-1, 0, 1), repeat=3))
    checked = feasible = excluded = 0
    radius_values = (F(0), F(1, 2), F(2))
    support_max = 0
    for rows in product(alphabet, repeat=3):
        best = reference_minimum_squared_norm(rows)
        for radius2 in radius_values:
            result = module.solve_disk(rows, radius2)
            expected = best is not None and best <= radius2
            assert result["feasible"] == expected, (rows, radius2, result, best)
            cert = result["certificate"]
            assert module.verify_certificate(rows, radius2, cert)
            if expected:
                point = cert["point"]
                assert point[0]**2+point[1]**2 == best
                feasible += 1
            else:
                support_max = max(support_max, len(cert["multipliers"]))
                excluded += 1
            checked += 1

    bad_certificates = [
        {"kind": "feasible", "point": (2, 0)},
        {"kind": "feasible", "point": (F(0),)},
        {"kind": "disk_exclusion", "multipliers": ((0, -1),)},
        {"kind": "disk_exclusion", "multipliers": ((0, 1), (0, 1))},
        {"kind": "halfplane_exclusion", "multipliers": ((0, 1),)},
        {"kind": "disk_exclusion", "multipliers": ((True, 1),)},
        {"kind": "disk_exclusion", "multipliers": ((0, 1.0),)},
        {"kind": "disk_exclusion", "multipliers": ((3, 1),)},
    ]
    rows = ((1, 0, 1),)
    assert all(not module.verify_certificate(rows, F(1), c) for c in bad_certificates)
    # Strict separation must reject an exact tangent, even if all arithmetic
    # coefficients are valid and the normal points away from the origin.
    assert not module.verify_certificate(((-1, 0, -1),), F(1),
        {"kind": "disk_exclusion", "multipliers": ((0, F(1)),)})
    output = ROOT/"experiments/results/constructive_turbo_2026_09_27/inverse_graph_rotor_audit.json"
    report = {
        "status": "PASS",
        "independent_reference": "all feasible rational line feet and pairwise vertices",
        "all_ordered_length3_sequences_over_27_integer_rows": True,
        "squared_radii": [str(x) for x in radius_values],
        "comparisons": checked,
        "feasible": feasible,
        "excluded": excluded,
        "maximum_exclusion_support": support_max,
        "invalid_or_tangent_certificates_rejected": len(bad_certificates)+1,
        "optical_evaluations": 0,
        "target_sha256": hashlib.sha256(TARGET.read_bytes()).hexdigest(),
        "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
