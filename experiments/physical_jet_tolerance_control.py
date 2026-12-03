"""Rigorous nonlinear cubic coefficient tolerance at one declared witness.

No optical observations, optical recovery, archive data, or random search.
The four-element radius ladder is fixed before interval evaluation and stops
at its first certificate. Exact saved rational derivatives/left inverses are
checked independently; the certificate itself permits any proposed binary C.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risley_lattice.certify_physical_jet import (
    DFT_COEFFICIENT_CAPS, interval_cubic_jet, certify_cubic_coefficient_box,
    coefficient_noise_allowance, native_radius_bounds, _IntervalJet,
)
from risley_lattice.ivx import IvDual, ilo, ihi
from risley_lattice.physical_jet import CUBIC_POWERS, physical_cubic_jet
from cubic_coefficient_rank_control import normal_odd_cubic


def _exact_inside(mid, rad, exact):
    """Compare rational truths with exact binary endpoint values."""
    low, high = ilo(mid, rad), ihi(mid, rad)
    for lo, hi, value in zip(low.flat, high.flat, np.asarray(exact, dtype=object).flat):
        value = Fraction(str(value))
        assert Fraction(float(lo)) <= value <= Fraction(float(hi)), (lo, value, hi)


def main():
    folder = ROOT / "experiments/results/quadratic_physical_2026_09_22"
    saved = json.loads((folder / "cubic_sensitivity.json").read_text(encoding="utf-8"))
    original_powers = list(map(tuple, saved["axis_coefficient_powers"]))
    permutation = [axis * 20 + original_powers.index(power)
                   for axis in range(2) for power in CUBIC_POWERS]
    rational_jacobian = sp.Matrix(saved["jacobian_exact"]).extract(permutation, range(12))
    rational_left = sp.Matrix([row["primal_left_inverse_row_exact"]
                              for row in saved["cases"][0]["bounds"]]).extract(range(12), permutation)
    assert rational_left * rational_jacobian == sp.eye(12)
    C = np.array(rational_left).astype(float)
    exact_center = [sp.Rational(v) for v in
                    ("1/10", "1/8", "-1/12", "7/5", "3/2", "8/5", "100", "6", "0", "0", "0", "0")]
    center = np.array(exact_center, dtype=float)
    rational_rounding = np.array([np.nextafter(float(abs(Fraction(str(x)) - Fraction(float(y)))), np.inf)
                                  if Fraction(str(x)) != Fraction(float(y)) else 0.
                                  for x, y in zip(exact_center, center)])
    values, powers = normal_odd_cubic(exact_center[:3], exact_center[3:6], exact_center[6], exact_center[7])
    lookup = dict(zip(powers, values))
    exact_coefficients = [[lookup.get(power, sp.S.Zero) for power in CUBIC_POWERS]] * 2
    cm, cr, jm, jr, _ = interval_cubic_jet(center, rational_rounding)
    _exact_inside(cm, cr, exact_coefficients)
    _exact_inside(jm, jr, np.array(rational_jacobian))

    # Independent formal-series reciprocal and square-root identities with
    # one uncertain shape variable: (a+u1)^(-1), sqrt(a+u1), through degree3.
    margins = []
    a = _IntervalJet.constant(IvDual.param(2., 0., 0, 12), margins)
    u = _IntervalJet.constant(0., margins)
    u.c.vm[1] = 1.
    reciprocal, root = (a + u).reciprocal(), (a + u).sqrt()
    selected = [CUBIC_POWERS.index((degree, 0, 0)) for degree in range(4)]
    inverse_values = [sp.Rational((-1)**degree, 2**(degree + 1)) for degree in range(4)]
    inverse_gradient = [sp.Rational(-(-1)**degree * (degree + 1), 2**(degree + 2)) for degree in range(4)]
    _exact_inside(reciprocal.c.vm[selected], reciprocal.c.vr[selected], inverse_values)
    _exact_inside(reciprocal.c.gm[0, selected], reciprocal.c.gr[0, selected], inverse_gradient)
    # Squaring the root returns the original truncated polynomial and its AD.
    square = root * root
    exact_square = [sp.Integer(2), sp.Integer(1)] + [sp.S.Zero] * 18
    _exact_inside(square.c.vm, square.c.vr, exact_square)
    _exact_inside(square.c.gm[0], square.c.gr[0], [1] + [0] * 19)

    # Radius construction is a proposal only. Its floating computation is
    # irrelevant to rigor: the resulting binary radii are used as exact inputs.
    noise_gains = np.abs(C) @ DFT_COEFFICIENT_CAPS
    initial_radii = .000499 * noise_gains / noise_gains[6]
    radius_ladder = (1., .25, .0625, .015625)
    ladder_results = []
    chosen = None
    for multiplier in radius_ladder:
        result = certify_cubic_coefficient_box(center, multiplier * initial_radii, left_inverse=C)
        ladder_results.append({"radius_multiplier": multiplier,
                               "weighted_contraction_upper": result["weighted_contraction_upper"],
                               "coefficient_eta_max": result["noise_allowance"]["coefficient_eta_max"],
                               "self_map_certified": result["self_map_certified"]})
        if result["self_map_certified"]:
            chosen = result
            break
    assert chosen is not None, "The declared finite radius ladder did not certify"
    radii = np.array(chosen["radii"])
    assert all(Fraction(float(bound)) < Fraction(1, 2000)
               for bound in native_radius_bounds(center, radii))
    bm, br, bjm, bjr, _ = interval_cubic_jet(center, radii)
    # These four deterministic corner comparisons are implementation checks,
    # not the proof of enclosure (which comes from interval AD containment).
    corner_checks = []
    for shift in range(4):
        sign = np.array([1. if ((index + shift) % 4) < 2 else -1. for index in range(12)])
        point = center + .875 * radii * sign
        coeff, jac = physical_cubic_jet(point, jacobian=True)
        assert np.all(coeff >= ilo(bm, br)) and np.all(coeff <= ihi(bm, br))
        assert np.all(jac >= ilo(bjm, bjr)) and np.all(jac <= ihi(bjm, bjr))
        corner_checks.append({"shift": shift, "coefficient_and_jacobian_contained": True})

    epsilon_cases = [coefficient_noise_allowance(chosen, epsilon=epsilon)
                     for epsilon in (1., .5, .25, .125, .0625)]
    assert all(case["coefficient_eta_max"] > 0 for case in epsilon_cases)
    # Separately requested, fixed startup boxes: no adaptive enlargement.
    # Their parameter radii are larger and are not precision certificates.
    broad_cases = []
    for distance_radius in (.05, .1):
        broad_radii = distance_radius * noise_gains / noise_gains[6]
        broad = certify_cubic_coefficient_box(center, broad_radii, left_inverse=C)
        broad_cases.append({"distance_radius_target_binary": distance_radius,
                            "fine_box_radius_multiplier": distance_radius / radii[6],
                            "certificate": broad,
                            "epsilon_cases": [coefficient_noise_allowance(broad, epsilon=epsilon)
                                              for epsilon in (1., .5, .25, .125, .0625)]})
    # A false proposed inverse must not be promoted merely because the center
    # coefficient mismatch is tiny; contraction must pass independently.
    refused = certify_cubic_coefficient_box(center, radii, left_inverse=np.zeros_like(C))
    assert not refused["contraction_certified"] and not refused["self_map_certified"]
    eta_over = certify_cubic_coefficient_box(center, radii, left_inverse=C,
                                            coefficient_eta=2 * epsilon_cases[0]["coefficient_eta_max"])
    assert not eta_over["self_map_certified"]
    for bad_radius in (np.zeros(12), np.r_[-1., np.ones(11)]):
        try:
            certify_cubic_coefficient_box(center, bad_radius, left_inverse=C)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid radius was accepted")

    payload = {
        "scope": "Rigorous nonlinear local coefficient fixed-point/injectivity box only. No optical records or optical recovery.",
        "rational_reference_center": list(map(str, exact_center)),
        "center_convention": "The actual certified box center is the explicitly saved binary64 center; rational-reference rounding is checked separately.",
        "rational_reference_rounding_radius": rational_rounding.tolist(),
        "source_exact_jacobian_and_left_inverse": "cubic_sensitivity.json; rows reordered to physical_jet.CUBIC_POWERS",
        "exact_left_inverse_identity_passed": True,
        "exact_rational_value_and_derivative_containment_passed": True,
        "formal_series_reciprocal_sqrt_derivative_controls_passed": True,
        "prespecified_radius_ladder": list(radius_ladder), "ladder_results": ladder_results,
        "certificate": chosen, "epsilon_cases": epsilon_cases,
        "prespecified_startup_distance_radii": [.05, .1], "startup_boxes": broad_cases,
        "deterministic_interior_checks": corner_checks,
        "negative_controls": {"zero_left_inverse_refused": True, "excess_noise_refused": True, "invalid_radii_refused": True},
        "interpretation": {
            "coefficient_data": "For |z-z0|<=cap_j*eta/epsilon^degree, x+C(z-G(x)) is a self-map contraction; z0 is the certified point-evaluation binary midpoint.",
            "compatible_data": "If z=G(x_true) for a shape inside the box, the unique fixed point equals that shape. For off-image z, only C(z-G(x))=0 is certified.",
            "native_tolerance": "Every certified shape differs from the box center by at most the saved native radii, each checked strictly below exact 1/2000. Any two shapes inside differ by strictly less than exact 0.001 in each covered native coordinate. Rotors are excluded.",
            "epsilon": "A=epsilon*alpha; the normalized cubic jet is exactly epsilon-independent. Beam and other shape radii stay fixed; wedge-angle radii decrease with epsilon.",
            "unproved_composition": "Unknown-rotor projection, physical Taylor remainder, data-derived chart entry, and full native optical recovery are separate obligations.",
        },
    }
    output = folder / "physical_jet_tolerance.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "q_upper": chosen["weighted_contraction_upper"],
                      "radii": chosen["radii"],
                      "epsilon_eta_max": [[case["epsilon"], case["coefficient_eta_max"]] for case in epsilon_cases],
                      "startup_boxes": [[case["distance_radius_target_binary"],
                                          case["certificate"]["weighted_contraction_upper"],
                                          case["certificate"]["noise_allowance"]["coefficient_eta_max"]]
                                         for case in broad_cases],
                      "all_controls_passed": True}, indent=2))


if __name__ == "__main__":
    main()
