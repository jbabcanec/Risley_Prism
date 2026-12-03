"""Exact budgets for the Borsuk-Ulam fast-sampling obstruction.

The analytic existence argument is in Z_fast_sampling_obstruction.md.
Only symbolic phase values and rational inequalities are checked here.
No optical record, solver, sampled recovery trial or glass-pair search.
"""
from fractions import Fraction as F
from pathlib import Path
import json

import sympy as sp


def phase_table():
    h1, h2 = sp.symbols("h1 h2", real=True)
    root_half = sp.sqrt(2) / 2
    responses = {sp.Integer(0): 0, sp.Integer(1): h1,
                 sp.Integer(-1): -h1, root_half: h2, -root_half: -h2}
    expected = [(h1, 0), (h2, h2), (0, h1), (-h2, h2),
                (-h1, 0), (-h2, -h2), (0, -h1), (h2, -h2)]
    for k, (x, y) in enumerate(expected):
        assert responses[sp.simplify(sp.cos(sp.pi*k/4))] == x
        assert responses[sp.simplify(sp.sin(sp.pi*k/4))] == y
    assert sp.Rational(5, 2) * sp.Rational(1, 20) * 2*sp.pi == sp.pi/4
    return [[str(x), str(y)] for x, y in expected]


def main():
    relation_order = 64*3607**3
    assert relation_order == 3003436130752
    delta = F(1, 10000*relation_order**3)
    radius = F(1, 100*relation_order)
    speed_center = F(5, 2)
    max_clock_perturbation = relation_order*radius
    assert max_clock_perturbation == F(1, 100)
    assert speed_center-max_clock_perturbation > delta
    assert speed_center+radius < F(7, 2)
    assert speed_center-radius > 2

    rejected_fraction = 26*delta*relation_order**2/radius
    assert rejected_fraction == F(13, 50) < 1
    shell_count_h = sp.symbols("h", integer=True, positive=True)
    h = shell_count_h
    assert sp.expand((2*h+1)**3-(2*h-1)**3) == 24*h*h+2

    # W1: Cauchy's independent sine-tilt bound, then A_i=1/10.
    cauchy_sine_derivative = F(400)/F(31, 1900)
    assert cauchy_sine_derivative < 25000
    axis_phase_derivative = F(25000)*F(1, 10)
    assert axis_phase_derivative == 2500
    horizon = F(199, 20)
    pi_upper = F(22, 7)
    drift_upper = 3*axis_phase_derivative*2*pi_upper*radius*horizon
    eta = F(1, 10**8)
    rounding_upper = eta/2
    assert drift_upper < F(1562, 10**12)
    assert drift_upper+rounding_upper < eta

    glass_center, glass_radius = F(27, 20), F(1, 25)
    assert glass_center-glass_radius == F(131, 100) > F(13, 10)
    assert glass_center+glass_radius == F(139, 100) < F(7, 5)
    assert glass_radius > F(1, 1000)
    result = {
        "status": "PROVED_EXISTENCE_OBSTRUCTION_WITH_EXACT_BUDGET",
        "method": "Borsuk-Ulam S^2 to R^2; odd exact scalar optical response",
        "glass_pair_coordinates_computed": False,
        "synthetic_optical_record_generated": False,
        "symbolic_period_eight_record": phase_table(),
        "wedge_sines": ["1/10"]*3,
        "glass_interval": ["131/100", "139/100"],
        "glass_pair_infinity_separation": str(2*glass_radius),
        "native_minimax_error_lower_bound": str(glass_radius),
        "common_speed_center_Hz": str(speed_center),
        "speed_cube_radius_Hz": str(radius),
        "relation_order_Q": relation_order,
        "strict_speed_guard_delta_Hz": str(delta),
        "rejected_cube_volume_fraction_upper": str(rejected_fraction),
        "rationally_independent_speed_existence": True,
        "sample_count": 200, "sample_rate_Hz": 20,
        "last_sample_time_seconds": str(horizon),
        "per_rotor_per_axis_phase_derivative_upper": str(axis_phase_derivative),
        "per_system_record_drift_upper": str(drift_upper),
        "per_axis_eight_decimal_rounding_upper": str(rounding_upper),
        "combined_per_axis_input_error_upper": str(drift_upper+rounding_upper),
        "fixed_per_axis_input_allowance": str(eta),
        "target_native_error": "1/1000",
        "display_only": {
            "speed_cube_radius_Hz": float(radius),
            "record_drift_upper": float(drift_upper),
            "combined_input_error_upper": float(drift_upper+rounding_upper),
            "glass_error_lower_bound": float(glass_radius),
        },
    }
    output_path = Path("experiments/results/p3_broad_2026_09_30/fast_sampling_obstruction.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "display_only": result["display_only"],
                      "report": str(output_path)}, indent=2))


if __name__ == "__main__":
    main()
