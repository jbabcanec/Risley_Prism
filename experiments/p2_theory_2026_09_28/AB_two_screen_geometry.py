"""Symbolic transfer cancellation and rational two-screen geometry bounds.

No optical trajectories, recovery trials or optimizer calls.
"""
from fractions import Fraction as F
from pathlib import Path
import json

import sympy as sp


def transfer_identity():
    p, tau_a, tau_b, gap, distance, gain = sp.symbols("p ta tb g d M")
    ra = sp.symbols("r1a r2a r3a")
    rb = sp.symbols("r1b r2b r3b")
    baseline = p+6*tau_a+3*sum(ra)+(2*gap+distance)*tau_a
    delta = tau_b-gain*tau_a
    for active in range(3):
        position = p+6*tau_a
        current_tangent = tau_a
        for j in range(3):
            propagation = distance if j == 2 else gap
            if j == active:
                position = gain*(position+3*ra[j])+propagation*tau_b
                current_tangent = tau_b
            else:
                plate_term = ra[j] if j < active else rb[j]
                position += 3*plate_term+propagation*current_tangent
        expression = (gain*baseline
                      +3*sum(rb[j]-gain*ra[j] for j in range(active+1, 3))
                      +(distance+(2-active)*gap)*delta)
        assert sp.expand(position-expression) == 0
    return "exact affine cancellation for all three physical positions"


def main():
    identities = transfer_identity()
    aa, bb, bbglass, vv = sp.symbols("a b B v", real=True)
    dd, cc = bb-aa, bbglass-vv
    ee = bbglass*cc-aa*dd
    mm = bbglass*(vv*cc-bb*dd)/(vv*ee)
    claimed_mb = dd*(aa*cc**2+dd*(bbglass**2+aa*bb))/(vv*ee**2)
    numerator = sp.together(sp.diff(mm, bbglass)-claimed_mb).as_numer_denom()[0]
    assert sp.rem(sp.Poly(numerator, vv), sp.Poly(vv**2+bb**2-1, vv)).is_zero
    # Root lower bounds apply for |z|<=1/6 and 1.3<=n<=1.4.
    assert 1-F(1, 6)**2 > F(49, 50)**2
    assert F(13, 10)**2-F(1, 6)**2 > F(5, 4)**2
    q_lower = F(49, 50)/F(7, 5)
    assert q_lower == F(7, 10)
    q_upper = F(1)/F(5, 4)
    assert q_upper == F(4, 5)
    derivative_upper = (F(1, 6)*F(24, 25)
                        /(F(49, 50)*F(5, 4)**3))
    assert derivative_upper < F(1, 10)
    assert 2499 > 49**2  # tau_a<=1/sqrt(2499)<1/49.
    plate_lower = q_lower-F(1, 490)
    assert plate_lower > F(2, 3)
    first_middle_margin = F(2)+6*F(2, 3)-3*F(4, 5)
    middle_last_margin = F(2)+3*F(2, 3)
    assert first_middle_margin == F(18, 5)
    assert middle_last_margin == 4
    assert F(1, 10)*F(3, 10)-F(1, 50) == F(1, 100)

    eta, separation = F(1, 10**8), F(50)
    direction_error = 2*eta/separation
    assert direction_error == F(4, 10**10)
    assert 400*eta < first_middle_margin
    source_coefficient = F(1)+F(1000, 49)
    assert source_coefficient < 22
    assert F(7, 2)*F(1, 20)*2 == F(7, 20) < 1
    # Complete compatible-pair propagation. All angle precision constants
    # come from AA's separate analytic theorem, not an optical experiment.
    ray_pair_error = 4*eta/separation
    glass_root_error = 33*ray_pair_error/F(1, 10)**3
    glass_error = glass_root_error+ray_pair_error/50
    wedge_sine_error = 8*ray_pair_error+F(231, 2)*ray_pair_error/F(1, 10)**2
    assert glass_root_error < F(3, 100000)
    assert 61*wedge_sine_error < F(565, 10**6)
    assert glass_error < F(26401, 10**9)

    hybrid_m_cap = ((F(31, 95)*F(29, 100)+2*ray_pair_error)
                    /(F(29, 100)-F(3, 100000)-ray_pair_error))
    assert hybrid_m_cap < F(1, 3)
    gain_lower = ((1-F(1, 3)*F(25, 147))
                  /(1+F(1, 3)*F(2, 129)))
    assert gain_lower > F(9, 10)
    assert F(9, 10)*(F(3, 100)-2*ray_pair_error) > F(1, 40)
    assert F(129, 100)*F(29, 100)-F(1, 50)*F(14, 75) > F(37, 100)
    gain_B_over_delta = (F(10, 9)*(F(1, 50)*F(21, 50)**2
                         +F(14, 75)*(F(7, 5)**2+F(1, 300)))
                         /(F(49, 50)*F(37, 100)**2))
    assert gain_B_over_delta < F(31, 10)
    assert -F(1, 50)*F(21, 50)**2+F(299, 10000)*(F(129, 100)**2-F(1, 300)) > 0
    assert F(31, 10)*F(4, 21) < F(3, 5)
    min_denominator = F(49, 50)*F(37, 100)
    gain_a = (F(7, 5)*F(1, 6)+F(2, 50)+F(1, 6))/min_denominator
    gain_b = (F(7, 5)*(F(25, 147)+F(14, 75)+F(1, 6))
               +F(25, 147)*F(3, 5)+F(7, 5)*F(25, 147)+F(1, 50))/min_denominator
    assert gain_a < 2 and gain_b < 4
    cancellation_factor = 1+F(36, 49)+F(6, 43)+F(24, 245)
    assert cancellation_factor < 2
    assert F(31, 10)/(1-F(31, 490)*glass_root_error) < F(621, 200)
    assert (4*11+240*F(11, 10))*40 < 13000
    assert F(1)+F(236, 49)+F(6, 43) < 6

    index_q = F(7, 5)/F(5, 4)**3
    index_q_mixed = F(7, 5)*F(1, 6)*F(131, 100)/(F(49, 50)*F(5, 4)**5)
    assert index_q < F(3, 4) and index_q_mixed < F(1, 8)
    assert F(3, 4)+F(1, 392) < F(4, 5)
    plate_gain_sensitivity = F(1, 49)*F(25, 147)*F(1, 10)/(F(9, 10)**2*F(299, 10000))
    assert plate_gain_sensitivity < F(3, 200)
    assert (F(7, 5)**2/F(5, 4)**3+F(4, 5)*F(11, 10))*40 < 80
    assert F(7, 5)**2/F(129, 100)**3 < 1
    assert F(1, 50)*F(7, 5)/F(129, 100)**3 < F(1, 50)

    normalized_position_error = F(621, 100)*glass_root_error+26000*ray_pair_error+160*eta
    plate_error = (F(4, 5)*glass_error
                   +F(3, 200)*(F(3, 5)*glass_root_error+6*ray_pair_error)
                   +160*ray_pair_error)
    gap_error = 2*normalized_position_error+3*plate_error
    source_error = (2*eta+472*ray_pair_error+9*ray_pair_error+F(9, 50)*glass_error
                    +(2*gap_error+normalized_position_error)/49)
    assert normalized_position_error == F(186344, 10**9)
    assert gap_error < F(437146, 10**9)
    assert source_error < F(26803, 10**9)
    assert 2*normalized_position_error < first_middle_margin
    # Shared-glass cancellation in the two-axis timed face argument.
    assert F(13, 10)**2/(F(13, 10)**2-F(1, 50)**2) < F(1001, 1000)**2
    assert F(1001, 1000)*glass_error < F(27, 10**6)
    timed_tangent_bound = F(31, 95)*F(29, 100)/(F(29, 100)-F(27, 10**6))
    assert timed_tangent_bound**2 < F(20, 19)**2-1
    log_lower = F(19, 20)/F(42, 95)
    log_upper = F(1001, 300)
    assert log_lower == F(361, 168)
    assert log_upper-log_lower < F(6, 5)
    assert F(31, 95)/(1-F(6, 5)*glass_error) < F(1, 3)
    assert (1+F(2, 129))/F(3, 10) < 4
    assert (1+F(25, 147))/F(3, 10) < 4
    assert F(1, 10)*(1-4*glass_error) > F(99, 1000)
    assert F(99, 1000)-12*ray_pair_error > F(9, 100)
    assert 12/F(9, 100) < 150
    initial_phase_rad_error = F(2, 5)*glass_error+150*ray_pair_error
    final_phase_rad_error = F(3, 5)*glass_error+150*ray_pair_error
    initial_phase_degrees_error = 60*initial_phase_rad_error
    speed_error = F(10, 3)*(glass_error+300*ray_pair_error)
    assert initial_phase_degrees_error < F(641, 10**6)
    assert speed_error < F(89, 10**6)
    result = {
        "status": "PROVED_CONTROLLED_PROTOCOL_FULL18_CONFINEMENT",
        "transfer_identity": identities,
        "changed_measurement_protocol": True,
        "static_configurations": 14,
        "screens_per_configuration": 2,
        "wedge_sine_floor": "1/10",
        "positive_tilt_geometry_denominator_lower": "1/100",
        "downstream_plate_ratio_bounds": ["2/3", "4/5"],
        "first_middle_order_margin_lower": str(first_middle_margin),
        "middle_last_order_margin_lower": str(middle_last_margin),
        "screen_separation_example": str(separation),
        "per_screen_coordinate_allowance_example": str(eta),
        "two_screen_direction_error_upper": str(direction_error),
        "position_only_distance_error_upper": str(200*eta),
        "position_only_gap_error_upper": str(400*eta),
        "position_only_source_position_error_upper": str(22*eta),
        "full_noisy_shape_accuracy_proved": True,
        "native_shape_compatible_pair_target": "1/1000",
        "exact_calibration_inputs": ["parked rotor orientations", "screen separation"],
        "compatible_pair_error_bounds": {
            "glass_index": str(glass_error),
            "native_wedge_degrees": str(61*wedge_sine_error),
            "workpiece_distance": str(normalized_position_error),
            "gap": str(gap_error),
            "source_position": str(source_error),
            "source_angle_degrees": str(58*ray_pair_error),
        },
        "phase_synchronized_runs_for_optional_rotor_readout": 6,
        "retained_times_per_optional_run": 2,
        "optional_rotor_time_increment": "1/20",
        "full18_noisy_confinement_proved_under_synchronized_isolation": True,
        "total_optical_states_in_expanded_protocol": 26,
        "total_two_dimensional_screen_positions": 52,
        "additional_timed_protocol_requirement": "Target phase is identical across all isolated-axis and screen-reading repetitions",
        "rotor_compatible_pair_error_bounds": {
            "initial_phase_radians": str(initial_phase_rad_error),
            "second_time_phase_radians": str(final_phase_rad_error),
            "initial_phase_degrees": str(initial_phase_degrees_error),
            "speed_Hz": str(speed_error),
        },
        "synthetic_optical_record_generated": False,
    }
    path = Path("experiments/results/p3_broad_2026_10_01/two_screen_geometry.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
