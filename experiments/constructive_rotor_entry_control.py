"""Finite rotor-entry certificates and nonoptical polynomial controls.

Physical work evaluates coefficient/interval envelopes only. The two scan
arrays below are explicitly algebraic multitone/polynomial diagnostics.
Their binary64 execution is not promoted to the high-precision certificate.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from risley_lattice.constructive_rotor_entry import (
    entry_constants_certificate, physical_leading_envelope, certify_rotor_entry,
    refinement_transfer, data_only_numeric_rotors, REFINEMENT_RADIUS)
from risley_lattice.constructive_rotor_tolerances import serializable


def main():
    constants = entry_constants_certificate()
    source = ROOT/"experiments/results/constructive_tolerances_2026_09_22/preseed_entry.json"
    family = json.loads(source.read_text(encoding="utf-8"))["family"]
    cases = []
    for exponent in (20, 24):
        envelope = physical_leading_envelope(family["center"], family["inner_radii"],
                                              2.**-exponent, per_axis_noise=F(1, 10**40))
        certificate = certify_rotor_entry(envelope)
        assert certificate["certified"]
        delta = F(envelope["refinement_normalized_trace_error_upper"])
        transfer = refinement_transfer(normalized_record_error=delta,
            iterations=certificate["refinement_iterations"],
            each_update_error=delta/100, normalized_coefficient_error=delta,
            phase_evaluation_error=delta)
        assert transfer["frequency_error_l2_upper"] < F(3, 2)*delta
        assert transfer["origin_phase_error_rad_upper"] < 2000*delta
        assert transfer["midpoint_phase_error_rad_upper"] < 2048*delta
        assert transfer["weighted_rotor_error_upper"] < 2112*delta
        cases.append(dict(epsilon_exponent=exponent, envelope=envelope,
                          certificate=certificate, finite_transfer=transfer))

    # Generic perturbations include the records produced by subtracting an
    # estimated optical tail. The proof does not require a physical residual.
    delta = F(1, 10**40)
    count = 0
    while REFINEMENT_RADIUS/F(5)**count > delta/5:
        count += 1
    corrected = refinement_transfer(normalized_record_error=delta, iterations=count,
        each_update_error=delta/100, normalized_coefficient_error=delta,
        phase_evaluation_error=delta)
    assert corrected["weighted_rotor_error_upper"] < 2112*delta
    zero_residual = refinement_transfer(normalized_record_error=0, iterations=10)
    assert zero_residual["frequency_error_l2_upper"] == REFINEMENT_RADIUS/F(5)**10

    n = np.array([3.1+2e-6, 1.2-3e-6, .1+1e-6])
    phase = np.deg2rad(np.array([5., -8., 11.]))
    t = np.arange(200)/20
    gamma = 2*np.pi*t[:, None]*n+phase
    amplitudes = np.array([4.635, 6.7421875, -5.])
    epsilon = 2.**-14
    def polynomial(u):
        return (epsilon*(u@amplitudes)
                +epsilon**2*(1e-4*u[:, 0]**2-2e-4*u[:, 1]*u[:, 2])
                +epsilon**3*(.1*u[:, 0]**3-.2*u[:, 1]*u[:, 2]**2)
                +epsilon**4*.03*u[:, 0]**2*u[:, 1]*u[:, 2])
    records = dict(pure_multitone=.01-.02j+epsilon*np.exp(1j*gamma)@amplitudes,
                   quartic_polynomial=.01-.02j+polynomial(np.cos(gamma))
                   +1j*polynomial(np.sin(gamma)))
    diagnostics = {}
    for name, record in records.items():
        result = data_only_numeric_rotors(record, iterations=5)
        frequency_error = float(np.max(abs(result["frequencies"]-n)))
        phase_error = float(np.max(abs(result["phases_rad"]-phase)))
        assert frequency_error < 2e-12
        assert phase_error < 2e-10
        diagnostics[name] = dict(seed_error_l2=float(np.linalg.norm(result["seed"]-n)),
                                 final_frequency_error_inf=frequency_error,
                                 final_phase_error_inf=phase_error,
                                 optical_record=False, arithmetic_certified=False)

    refused = []
    for key, value in (("prony_normalized_trace_error_upper", 1e-5),
                        ("normalized_other_fourier_coefficient_l2_upper", .1)):
        invalid = deepcopy(cases[0]["envelope"])
        invalid[key] = value
        assert not certify_rotor_entry(invalid)["certified"]
        refused.append(key)
    try:
        refinement_transfer(normalized_record_error=0, iterations=2,
                            initial_frequency_error=F(1, 1000))
    except ValueError:
        refused.append("initial_frequency_outside_basin")
    else:
        raise AssertionError("Invalid basin was accepted")

    report = dict(scope="Finite data-only rotor map on declared family, with explicit arithmetic obligations",
                  exact_constants=constants, physical_family_source=str(source.relative_to(ROOT)),
                  cases=cases, tail_subtracted_generic_transfer=corrected,
                  numerical_polynomial_diagnostics=diagnostics,
                  negative_controls=refused, optical_observation_evaluations=0,
                  high_precision_rotor_arithmetic_verified_here=False, all_passed=True)
    destination = ROOT/"experiments/results/constructive_tolerances_2026_09_22/rotor_entry.json"
    destination.write_text(json.dumps(serializable(report), indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(all_passed=True, cases=[dict(
        epsilon_exponent=c["epsilon_exponent"],
        leading_error=c["envelope"]["prony_normalized_trace_error_upper"],
        refinement_error=c["envelope"]["refinement_normalized_trace_error_upper"],
        iterations=c["certificate"]["refinement_iterations"],
        frequency_error=float(c["certificate"]["refined_frequency_error_l2_upper"]),
        midpoint_phase_error=float(c["certificate"]["refined_midpoint_phase_error_rad_upper"]))
        for c in cases], output=str(destination)), indent=2))


if __name__ == "__main__":
    main()
