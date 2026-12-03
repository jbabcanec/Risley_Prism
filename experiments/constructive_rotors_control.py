"""Bounded multitone/polynomial controls of the constructive rotor frontend.

No optical forward model, archive, battery case, recovery campaign, or truth
initialization of the end-to-end frontend is used. Synthetic coefficients
are known solely to check the readout and its numerical failure semantics.
"""
import os

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import json
from pathlib import Path
import sys
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import risley_lattice.constructive_rotors as cr


T = np.arange(200)*0.05
PHASES = np.array([7., -9., 12.])
DFT_SPEEDS = np.array([2.4, .7, -.2])
NEARBY_SPEEDS = np.array([2.413, .683, -.217])


def pure_lines(speeds=DFT_SPEEDS, phases=PHASES, amplitudes=None):
    if amplitudes is None:
        amplitudes = np.array([.8, -.5, .3])
    return 2-3j+np.exp(2j*np.pi*T[:, None]*speeds+
                      1j*np.deg2rad(phases))@amplitudes


def polynomial_trace(speeds, epsilon, *, quartic=0.):
    """Explicit two-axis polynomial, not the optical forward function."""
    gamma = 2*np.pi*T[:, None]*speeds+np.deg2rad(PHASES)
    def axis(w, offset):
        return (offset+epsilon*(w@np.array([15., -10., 7.]))
                +epsilon**2*(.8*w[:, 0]**2-.4*w[:, 1]*w[:, 2]
                              +.6*w[:, 0]*w[:, 1])
                +epsilon**3*(2*w[:, 0]**3-w[:, 0]**2*w[:, 2]
                              +3*w[:, 1]*w[:, 2]**2)
                +quartic*epsilon**4*w[:, 0]**2*w[:, 1]*w[:, 2])
    return axis(np.cos(gamma), 2.)+1j*axis(np.sin(gamma), -3.)


def fit_summary(fit, speeds, phases=PHASES):
    return dict(
        ok=fit.ok, status=fit.status,
        frequency_error_inf=(None if fit.frequencies is None else
                             float(np.max(np.abs(fit.frequencies-speeds)))),
        phase_error_deg_inf=(None if fit.phases_deg is None else
                             float(np.max(np.abs(fit.phases_deg-phases)))),
        nfev=fit.diagnostics.get("nfev"),
        gradient_inf=fit.diagnostics.get("normalized_gradient_inf"),
        lattice_condition=fit.diagnostics.get("lattice_condition"),
        complex_residual_inf=fit.diagnostics.get("complex_residual_inf"),
        initializer=fit.diagnostics.get("prony"))


def main():
    pure = pure_lines()
    base = cr.fit_constructive_rotors(pure)
    assert base.ok, base.diagnostics
    assert np.max(np.abs(base.frequencies-DFT_SPEEDS)) < 1e-10
    assert np.max(np.abs(base.phases_deg-PHASES)) < 1e-7
    assert np.max(np.abs(base.signed_amplitudes-np.array([.8, -.5, .3]))) < 1e-10
    design = np.exp(2j*np.pi*np.outer(T, base.labels@base.frequencies))
    assert np.max(np.abs(design@base.coefficients-pure)) < 1e-10
    assert base.diagnostics["stationary"] and not base.diagnostics["boundary_hit"]

    # Both exact leading-exponential Prony formulations recover the roots.
    recurrence, rec_info = cr.prony_frequencies(pure, method="recurrence")
    assert np.max(np.abs(recurrence-DFT_SPEEDS)) < 1e-9

    # A cached chart must bypass all fresh Prony initialization and relabeling.
    saved = cr.prony_frequencies
    def forbidden_prony(*args, **kwargs):
        raise AssertionError("Cached chart called Prony")
    cr.prony_frequencies = forbidden_prony
    try:
        cached = cr.fit_constructive_rotors(pure, chart=base.chart)
    finally:
        cr.prony_frequencies = saved
    assert cached.ok and cached.chart is base.chart
    assert cached.diagnostics["prony"]["method"] == "bypassed_cached_chart"
    assert np.max(np.abs(cached.frequencies-base.frequencies)) < 1e-11
    nearby_n = DFT_SPEEDS+np.array([.0002, -.0001, .00015])
    nearby_phase = PHASES+np.array([.02, -.03, .01])
    changed = cr.fit_constructive_rotors(
        pure_lines(speeds=nearby_n, phases=nearby_phase), chart=base.chart)
    assert changed.ok and changed.chart is base.chart
    assert np.max(np.abs(changed.frequencies-nearby_n)) < 1e-9
    assert np.max(np.abs(changed.phases_deg-nearby_phase)) < 1e-6

    # Keep chart signs fixed even if a new trace reverses a fundamental.
    flipped = cr.fit_constructive_rotors(
        pure_lines(amplitudes=np.array([-.8, -.5, .3])), chart=base.chart)
    assert not flipped.ok and "signed sector" in flipped.status
    outside_phase = cr.fit_constructive_rotors(pure_lines(phases=np.array([25., -9., 12.])))
    assert not outside_phase.ok and "signed sector" in outside_phase.status
    wrong_grid = cr.fit_constructive_rotors(pure, chart=replace(base.chart, dt=.04))
    assert not wrong_grid.ok and "sample grid" in wrong_grid.status

    polynomial_rows = []
    for speeds, epsilon in ((DFT_SPEEDS, .1), (NEARBY_SPEEDS, .1),
                            (NEARBY_SPEEDS, .03), (NEARBY_SPEEDS, .01)):
        signal = polynomial_trace(speeds, epsilon)
        fit = cr.fit_constructive_rotors(signal)
        assert fit.ok, fit.diagnostics
        assert np.max(np.abs(fit.frequencies-speeds)) < 1e-8
        assert np.max(np.abs(fit.phases_deg-PHASES)) < 2e-5
        assert fit.diagnostics["complex_residual_inf"] < 1e-7
        polynomial_rows.append(dict(epsilon=epsilon, speeds=speeds.tolist(),
                                    **fit_summary(fit, speeds)))

    # Preserve the observed weakness of the alternative short AR recurrence.
    recurrence_seed, recurrence_info = cr.prony_frequencies(
        polynomial_trace(NEARBY_SPEEDS, .03), method="recurrence")
    recurrence_polynomial_error = float(np.max(np.abs(recurrence_seed-NEARBY_SPEEDS)))
    assert recurrence_polynomial_error > .1

    # The complete variable-projection derivative matters off a zero residual.
    signal = polynomial_trace(NEARBY_SPEEDS, .03)+.003*np.exp(2j*np.pi*9.13*T)
    problem = cr._LatticeProblem(signal, T, 1e-12)
    center = NEARBY_SPEEDS+np.array([.002, -.001, .001])
    point = problem.evaluate(center)
    step = 1e-7
    numerical = np.column_stack([
        (problem.evaluate(center+step*np.eye(3)[j], jacobian=False)["residual_real"]
         -problem.evaluate(center-step*np.eye(3)[j], jacobian=False)["residual_real"])
        /(2*step) for j in range(3)])
    jac_error = float(np.linalg.norm(point["jacobian"]-numerical)/np.linalg.norm(numerical))
    assert jac_error < 2e-6

    # Report a finite polynomial omitted-order control, not an optical bound.
    omitted_rows = []
    for epsilon in (.1, .05, .025):
        fit = cr.fit_constructive_rotors(polynomial_trace(DFT_SPEEDS, epsilon, quartic=30.))
        assert fit.ok, fit.diagnostics
        omitted_rows.append(dict(epsilon=epsilon, **fit_summary(fit, DFT_SPEEDS)))
    omitted_errors = [row["frequency_error_inf"] for row in omitted_rows]
    assert omitted_errors[0] > omitted_errors[1] > omitted_errors[2] > 0
    omitted_ratios = [omitted_errors[i]/omitted_errors[i+1] for i in range(2)]
    assert all(5 < value < 12 for value in omitted_ratios)

    # The optional quartic chart retains all 129 labels and its cached degree.
    quartic_rows = []
    quartic_labels = cr.lattice_labels(4)
    assert len(quartic_labels) == 129
    quartic_bins = quartic_labels@np.array([31, 12, 1])
    assert len(set((quartic_bins % 200).tolist())) == 129
    for speeds in (np.array([3.1, 1.2, .1]), np.array([3.101, 1.199, .101])):
        signal = polynomial_trace(speeds, .05, quartic=30.)
        fit = cr.fit_constructive_rotors(signal, degree=4)
        assert fit.ok, fit.diagnostics
        assert len(fit.labels) == 129 and fit.chart.degree == 4
        assert np.max(np.abs(fit.frequencies-speeds)) < 1e-9
        assert np.max(np.abs(fit.phases_deg-PHASES)) < 1e-6
        again = cr.fit_constructive_rotors(signal, chart=fit.chart)
        assert again.ok and again.chart is fit.chart and len(again.labels) == 129
        mismatch = cr.fit_constructive_rotors(signal, chart=fit.chart, degree=3)
        assert not mismatch.ok and "lattice degree" in mismatch.status
        quartic_rows.append(dict(speeds=speeds.tolist(), **fit_summary(fit, speeds)))

    # A deficient lattice must be refused, not silently ridge-fit or merged.
    rank_refused = False
    try:
        collision = np.array([2.4, .7, .7])
        cr.lattice_varpro(pure, collision, bounds=(collision-.1, collision+.1))
    except cr.RotorFitError as error:
        rank_refused = "rank deficient" in str(error)
    assert rank_refused
    constant = cr.fit_constructive_rotors(np.ones(200, complex))
    assert not constant.ok

    # A constrained local fit hitting its chart wall is not accepted as stationary.
    shifted = pure_lines(speeds=DFT_SPEEDS+np.array([.005, 0., 0.]))
    _, _, _, boundary = cr.lattice_varpro(
        shifted, DFT_SPEEDS, bounds=(DFT_SPEEDS-.001, DFT_SPEEDS+.001))
    assert boundary["boundary_hit"] and not boundary["stationary"]

    payload = dict(
        scope="Multitone and polynomial controls only; no optical data or recovery experiment",
        pure_lines=fit_summary(base, DFT_SPEEDS),
        pure_recurrence=rec_info,
        cached_chart_bypasses_prony=True, signed_branch_flip_refused=True,
        cached_chart_retains_labels_under_perturbation=True,
        out_of_prior_phase_refused=True, wrong_grid_refused=True,
        polynomial_controls=polynomial_rows,
        recurrence_polynomial_negative_control=dict(
            frequency_error_inf=recurrence_polynomial_error,
            diagnostics=recurrence_info,
            conclusion="The default rank-3 Hankel preseed replaces this less stable short AR fit"),
        full_projected_jacobian_relative_error=jac_error,
        omitted_quartic_controls=omitted_rows,
        omitted_quartic_frequency_error_halving_ratios=omitted_ratios,
        exact_quartic_polynomial_controls=quartic_rows,
        quartic_chart_degree_preserved=True, incompatible_chart_degree_refused=True,
        deficient_lattice_refused=rank_refused, constant_signal_refused=True,
        chart_boundary_control=boundary,
        amplitude_regularization="none", accuracy_certified=False,
        optical_validity_checked=False)
    output = ROOT/"experiments/results/constructive_rotors_2026_09_22/control.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(
        status="passed", polynomial_controls=len(polynomial_rows),
        quartic_polynomial_controls=len(quartic_rows),
        pure_frequency_error_inf=payload["pure_lines"]["frequency_error_inf"],
        worst_polynomial_frequency_error_inf=max(row["frequency_error_inf"] for row in polynomial_rows),
        full_projected_jacobian_relative_error=jac_error,
        omitted_quartic_frequency_error_halving_ratios=omitted_ratios,
        output=str(output)), indent=2))


if __name__ == "__main__":
    main()
