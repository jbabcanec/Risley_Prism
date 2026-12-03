"""Finite data-only rotor entry and refinement bounds on a declared family.

The proof uses seven native samples for Prony, followed by the complete
129-line quartic variable projection. Physical interval coefficient envelopes
are permitted inputs; no optical observation record is generated here.
The numerical demonstration function is NOT the certified arithmetic path.
"""
from fractions import Fraction as F

import numpy as np

from .constructive_rotor_tolerances import (
    K, LABELS, WITNESS_SPEEDS, MID_TIME, pi_bounds, _QI, _sincos,
    _outward_float, frequency_neighborhood_certificate)
from .certify_physical_jet import interval_cubic_jet
from .constructive_tail_bounds import _Series, _axis_series
from .ivx import IvDual, ihi


TRUE_SPEED_RADIUS = F(1, 200000)
REFINEMENT_RADIUS = F(1, 10000000)
STRIDE = 24
SPACING = F(6, 5)


def entry_constants_certificate():
    """Exact rational trigonometric proof of the stride24 Prony margins."""
    pi = _QI.make(*pi_bounds())
    gram_off = [[F(0)]*3 for _ in range(3)]
    root_separation, difference_from_one = [], []
    def reduced(x):
        return x-F((x+F(1, 2)).numerator//(x+F(1, 2)).denominator)
    for i in range(3):
        center = abs(reduced(SPACING*WITNESS_SPEEDS[i]))
        angle = pi*_QI.make(center-SPACING*TRUE_SPEED_RADIUS,
                             center+SPACING*TRUE_SPEED_RADIUS)
        sinx, _ = _sincos(angle)
        difference_from_one.append(2*sinx.lo)
        for j in range(i):
            center = abs(reduced(SPACING*(WITNESS_SPEEDS[i]-WITNESS_SPEEDS[j])))
            angle = pi*_QI.make(center-2*SPACING*TRUE_SPEED_RADIUS,
                                 center+2*SPACING*TRUE_SPEED_RADIUS)
            sinx, _ = _sincos(angle)
            root_separation.append(2*sinx.lo)
            _, cosx = _sincos(angle*2)
            off = 1+2*cosx
            gram_off[i][j] = gram_off[j][i] = max(abs(off.lo), abs(off.hi))
    lower_gram = min(3-sum(row) for row in gram_off)
    if not (min(root_separation) > F(3, 2)
            and min(difference_from_one) > F(7, 10)
            and lower_gram > F(7, 4)):
        raise ArithmeticError("Stride24 uniform margins did not certify")
    # Uniform ||H^-1|| <= (10/49)/epsilon and perturbed inverse <= .21/epsilon.
    hinv = F(10, 49)
    if not hinv/(1-hinv*6*F(1, 1000)) < F(21, 100):
        raise ArithmeticError("Prony inverse perturbation bound failed")
    if not F(21, 100)*(F(7, 2)+6*F(22, 5)) < 7:
        raise ArithmeticError("Prony coefficient error bound failed")
    if not (pi_bounds()[0]*SPACING)**2 > 12:
        raise ArithmeticError("Node-to-frequency conversion bound failed")
    gamma, upper = 1-522*F(1, 100000), 1+522*F(1, 100000)
    b1 = 8*pi_bounds()[1]*MID_TIME*upper
    b2 = (8*pi_bounds()[1]*MID_TIME)**2*upper
    if not b1 < 126 or not b2 < 15800:
        raise ArithmeticError("Fourier derivative norm bounds failed")
    if not 2*126/gamma < 254:
        raise ArithmeticError("Projector first derivative bound failed")
    if not 8*126**2/gamma**2+2*15800/gamma < 200000:
        raise ArithmeticError("Projector second derivative bound failed")
    if not F(5, 2)-F(126, 1000)-254*F(1, 10**9)-F(2, 5) > 1:
        raise ArithmeticError("Refinement Jacobian lower bound failed")
    # Coefficient fitting plus a delta-sized arithmetic allowance gives
    # coefficient error <3803 delta; phase and its arithmetic error <2000 delta.
    coefficient_gain = (1+126*20*F(3, 2))/gamma+1
    if not 2*coefficient_gain/F(3999, 1000)+1+3*pi_bounds()[1]*MID_TIME < 2000:
        raise ArithmeticError("Fundamental phase gain failed")
    if not 2000+3*pi_bounds()[1]*MID_TIME < 2048:
        raise ArithmeticError("Midpoint phase gain failed")
    return dict(true_speed_radius=TRUE_SPEED_RADIUS, stride=STRIDE,
                native_sample_indices=tuple(STRIDE*j for j in range(7)),
                root_separation_lower=min(root_separation),
                first_difference_factor_lower=min(difference_from_one),
                three_node_gram_min_lower=lower_gram,
                hankel_inverse_factor=hinv, prony_frequency_error_factor=F(4),
                prony_normalized_error_gate=F(1, 50000000),
                refinement_radius=REFINEMENT_RADIUS,
                fourier_singular_min_lower=gamma,
                projector_first_derivative_upper=254,
                projector_second_derivative_upper=200000,
                residual_second_derivative_upper=4000000,
                refinement_jacobian_singular_min_lower=1,
                refined_frequency_error_factor=F(3, 2),
                origin_phase_error_factor=2000, midpoint_phase_error_factor=2048,
                frequency_gram_source=frequency_neighborhood_certificate())


def _scalar(x):
    return IvDual.const(_outward_float(F(x), True), 0)


def _upper(x):
    return float(x.upper()[0])


def physical_leading_envelope(center, radii, epsilon, *, per_axis_noise=0):
    """Bound both Prony and quartic-refinement perturbations without a record.

    The family uses wedge sines epsilon*alpha, with normalized alpha in the
    supplied box. Beam centers must be zero; their radii may be positive.
    Every supplied decimal float denotes its exact binary value. Rational
    noise inputs are first enclosed upwards. Shapes and phases are unknown.
    """
    center, radii = np.asarray(center, float), np.asarray(radii, float)
    if center.shape != (12,) or radii.shape != (12,) or np.any(radii < 0):
        raise ValueError("Expected a twelve-shape box")
    if not np.isfinite(np.r_[center, radii]).all() or np.any(center[10:] != 0):
        raise ValueError("Expected finite box and zero beam centers")
    if not np.isscalar(epsilon) or not 0 < epsilon <= 1 or not np.isfinite(epsilon):
        raise ValueError("Expected finite positive epsilon<=1")
    if F(per_axis_noise) < 0:
        raise ValueError("Noise bound must be nonnegative")
    cm, cr, jm, jr, _ = interval_cubic_jet(center, radii)
    lower_amplitudes, upper_amplitudes = [], []
    leakage = _scalar(0)
    for i in range(3):
        x = IvDual.const(cm[0, i+1], 0, cr[0, i+1])
        y = IvDual.const(cm[1, i+1], 0, cr[1, i+1])
        mean = (x+y)/2
        lo, hi = float(mean.lower()[0]), float(mean.upper()[0])
        lower_amplitudes.append(lo if lo > 0 else (-hi if hi < 0 else 0.))
        upper_amplitudes.append(max(abs(lo), abs(hi)))
        # At sigma=0 the two linear coefficients coincide for every source,
        # glass and geometry. Vary only the relevant beam sine from zero;
        # this retains the shared-parameter cancellation in their difference.
        for axis in range(2):
            row, col = axis*20+i+1, 10+axis
            derivative = float(ihi(abs(jm[row, col]), jr[row, col]))
            leakage += _scalar(derivative)*_scalar(radii[col])/2
    params = [IvDual.const(c, 0, r) for c, r in zip(center, radii)]
    rotors = [IvDual.const(0., 0, 1.) for _ in range(3)]
    # Normal-range epsilon/2 is exact; refuse a silent underflow enclosure.
    if epsilon < 2*np.finfo(float).tiny:
        raise ValueError("Epsilon is below the supported interval scale")
    tau = _Series([IvDual.const(epsilon/2, 0, epsilon/2), IvDual.const(1., 0)]
                  + [IvDual.const(0., 0) for _ in range(4)])
    margins = {}
    outputs = [_axis_series(params, tau, rotors, axis, margins) for axis in range(2)]
    m2 = [float(ihi(abs(o.c[2].vm), o.c[2].vr)[0]) for o in outputs]
    m5 = [float(ihi(abs(o.c[5].vm), o.c[5].vr)[0]) for o in outputs]
    ep, noise = _scalar(epsilon), _scalar(per_axis_noise)
    m2sum, m5sum = _scalar(m2[0])+_scalar(m2[1]), _scalar(m5[0])+_scalar(m5[1])
    tail_normalized = ep*ep*ep*ep*m5sum
    delta0 = leakage+ep*m2sum+2*noise/ep
    delta4 = tail_normalized+2*noise/ep
    other = leakage+ep*m2sum+tail_normalized
    energy2 = sum((_scalar(a)*_scalar(a) for a in upper_amplitudes), _scalar(0))
    energy = energy2.sqrt()+other
    rms = (1+522*_scalar(TRUE_SPEED_RADIUS))*energy+delta4
    return dict(center=center.tolist(), radii=radii.tolist(), epsilon=float(epsilon),
                main_amplitude_absolute_lower=lower_amplitudes,
                main_amplitude_absolute_upper=upper_amplitudes,
                conjugate_linear_leakage_upper=_upper(leakage),
                second_scale_coefficient_bounds=m2, fifth_scale_coefficient_bounds=m5,
                prony_normalized_trace_error_upper=_upper(delta0),
                refinement_normalized_trace_error_upper=_upper(delta4),
                normalized_other_fourier_coefficient_l2_upper=_upper(other),
                normalized_nonconstant_fourier_coefficient_l2_upper=_upper(energy),
                normalized_centered_record_rms_upper=_upper(rms),
                per_axis_noise_upper=_outward_float(F(per_axis_noise), True),
                physical_margins=margins,
                optical_observation_evaluations=0,
                arithmetic_assumptions="ivx A-fp for physical coefficient envelopes")


def refinement_transfer(*, normalized_record_error, iterations,
                        initial_frequency_error=REFINEMENT_RADIUS,
                        each_update_error=0, normalized_coefficient_error=0,
                        phase_evaluation_error=0):
    """Finite refit bounds for any perturbed quartic record, including tail subtraction.

    The physical quartic base must meet the certified mainline, nuisance,
    energy and prior-window hypotheses. This function does not rerun Prony.
    Errors are hard bounds, and the arithmetic errors are separate supplied
    obligations. Frequency errors use the Euclidean norm in Hz; phase errors
    are componentwise radians. No nonzero lower bound on record error is
    needed when a finite iteration count is supplied.
    """
    values = list(map(F, (normalized_record_error, initial_frequency_error,
                         each_update_error, normalized_coefficient_error,
                         phase_evaluation_error)))
    delta, initial, step, coefficient, phase = values
    if min(values) < 0 or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("Expected nonnegative errors and integer iteration count")
    if initial > REFINEMENT_RADIUS or delta > F(1, 10**9):
        raise ValueError("Initial or record error leaves the certified local basin")
    if delta+step > F(4, 5)*REFINEMENT_RADIUS:
        raise ValueError("Update errors do not preserve the refinement ball")
    geometric = F(1, 5)**iterations
    frequency = geometric*initial+F(5, 4)*(1-geometric)*(delta+step)
    gamma = 1-522*F(1, 100000)
    coeff_bound = (delta+2520*frequency)/gamma+coefficient
    if coeff_bound > F(3999, 2000):
        raise ValueError("The fundamental phase disc is not certified")
    midpoint_phase = 2*coeff_bound/F(3999, 1000)+phase
    origin_phase = midpoint_phase+2*pi_bounds()[1]*MID_TIME*frequency
    return dict(frequency_error_l2_upper=frequency,
                normalized_coefficient_error_l2_upper=coeff_bound,
                midpoint_phase_error_rad_upper=midpoint_phase,
                origin_phase_error_rad_upper=origin_phase,
                weighted_rotor_error_upper=midpoint_phase+40*frequency,
                initial_frequency_error_upper=initial,
                arbitrary_quartic_record_perturbations=True,
                fresh_prony_required=False, arithmetic_obligations_verified_here=False)


def certify_rotor_entry(envelope):
    """Finite bound, with explicit per-operation arithmetic obligations.

    This is a data-only mathematical estimator on the declared prior family,
    not certification that the separate binary64 demonstration meets those
    arithmetic obligations. Aliases use fixed declared windows, never truth.
    """
    entry_constants_certificate()
    d0 = F(envelope["prony_normalized_trace_error_upper"])
    delta = F(envelope["refinement_normalized_trace_error_upper"])
    checks = dict(main_amplitudes=min(envelope["main_amplitude_absolute_lower"]) >= 4,
                  other_harmonics=envelope["normalized_other_fourier_coefficient_l2_upper"] <= .001,
                  record_energy=envelope["normalized_centered_record_rms_upper"] <= 20,
                  coefficient_energy=envelope["normalized_nonconstant_fourier_coefficient_l2_upper"] <= 20,
                  prony_entry=d0 <= F(1, 50000000),
                  positive_refinement_error=delta > 0,
                  refinement_error=delta <= F(1, 10**9))
    if not all(checks.values()):
        return dict(certified=False, status="INCONCLUSIVE_ENVELOPE", checks=checks)
    count, geometric = 0, REFINEMENT_RADIUS
    while geometric > delta/5:
        geometric /= 5
        count += 1
    # With update arithmetic <=delta/100, the accumulated noise term is
    # <=1.2625 delta. The residual geometric term is <=.2 delta.
    final_bound = F(101, 80)*delta+geometric
    if not final_bound < F(3, 2)*delta:
        raise ArithmeticError("Finite refinement recurrence failed")
    return dict(certified=True, status="CONDITIONAL_DATA_ONLY_ROTOR_ENTRY",
                checks=checks, true_speed_radius=TRUE_SPEED_RADIUS,
                true_speed_centers=WITNESS_SPEEDS,
                true_phase_range_degrees=(-17, 17),
                prony_frequency_error_l2_upper=4*d0,
                prony_arithmetic_frequency_error_l2_allowance=REFINEMENT_RADIUS/10,
                refinement_iterations=count,
                refinement_each_update_error_l2_allowance=delta/100,
                coefficient_refit_normalized_error_l2_allowance=delta,
                phase_evaluation_error_rad_allowance=delta,
                refined_frequency_error_l2_upper=F(3, 2)*delta,
                refined_origin_phase_error_rad_upper=2000*delta,
                refined_midpoint_phase_error_rad_upper=2048*delta,
                arithmetic_obligations_verified_here=False,
                data_only=True, known_true_rotor_initialization=False,
                aliases_resolved_by_declared_windows=True,
                optical_observation_evaluations=0)


def data_only_numeric_rotors(pattern, *, iterations=8):
    """Noncertified binary64 control of the exact map, using data alone.

    It receives neither the true frequencies nor an initial estimate. The
    fixed declared windows are part of the theorem's local prior.
    """
    raw = np.asarray(pattern)
    z = raw[:, 0]+1j*raw[:, 1] if raw.shape == (200, 2) else np.asarray(raw, complex)
    if z.shape != (200,) or not np.isfinite(z).all():
        raise ValueError("Expected200 finite ordered complex/two-axis samples")
    d = np.diff(z[::STRIDE][:7])
    hankel = np.array([[d[j+k] for k in range(3)] for j in range(3)])
    p = np.linalg.solve(hankel, -d[3:6])
    roots = np.roots(np.r_[1., p[::-1]])
    base = np.angle(roots)/(2*np.pi*float(SPACING))
    reference = np.array(list(map(float, WITNESS_SPEEDS)))
    candidates = base[:, None]+np.arange(-10, 11)[None, :]/float(SPACING)
    frequencies = np.array([candidates.flat[np.argmin(abs(candidates-ref))] for ref in reference])
    seed = frequencies.copy()
    labels = np.asarray(LABELS)
    tau = np.arange(200)/20-float(MID_TIME)
    y = (z-z.mean())/np.sqrt(200)
    def evaluate(n):
        v = np.exp(2j*np.pi*tau[:, None]*(labels@n))/np.sqrt(200)
        u, s, vh = np.linalg.svd(v, full_matrices=False)
        inverse = (vh.conj().T/s)@u.conj().T
        c = inverse@y
        residual = v@c-y
        jac = np.empty((200, 3), complex)
        for j in range(3):
            dv = 2j*np.pi*tau[:, None]*labels[:, j]*v
            direct = dv@c
            jac[:, j] = direct-u@(u.conj().T@direct)-inverse.conj().T@(dv.conj().T@residual)
        return c, residual, jac
    for _ in range(iterations):
        _, residual, jac = evaluate(frequencies)
        step = np.linalg.lstsq(np.r_[jac.real, jac.imag],
                               np.r_[residual.real, residual.imag], rcond=None)[0]
        frequencies -= step
    coefficient, residual, _ = evaluate(frequencies)
    coefficient *= np.exp(-2j*np.pi*float(MID_TIME)*(labels@frequencies))
    phases = []
    for j in range(3):
        row = next(i for i, m in enumerate(LABELS) if m == tuple(int(j == k) for k in range(3)))
        phases.append((np.angle(coefficient[row])+np.pi/2) % np.pi-np.pi/2)
    return dict(seed=seed, frequencies=frequencies, phases_rad=np.array(phases),
                final_residual_l2=float(np.linalg.norm(residual)), arithmetic_certified=False)
