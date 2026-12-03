"""Finite interval perturbation bounds for the normal cubic coefficient inverse.

Only exact rational coefficient fixtures and outward interval arithmetic run.
No optical scan, archive, optimizer, or statistical noise assumption is used.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.ivx import IvDual, MarginError
from cubic_coefficient_rank_control import normal_odd_cubic


def rational(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (float, np.floating)):
        # An outward binary endpoint must retain its exact binary value;
        # its short decimal repr can lie infinitesimally inside the bound.
        return Fraction(float(value))
    return Fraction(str(value))


def upward_float(value):
    value = rational(value)
    converted = float(value)
    if Fraction(converted) < value:
        converted = float(np.nextafter(converted, np.inf))
    return converted


def exact(value, allowance=0, K=1):
    value, allowance = rational(value), rational(allowance)
    midpoint = float(value)
    conversion_error = abs(Fraction(midpoint) - value)
    return IvDual.const(midpoint, K, rad=upward_float(conversion_error + allowance))


def endpoints(value):
    return [float(value.lower().item()), float(value.upper().item())]


def segment(lower, upper, derivative=False, K=1):
    lower, upper = rational(lower), rational(upper)
    assert lower <= upper
    value = exact((lower + upper) / 2, (upper - lower) / 2, K=K)
    if derivative:
        value.gm[:] = 1.0
        value.gr[:] = 0.0
    return value


def derivative_interval(value):
    return IvDual.const(value.gm[0], 1, rad=value.gr[0])


def positive(value, label):
    lower = endpoints(value)[0]
    if lower <= 0:
        raise MarginError(label, lower)
    return value


def power(value, exponent):
    out = exact(1)
    for _ in range(exponent):
        out = out * value
    return out


def ratios(linear, cubic):
    l1, l2, l3 = linear
    s = positive(cubic[(0, 0, 3)] / power(l3, 3), 'self cubic ratio')
    u = cubic[(0, 1, 2)] / (l2 * power(l3, 2)) / s
    v = cubic[(0, 2, 1)] / (power(l2, 2) * l3) / s
    w = cubic[(1, 0, 2)] / (l1 * power(l3, 2))
    return s, u, v, w


def quintic(index, u, v):
    contrast = index - 1
    k = index * index - index + 1
    denominator = u * k + 2 * contrast
    factor = 3 * index + 1
    return (v * index * factor * factor * k
            - 3 * (index + 1) * denominator * denominator
            + 2 * contrast * factor * denominator)


def root_enclosure(u, v):
    # This fixed neighborhood is selected before any allowance search.
    lower, upper = Fraction(1599, 1000), Fraction(1601, 1000)
    left = quintic(exact(lower), u, v)
    right = quintic(exact(upper), u, v)
    derivative = derivative_interval(quintic(segment(lower, upper, True), u, v))
    assert endpoints(left)[0] > 0, 'No uniform positive left endpoint'
    assert endpoints(right)[1] < 0, 'No uniform negative right endpoint'
    assert endpoints(derivative)[1] < 0, 'No uniform negative derivative'
    initial = {
        'interval_exact': [str(lower), str(upper)],
        'left_value': endpoints(left), 'right_value': endpoints(right),
        'derivative': endpoints(derivative),
    }
    # IVT and strict derivative sign establish exactly one root in the
    # declared neighborhood for EVERY coefficient tuple in the input box.
    # Each interval-Newton intersection retains every one of these roots.
    iterations = 0
    for _ in range(25):
        middle = (lower + upper) / 2
        center_value = quintic(exact(middle), u, v)
        slope = derivative_interval(quintic(segment(lower, upper, True), u, v))
        update = exact(middle) - center_value / slope
        new_lower, new_upper = map(Fraction, endpoints(update))
        new_lower, new_upper = max(lower, new_lower), min(upper, new_upper)
        assert new_lower <= new_upper
        iterations += 1
        old_width = upper - lower
        lower, upper = new_lower, new_upper
        if upper - lower >= old_width * Fraction(999, 1000):
            break
    return segment(lower, upper), dict(initial, final=endpoints(segment(lower, upper)),
                                      interval_newton_steps=iterations)


def propagated_readout(linear, cubic, s, u, v, w, last_index):
    contrast = positive(last_index - 1, 'last contrast')
    k = last_index * last_index - last_index + 1
    ratio2 = contrast * (3 * last_index + 1) / positive(u * k + 2 * contrast, 'last lever denominator')
    distance = positive(k / (2 * contrast * contrast * s), 'distance square').sqrt()
    gap = distance * (ratio2 - 1) - 3 / last_index
    # Algebraic regrouping preserves the small middle-plate difference
    # instead of separately subtracting three uncertain long distances.
    ratio1 = (3 * last_index + 1) / positive(2 + k * w / (contrast * s), 'first lever denominator')
    middle_plate = positive(distance * (ratio1 + 1 - 2 * ratio2) + 3 / last_index,
                            'middle plate term')
    middle_index = 3 / middle_plate
    levers = [ratio1 * distance, ratio2 * distance, distance]
    b = [l / positive(lever, 'propagation lever') for l, lever in zip(linear, levers)]
    m1 = distance + 2 * gap + 3 / power(middle_index, 3) + 3 / power(last_index, 3)
    k1 = positive(2 * cubic[(3, 0, 0)] / (linear[0] * b[0] * b[0]) - m1 / levers[0],
                  'first index reciprocal ratio')
    first_index = (2 * k1 + 1 + (4 * k1 + 1).sqrt()) / (2 * k1)
    glass = [first_index, middle_index, last_index]
    amplitudes = [bb / positive(n - 1, 'glass contrast') for bb, n in zip(b, glass)]
    return amplitudes + glass + [distance, gap]


def centered_radius(value, truth):
    lo, hi = endpoints(value)
    return upward_float(max(abs(Fraction(lo) - truth), abs(Fraction(hi) - truth)))


INPUT_POWERS = [(1, 0, 0), (0, 1, 0), (0, 0, 1),
                (0, 0, 3), (0, 1, 2), (0, 2, 1), (1, 0, 2), (3, 0, 0)]
INPUT_CAPS = [16] * 3 + [8] * 5


def exact_center_identity(coefficients, truth):
    """Tie the finite mean-value displacement to the declared exact truth."""
    l1, l2, l3 = [coefficients[p] for p in INPUT_POWERS[:3]]
    S = coefficients[(0, 0, 3)] / l3**3
    u = coefficients[(0, 1, 2)] / (l2 * l3**2) / S
    v = coefficients[(0, 2, 1)] / (l2**2 * l3) / S
    W = coefficients[(1, 0, 2)] / (l1 * l3**2)
    n3 = truth[5]
    c, K = n3 - 1, n3**2 - n3 + 1
    D = u * K + 2 * c
    P = v * n3 * (3 * n3 + 1)**2 * K - 3 * (n3 + 1) * D**2 + 2 * c * (3 * n3 + 1) * D
    assert P == 0
    assert K / (2 * c**2 * S) == truth[6]**2 and truth[6] > 0
    d = truth[6]
    L2 = c * (3 * n3 + 1) * d / D
    g = L2 - d - 3 / n3
    L1 = d * (3 * n3 + 1) / (2 + 2 * c * d**2 * W)
    n2 = 3 / (L1 - d - 2 * g - 3 / n3)
    B = [l1 / L1, l2 / L2, l3 / d]
    M1 = d + 2 * g + 3 / n2**3 + 3 / n3**3
    k1 = 2 * coefficients[(3, 0, 0)] / (l1 * B[0]**2) - M1 / L1
    n1 = truth[3]
    assert n1 > 1 and k1 == n1 / (n1 - 1)**2
    recovered = [bb / (n - 1) for bb, n in zip(B, (n1, n2, n3))] + [n1, n2, n3, d, g]
    assert recovered == truth
    return {'quintic_at_exact_last_index': '0', 'exact_positive_root_and_shape_roundtrip': True}


def input_duals(exact_coefficients, eta, K):
    values = []
    for index, (power, cap) in enumerate(zip(INPUT_POWERS, INPUT_CAPS)):
        value = exact(exact_coefficients[power], cap * eta, K=K)
        value.gm[index, 0] = 1.0
        values.append(value)
    return values[:3], dict(zip(INPUT_POWERS[3:], values[3:]))


def absolute_gradient_bounds(value):
    bounds = []
    for i in range(value.K):
        item = IvDual.const(value.gm[i], 1, rad=value.gr[i])
        bounds.append(max(abs(v) for v in endpoints(item)))
    return bounds


def mean_value_radius(value, eta):
    bounds = absolute_gradient_bounds(value)
    total = exact(0)
    for bound, cap in zip(bounds, INPUT_CAPS):
        total = total + exact(bound) * exact(cap * eta)
    return endpoints(total)[1], bounds


def implicit_mean_value_readout(exact_coefficients, eta, n3):
    """Finite global-on-box derivative enclosure, including implicit n3.

    The uniform IVT/derivative proof defines one analytic root for every
    coefficient vector in the convex box. Implicit differentiation and the
    mean-value theorem therefore give FINITE error bounds from the center.
    """
    root_interval = endpoints(n3)
    root_derivative_bounds = None
    for _ in range(4):
        linear9, cubic9 = input_duals(exact_coefficients, eta, 9)
        _, u9, v9, _ = ratios(linear9, cubic9)
        n9 = segment(*root_interval, K=9)
        n9.gm[8, 0] = 1.0
        p = quintic(n9, u9, v9)
        pn = IvDual.const(p.gm[8], 1, rad=p.gr[8])
        assert endpoints(pn)[1] < 0
        implicit = segment(*root_interval, K=8)
        for j in range(8):
            pc = IvDual.const(p.gm[j], 1, rad=p.gr[j])
            derivative = -pc / pn
            implicit.gm[j] = derivative.vm
            implicit.gr[j] = derivative.vr
        radius, root_derivative_bounds = mean_value_radius(implicit, eta)
        target = Fraction(8, 5)
        refined = endpoints(exact(target, Fraction(radius)))
        new_interval = [max(root_interval[0], refined[0]), min(root_interval[1], refined[1])]
        assert new_interval[0] <= new_interval[1]
        if new_interval == root_interval:
            break
        root_interval = new_interval
    # Recompute the derivative enclosure on the final root range; the
    # earlier one remains valid but needlessly loses finite correlations.
    linear9, cubic9 = input_duals(exact_coefficients, eta, 9)
    _, u9, v9, _ = ratios(linear9, cubic9)
    n9 = segment(*root_interval, K=9)
    n9.gm[8, 0] = 1.0
    p = quintic(n9, u9, v9)
    pn = IvDual.const(p.gm[8], 1, rad=p.gr[8])
    assert endpoints(pn)[1] < 0
    implicit = segment(*root_interval, K=8)
    for j in range(8):
        derivative = -IvDual.const(p.gm[j], 1, rad=p.gr[j]) / pn
        implicit.gm[j], implicit.gr[j] = derivative.vm, derivative.vr
    linear8, cubic8 = input_duals(exact_coefficients, eta, 8)
    s8, u8, v8, w8 = ratios(linear8, cubic8)
    shape = propagated_readout(linear8, cubic8, s8, u8, v8, w8, implicit)
    radii, derivative_rows = [], []
    for value in shape:
        radius, bounds = mean_value_radius(value, eta)
        radii.append(radius)
        derivative_rows.append(bounds)
    return shape, radii, dict(root_interval=root_interval,
                             input_powers=[list(p) for p in INPUT_POWERS],
                             input_caps=INPUT_CAPS,
                             absolute_shape_derivative_bounds=derivative_rows)


def case(eta, exact_coefficients, truth):
    linear = [exact(exact_coefficients[p], 16 * eta)
              for p in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]]
    cubic = {p: exact(value, 8 * eta) for p, value in exact_coefficients.items() if sum(p) == 3}
    report = {'eta_exact': str(eta), 'linear_allowance_exact': str(16 * eta),
              'cubic_allowance_exact': str(8 * eta)}
    try:
        s, u, v, w = ratios(linear, cubic)
        n3, root = root_enclosure(u, v)
        shape, mean_radii, derivative_report = implicit_mean_value_readout(exact_coefficients, eta, n3)
        names = ['A1', 'A2', 'A3', 'n1', 'n2', 'n3', 'd', 'g']
        enclosures = {name: endpoints(value) for name, value in zip(names, shape)}
        radii = dict(zip(names, mean_radii))
        # pi>3 gives 180/pi<60. This rational bound plus interval sqrt
        # controls the arcsine conversion without calling a libm inverse trig.
        native = {}
        for i in range(3):
            limit = max(abs(q) for q in endpoints(shape[i]))
            inverse_cosine = exact(1) / positive(1 - exact(limit).sq(), 'wedge arcsine margin').sqrt()
            bound = 60 * exact(radii[f'A{i+1}']) * inverse_cosine
            native[f'ax{i+1}_degrees'] = endpoints(bound)[1]
        for name in names[3:]:
            native[name] = radii[name]
        report.update(status='CERTIFIED_FINITE_BRANCH_ENCLOSURE', root=root,
                      mean_value_certificate=derivative_report,
                      enclosures=enclosures, coordinate_radii=radii,
                      native_error_upper=native,
                      max_native_error_upper=max(native.values()),
                      all_native_errors_strictly_below_0_001=all(Fraction(value) < Fraction(1, 1000)
                                                               for value in native.values()))
    except (MarginError, AssertionError) as exc:
        report.update(status='INCONCLUSIVE', reason=str(exc))
    return report


def main():
    amplitudes = [sp.Rational(1, 10), sp.Rational(1, 8), -sp.Rational(1, 12)]
    glass = [sp.Rational(7, 5), sp.Rational(3, 2), sp.Rational(8, 5)]
    distance, gap = sp.Integer(100), sp.Integer(6)
    coefficients, powers = normal_odd_cubic(amplitudes, glass, distance, gap)
    exact_coefficients = {p: Fraction(str(value)) for p, value in zip(powers, coefficients)}
    truth = [Fraction(str(value)) for value in amplitudes + glass + [distance, gap]]
    center_identity = exact_center_identity(exact_coefficients, truth)
    etas = [Fraction(0), Fraction(1, 10**10), Fraction(1, 10**9), Fraction(1, 10**8), Fraction(1, 10**7)]
    cases = [case(eta, exact_coefficients, truth) for eta in etas]
    output = ROOT / 'experiments/results/normal_cubic_tolerances_2026_09_22/control.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'scope': 'Finite bounded-coefficient stability of one normal-incidence, source-independent cubic preseed branch at an exact rational hardware witness; not full18 optical recovery or a native-record noise certificate.',
        'arithmetic_contract': 'ivx A-fp only; no trigonometric or BLAS evaluations in interval proof',
        'truth_exact': dict(zip(['A1', 'A2', 'A3', 'n1', 'n2', 'n3', 'd', 'g'], map(str, truth))),
        'exact_center_identity': center_identity,
        'coefficient_fixture_exact': {str(p): str(v) for p, v in exact_coefficients.items()},
        'cases': cases,
    }
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for result in cases:
        print(json.dumps({k: result[k] for k in ['eta_exact', 'status', 'max_native_error_upper', 'all_native_errors_strictly_below_0_001', 'reason'] if k in result}))
    print(str(output))


if __name__ == '__main__':
    main()
