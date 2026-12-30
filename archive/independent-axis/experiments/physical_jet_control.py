"""Bounded coefficient/AD controls; no optical records or recovery runs.

The nonnormal fixture is a twelve-coordinate vector evaluated only through
its finite Taylor coefficient map. It is not a time-series observation. A
selected-square false root is deliberately retained as a negative control.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.physical_jet import (
    _Jet, COEFFICIENT_NAMES, POWERS, CUBIC_POWERS, SHAPE_NAMES, PhysicalJetError,
    physical_quadratic_jet, invert_physical_jet, native_to_shape, shape_to_native,
    physical_cubic_jet, invert_physical_cubic_jet,
)


def elementary_ad_control():
    """Compare a composed square-root/reciprocal jet with exact expressions."""
    a, b = sp.symbols('a b', positive=True)
    exact = [sp.sqrt(a)/b, 1/(2*sp.sqrt(a)*b), 0, 0,
             -1/(8*a**sp.Rational(3, 2)*b), 1/(2*sp.sqrt(a)*b), 0,
             -sp.sqrt(a)/b**2, 0, 0]
    cubic = [1/(16*a**sp.Rational(5,2)*b), 0, 0,
             -1/(2*sp.sqrt(a)*b*b), 0, -1/(4*a**sp.Rational(3,2)*b),
             0, 0, 0, 0]
    errors = []
    for degree, expressions in ((2, exact), (3, exact+cubic)):
        expression = sp.Matrix(expressions)
        expected = np.zeros((len(expressions), 13))
        expected[:, 0] = np.array(expression.subs({a: 4, b: 3}), float).reshape(-1)
        expected[:, 1:3] = np.array(expression.jacobian((a, b)).subs({a: 4, b: 3}), float)
        aa, bb = _Jet(4., parameter=0, degree=degree), _Jet(3., parameter=1, degree=degree)
        u, v = _Jet(degree=degree), _Jet(degree=degree)
        u.c[1, 0], v.c[2, 0] = 1., 1.
        result = (aa + u + v*v).sqrt() / (bb + u*v)
        errors.append(float(np.max(np.abs(result.c - expected))))
    assert max(errors) < 2e-15
    return dict(exact_composite_coefficient_and_derivative_error=max(errors),
                degrees_checked=[2, 3], errors=errors)


def rank_witness_control():
    """Reconstruct the independent exact rational normal-jet Jacobian."""
    path = ROOT/'experiments/quadratic_jet_rank_control.py'
    spec = importlib.util.spec_from_file_location('independent_rank_control', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    aa = sp.symbols('A1:4')
    nn = sp.symbols('n1:4')
    d, g, px, py = sp.symbols('d g px py')
    variables = (*aa, *nn, d, g, px, py)
    values = (sp.Rational(1,10), sp.Rational(1,8), -sp.Rational(1,12),
              sp.Rational(7,5), sp.Rational(3,2), sp.Rational(8,5),
              sp.Integer(100), sp.Integer(6), sp.Integer(2), -sp.Integer(3))
    jets = module.normal_jet(aa, nn, d, g, px).col_join(
        module.normal_jet(aa, nn, d, g, py))
    point = dict(zip(variables, values))
    base = jets.jacobian(variables).subs(point)
    bx = module.normal_beam_column(values[:3], values[3:6], values[6], values[7], values[8])
    by = module.normal_beam_column(values[:3], values[3:6], values[6], values[7], values[9])
    exact_jac = base.row_join(bx.col_join(sp.zeros(10,1))).row_join(sp.zeros(10,1).col_join(by))
    shape = np.array([*values, 0, 0], dtype=float)
    actual, jac = physical_quadratic_jet(shape, jacobian=True)
    exact_coeff = np.array(jets.subs(point), dtype=float).reshape(2,10)
    coefficient_error = float(np.max(np.abs(actual - exact_coeff)))
    derivative_error = float(np.max(np.abs(jac - np.array(exact_jac, dtype=float))))
    relative_error = float(np.max(np.abs(jac - np.array(exact_jac, dtype=float))
                                  / (1 + np.abs(np.array(exact_jac, dtype=float)))))
    assert coefficient_error < 2e-13 and derivative_error < 2e-12
    prime = 1_000_000_007
    minor = module.determinant_mod(exact_jac[:12, :], prime)
    assert minor == 933379057
    return shape, dict(coefficient_error=coefficient_error, jacobian_error=derivative_error,
                       relative_jacobian_error=relative_error, exact_minor_mod_prime=minor,
                       prime=prime, shape=shape.tolist())


def nonnormal_flat_control(shape):
    """The arbitrary-incidence constant term and its derivatives are explicit."""
    shape = shape.copy()
    shape[10:] = [.1, -.08]
    coeff, jac = physical_quadratic_jet(shape, jacobian=True)
    errors = []
    for axis in range(2):
        sigma = shape[10 + axis]
        z = np.sqrt(1 - sigma*sigma)
        B = np.sqrt(shape[3:6]**2 - sigma*sigma)
        expected = shape[8 + axis] + (6 + 2*shape[7] + shape[6])*sigma/z + np.sum(3*sigma/B)
        errors.append(abs(coeff[axis, 0] - expected))
        gradient = np.zeros(12)
        gradient[3:6] = -3*sigma*shape[3:6]/B**3
        gradient[6:8] = [sigma/z, 2*sigma/z]
        gradient[8 + axis] = 1
        gradient[10 + axis] = ((6 + 2*shape[7] + shape[6])/z**3
                               + np.sum(3*shape[3:6]**2/B**3))
        errors.extend(abs(jac[10*axis] - gradient))
    error = float(max(errors))
    assert error < 2e-12
    return dict(arbitrary_incidence_constant_and_jacobian_error=error,
                beam_sines=shape[10:].tolist())


def inverse_controls(normal_shape):
    exact_normal = physical_quadratic_jet(normal_shape)
    normal, normal_info = invert_physical_jet(exact_normal, wedge_scale=.1)
    normal_error = float(np.max(abs(normal-normal_shape)))
    assert normal_info['success'] and normal_error < 2e-9

    # One fixed coefficient fixture is shared by BOTH inversion modes.
    nonnormal = normal_shape.copy()
    nonnormal[10:] = [.0002, -.0001]
    exact = physical_quadratic_jet(nonnormal)
    square, square_info = invert_physical_jet(exact, wedge_scale=.1, selection='square')
    all_rows, all_info = invert_physical_jet(exact, wedge_scale=.1, selection='all')
    square_error = float(np.max(abs(square-nonnormal)))
    all_error = float(np.max(abs(all_rows-nonnormal)))
    assert square_info['success'] and square_error > 1
    assert not square_info['all_coefficients_consistent']
    assert square_info['all_coefficients_residual_inf'] > 1e-4
    assert all_info['success'] and all_error < 2e-7

    # Off-image coefficient data should be classified by stationarity, not
    # mislabeled an exact twenty-coefficient root.
    perturbed = exact.copy()
    perturbed[1, 7] += 1e-9
    _, perturbed_info = invert_physical_jet(perturbed, initial_shape=all_rows,
                                           selection='all', wedge_scale=.1)
    assert perturbed_info['success'] and perturbed_info['stationary']
    assert not perturbed_info['all_coefficients_consistent']
    assert perturbed_info['initial_source'] == 'supplied_shape_proposal'
    assert perturbed_info['accuracy_certified'] is False

    native = shape_to_native(all_rows, [2.4,.7,.2], [3.,-8.,11.])
    adapter_error = float(np.max(abs(native_to_shape(native)-all_rows)))
    assert adapter_error < 2e-15
    _, budget = invert_physical_jet(exact, selection='all', max_nfev=1, wedge_scale=.1)
    assert not budget['success'] and budget['nfev'] == 1
    rank_deficient = normal_shape.copy()
    rank_deficient[8:10] = 0.
    _, rank_refusal = invert_physical_jet(physical_quadratic_jet(rank_deficient),
                                         initial_shape=rank_deficient, wedge_scale=.1)
    assert not rank_refusal['success'] and rank_refusal['solver_status'] == -1
    assert rank_refusal['scaled_residual_inf'] == 0
    refusals = 0
    for action in (lambda: physical_quadratic_jet(np.zeros(12)),
                   lambda: physical_quadratic_jet(np.full(12, np.nan)),
                   lambda: invert_physical_jet(np.zeros((2,10))),
                   lambda: invert_physical_jet(exact, wedge_scale=0),
                   lambda: invert_physical_jet(exact, max_nfev=True)):
        try:
            action()
        except (PhysicalJetError, ValueError):
            refusals += 1
        else:
            raise AssertionError('Invalid coefficient request was accepted')
    return dict(scope='finite coefficient maps only; no optical sample or recovery',
                normal_inverse_error=normal_error, normal_inverse=normal_info,
                nonnormal_fixture=nonnormal.tolist(),
                square_false_root_error=square_error, square_false_root=square.tolist(),
                square_inverse=square_info, all_coefficients_inverse_error=all_error,
                all_coefficients_inverse=all_info, off_image_stationary_fit=perturbed_info,
                native_adapter_error=adapter_error, budget_refusal=budget,
                exact_residual_rank_refusal=rank_refusal,
                invalid_input_refusals=refusals)


def cubic_controls(normal_shape):
    """Independent cubic coefficient/Jacobian parity and a zero-source inverse."""
    sys.path.insert(0, str(ROOT/'experiments'))
    from cubic_coefficient_rank_control import normal_odd_cubic
    from quadratic_jet_rank_control import normal_jet, normal_beam_column
    from risley_lattice.normal_cubic_init import normal_cubic_readout

    aa, nn = sp.symbols('A1:4'), sp.symbols('n1:4')
    d, g = sp.symbols('d g')
    parameters = (*aa, *nn, d, g)
    values = tuple(sp.Rational(str(Fraction(v).limit_denominator(1000))) for v in normal_shape[:8])
    odd, powers = normal_odd_cubic(aa, nn, d, g)
    exact_odd = odd.subs(dict(zip(parameters, values)))
    odd_jac = odd.jacobian(parameters).subs(dict(zip(parameters, values)))
    source = normal_jet(values[:3], values[3:6], values[6], values[7], 1)
    beam = normal_beam_column(values[:3], values[3:6], values[6], values[7], 0)
    expected_coeff = np.zeros((2,20))
    expected_jac = np.zeros((40,12))
    for axis in range(2):
        for i, power in enumerate(powers):
            target = CUBIC_POWERS.index(tuple(power))
            expected_coeff[axis, target] = float(exact_odd[i])
            expected_jac[20*axis+target, :8] = np.array(odd_jac[i, :], float).ravel()
        for index in (0,4,5,6,7,8,9):
            expected_jac[20*axis+index, 8+axis] = float(source[index])
            expected_jac[20*axis+index, 10+axis] = float(beam[index])
    zero_source = normal_shape.copy()
    zero_source[8:] = 0.
    coeff, jac = physical_cubic_jet(zero_source, jacobian=True)
    coefficient_error = float(np.max(abs(coeff-expected_coeff)))
    jacobian_error = float(np.max(abs(jac-expected_jac)))
    assert coefficient_error < 2e-13 and jacobian_error < 2e-12

    # The same beam perturbation as the quadratic comparison, with zero
    # source offsets. The cubic algebra supplies its own data-only preseed.
    nonnormal = zero_source.copy()
    nonnormal[10:] = [.0002, -.0001]
    cubic = physical_cubic_jet(nonnormal)
    quadratic, qjac = physical_quadratic_jet(nonnormal, jacobian=True)
    _, cjac = physical_cubic_jet(nonnormal, jacobian=True)
    lower_rows = list(range(10)) + list(range(20,30))
    lower_error = float(max(np.max(abs(cubic[:, :10]-quadratic)),
                            np.max(abs(cjac[lower_rows]-qjac))))
    assert lower_error < 2e-13
    branches, _ = normal_cubic_readout(cubic[0, 1:4],
        dict(zip(CUBIC_POWERS[10:], cubic[0, 10:])))
    assert len(branches) == 1
    seed = np.r_[branches[0]['shape8'], cubic[:, 0], 0., 0.]
    result, info = invert_physical_cubic_jet(cubic, initial_shape=seed, wedge_scale=.1)
    error = float(np.max(abs(result-nonnormal)))
    assert info['success'] and error < 2e-8
    assert info['degree'] == 3 and len(info['selected_rows']) == 40
    return dict(scope='cubic coefficient algebra only; no optical record evaluated',
                normal_zero_source_coefficient_error=coefficient_error,
                normal_zero_source_jacobian_error=jacobian_error,
                quadratic_prefix_error=lower_error, nonnormal_zero_source_shape=nonnormal.tolist(),
                preseed_branches=len(branches), preseed_error=float(np.max(abs(seed-nonnormal))),
                full40_inverse_error=error, full40_inverse=info)


def main():
    elementary = elementary_ad_control()
    shape, rank = rank_witness_control()
    result = dict(scope='analytic coefficient and local coefficient-inverse controls only',
                  shape_order=list(SHAPE_NAMES), coefficient_order=list(COEFFICIENT_NAMES),
                  optical_records_evaluated=0, elementary=elementary, rank_witness=rank,
                  arbitrary_incidence=nonnormal_flat_control(shape),
                  inverse=inverse_controls(shape), cubic=cubic_controls(shape))
    output = ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', jacobian_error=rank['jacobian_error'],
                         normal_inverse_error=result['inverse']['normal_inverse_error'],
                         all20_inverse_error=result['inverse']['all_coefficients_inverse_error'],
                         square_false_root_error=result['inverse']['square_false_root_error'],
                         cubic_full40_inverse_error=result['cubic']['full40_inverse_error'],
                         output=str(output)), indent=2))


if __name__ == '__main__':
    main()
