"""Analytic physical quadratic/cubic jets and a local coefficient inverse.

The independent variables are the three rotor coordinates, not sample times.
Truncated Taylor algebra propagates the exact transmitted Snell formulas.
Forward automatic differentiation of every coefficient supplies the shape
Jacobian; neither the jet nor its Jacobian uses finite differences. Arithmetic
is floating point, not interval certified. The inverse solves coefficients
only and never evaluates an optical observation record.
"""
from __future__ import annotations

import numpy as np

from .model import LO, HI, SRC, THK
from .quadratic_init import normal_quadratic_readout, QuadraticSeedError


SHAPE_NAMES = ("A1", "A2", "A3", "n1", "n2", "n3", "d_W", "gap",
               "p_x", "p_y", "sigma_x", "sigma_y")
COEFFICIENT_NAMES = ("constant", "l1", "l2", "l3", "q11", "q22", "q33",
                     "q12", "q13", "q23")
POWERS = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
          (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0),
          (1, 0, 1), (0, 1, 1))
_INDEX = {power: i for i, power in enumerate(POWERS)}
DEGREES = np.array([sum(power) for power in POWERS], dtype=int)
CUBIC_POWERS = POWERS + ((3, 0, 0), (0, 3, 0), (0, 0, 3),
                         (2, 1, 0), (2, 0, 1), (1, 2, 0),
                         (0, 2, 1), (1, 0, 2), (0, 1, 2), (1, 1, 1))
CUBIC_COEFFICIENT_NAMES = COEFFICIENT_NAMES + (
    'c111', 'c222', 'c333', 'c112', 'c113', 'c122', 'c223', 'c133', 'c233', 'c123')
CUBIC_DEGREES = np.array([sum(power) for power in CUBIC_POWERS], dtype=int)
_POWERS_BY_DEGREE = {2: POWERS, 3: CUBIC_POWERS}
SELECTED_ROWS = np.arange(12)
SHAPE_LO = np.r_[np.sin(np.deg2rad(LO[3:6])), LO[9:14], LO[16:18],
                 np.sin(np.deg2rad(LO[14:16]))]
SHAPE_HI = np.r_[np.sin(np.deg2rad(HI[3:6])), HI[9:14], HI[16:18],
                 np.sin(np.deg2rad(HI[14:16]))]
SHAPE_SPAN = SHAPE_HI - SHAPE_LO
_PRODUCTS_BY_DEGREE = {}
for _degree, _powers in _POWERS_BY_DEGREE.items():
    _index = {power: i for i, power in enumerate(_powers)}
    _products = tuple((i, j, _index[tuple(x + y for x, y in zip(a, b))])
                      for i, a in enumerate(_powers)
                      for j, b in enumerate(_powers) if sum(a) + sum(b) <= _degree)
    _PRODUCTS_BY_DEGREE[_degree] = np.asarray(_products, dtype=int).T


class PhysicalJetError(QuadraticSeedError):
    """The requested coefficient calculation or local inverse is undefined."""


class _Jet:
    """Polynomial coefficients, each with twelve shape derivatives."""
    __slots__ = ("c", "degree")

    def __init__(self, value=0., *, parameter=None, coefficients=None, degree=2):
        self.degree = degree
        if coefficients is not None:
            self.c = coefficients
            return
        self.c = np.zeros((len(_POWERS_BY_DEGREE[degree]), 13))
        self.c[0, 0] = value
        if parameter is not None:
            self.c[0, 1 + parameter] = 1.

    def constant_dual(self, value):
        coeff = np.zeros_like(self.c)
        coeff[0] = value
        return _Jet(coefficients=coeff, degree=self.degree)

    def cast(self, other):
        if isinstance(other, _Jet):
            if other.degree != self.degree:
                raise PhysicalJetError("Cannot combine Taylor algebras of different degree")
            return other
        return _Jet(other, degree=self.degree)

    def __add__(self, other):
        return _Jet(coefficients=self.c + self.cast(other).c, degree=self.degree)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(coefficients=-self.c, degree=self.degree)

    def __sub__(self, other):
        return self + -self.cast(other)

    def __rsub__(self, other):
        return self.cast(other) + -self

    def __mul__(self, other):
        other = self.cast(other)
        coeff = np.zeros_like(self.c)
        ii, jj, kk = _PRODUCTS_BY_DEGREE[self.degree]
        left, right = self.c[ii], other.c[jj]
        products = np.empty_like(left)
        products[:, 0] = left[:, 0] * right[:, 0]
        products[:, 1:] = (left[:, 1:] * right[:, 0, None]
                           + left[:, 0, None] * right[:, 1:])
        np.add.at(coeff, kk, products)
        return _Jet(coefficients=coeff, degree=self.degree)

    __rmul__ = __mul__

    def reciprocal(self):
        value = self.c[0]
        if not np.isfinite(value).all() or value[0] == 0:
            raise PhysicalJetError("Zero or nonfinite expansion-center denominator")
        inverse = np.r_[1 / value[0], -value[1:] / value[0]**2]
        base = self.constant_dual(inverse)
        delta = (self - self.constant_dual(value)) * base
        square = delta * delta
        polynomial = 1 - delta + square
        if self.degree == 3:
            polynomial = polynomial - square * delta
        return base * polynomial

    def __truediv__(self, other):
        return self * self.cast(other).reciprocal()

    def __rtruediv__(self, other):
        return self.cast(other) * self.reciprocal()

    def sqrt(self):
        value = self.c[0]
        if not np.isfinite(value).all() or value[0] <= 0:
            raise PhysicalJetError("Nonpositive expansion-center square-root branch")
        root = np.sqrt(value[0])
        base = self.constant_dual(np.r_[root, value[1:] / (2 * root)])
        delta = (self - self.constant_dual(value)) / self.constant_dual(value)
        square = delta * delta
        polynomial = 1 + delta / 2 - square / 8
        if self.degree == 3:
            polynomial = polynomial + square * delta / 16
        return base * polynomial


def _validate_shape(shape, *, native_prior=False):
    shape = np.asarray(shape, dtype=float)
    if shape.shape != (12,) or not np.isfinite(shape).all():
        raise PhysicalJetError("Expected twelve finite shape coordinates")
    if (np.any(np.abs(shape[:3]) >= 1) or np.any(shape[3:6] <= 1)
            or np.any(shape[6:8] <= 0) or np.any(np.abs(shape[10:12]) >= 1)):
        raise PhysicalJetError("Shape is outside the transmitted flat-center domain")
    if native_prior and (np.any(shape < SHAPE_LO) or np.any(shape > SHAPE_HI)):
        raise PhysicalJetError("Shape is outside the native physical prior")
    return shape


def physical_quadratic_jet(shape, *, jacobian=False):
    """Return exact-formula degree-two coefficients at independent u=0.

    Shape order is SHAPE_NAMES; output is (2,10), in COEFFICIENT_NAMES order.
    A_i and sigma_a are signed sines. With jacobian=True also return a (20,12)
    chain-rule Jacobian. Positive roots select the transmitted flat-center
    branch. Validity of a finite moving record is not checked by this routine.
    """
    return _physical_jet(shape, 2, jacobian)


def physical_cubic_jet(shape, *, jacobian=False):
    """Return (2,20) center coefficients in CUBIC_POWERS order.

    The first ten columns equal physical_quadratic_jet. With jacobian=True,
    also return the (40,12) analytic shape Jacobian. This is coefficient
    algebra at independent rotor coordinates, never a finite-record fit.
    """
    return _physical_jet(shape, 3, jacobian)


def _physical_jet(shape, degree, jacobian):
    shape = _validate_shape(shape)
    params = [_Jet(value, parameter=i, degree=degree) for i, value in enumerate(shape)]
    amplitude, glass = params[:3], params[3:6]
    distance, gap = params[6:8]
    outputs = []
    for axis in range(2):
        air = params[10 + axis]
        position = params[8 + axis] + SRC * air / (1 - air * air).sqrt()
        for i, (index, length) in enumerate(zip(glass, (gap, gap, distance))):
            rotor = _Jet(degree=degree)
            rotor.c[1 + i, 0] = 1.
            sine = amplitude[i] * rotor
            cosine = (1 - sine * sine).sqrt()
            glass_vertical = (index * index - air * air).sqrt()
            glass_tangent = air / glass_vertical
            tangential = air * cosine + glass_vertical * sine
            outgoing = tangential * cosine - (1 - tangential * tangential).sqrt() * sine
            outgoing_tangent = outgoing / (1 - outgoing * outgoing).sqrt()
            face_tangent = sine / cosine
            position = ((position + THK * glass_tangent)
                        * (1 - face_tangent * outgoing_tangent)
                        / (1 - face_tangent * glass_tangent)
                        + length * outgoing_tangent)
            air = outgoing
        outputs.append(position.c)
    result = np.stack(outputs)
    if not np.isfinite(result).all():
        raise PhysicalJetError("Nonfinite physical coefficient or derivative")
    coefficients = result[:, :, 0]
    return (coefficients, result[:, :, 1:].reshape(-1, 12)) if jacobian else coefficients


def native_to_shape(parameters):
    """Convert a native eighteen-vector to the twelve shape coordinates."""
    v = np.asarray(parameters, dtype=float)
    if v.shape != (18,) or not np.isfinite(v).all():
        raise PhysicalJetError("Expected eighteen finite native parameters")
    if np.any(v < LO) or np.any(v > HI):
        raise PhysicalJetError("Native parameter vector is outside the physical prior")
    return _validate_shape(np.r_[np.sin(np.deg2rad(v[3:6])), v[9:14],
                                 v[16:18], np.sin(np.deg2rad(v[14:16]))], native_prior=True)


def shape_to_native(shape, speeds, phases_deg):
    """Convert shape plus proposed ordered rotors to a native eighteen-vector."""
    shape = _validate_shape(shape, native_prior=True)
    speeds, phases = np.asarray(speeds, float), np.asarray(phases_deg, float)
    if (speeds.shape != (3,) or phases.shape != (3,)
            or not np.isfinite(np.r_[speeds, phases]).all()):
        raise PhysicalJetError("Expected three finite ordered speeds and phases")
    v = np.r_[speeds, np.rad2deg(np.arcsin(shape[:3])), phases,
              shape[3:8], np.rad2deg(np.arcsin(shape[10:12])), shape[8:10]]
    if np.any(v < LO) or np.any(v > HI):
        raise PhysicalJetError("Converted parameters violate the native prior")
    return v


def _normal_preseed(coefficients, axis):
    selected = coefficients[axis]
    try:
        readout = normal_quadratic_readout(selected[0], selected[1:4],
                                          selected[4:7], selected[7:10])
    except QuadraticSeedError as exc:
        raise PhysicalJetError(str(exc)) from exc
    return _validate_shape(np.r_[readout['wedge_sines'], readout['glass'],
                                 readout['d'], readout['gap'],
                                 coefficients[:, 0], 0., 0.], native_prior=True)


def invert_physical_jet(coefficients, *, axis='x', initial_shape=None,
                        max_nfev=100, wedge_scale=1.0, selection='square',
                        coefficient_tolerance=1e-10):
    """Local twelve-unknown coefficient inverse, initialized from the data.

    Returns (shape12, info). Default square rows are all ten coefficients of
    the selected axis, and the other axis's constant and first linear term.
    Both beam coordinates are free. An optional fixed initial_shape keeps a
    previously data-derived branch; no truth or observation record is read.
    selection='all' fits all twenty coefficients and is a separate numerical
    least-squares proposal. success concerns coefficient closure (square) or
    numerical least-squares stationarity (all), with native prior membership.
    It never means optical validity, native accuracy or uniqueness.
    """
    coeff = np.asarray(coefficients, dtype=float)
    if coeff.shape != (2, 10) or not np.isfinite(coeff).all():
        raise PhysicalJetError("Expected two finite ten-coefficient rows")
    if axis not in ('x', 'y') or selection not in ('square', 'all'):
        raise PhysicalJetError("Expected axis x/y and selection square/all")
    axis_index = 0 if axis == 'x' else 1
    if initial_shape is None:
        seed = _normal_preseed(coeff, axis_index)
        initial_source = 'normal_coefficient_readout'
    else:
        seed = _validate_shape(initial_shape, native_prior=True).copy()
        initial_source = 'supplied_shape_proposal'
    selected = (np.arange(20) if selection == 'all' else
                np.r_[np.arange(10) + 10 * axis_index,
                      np.array([0, 1]) + 10 * (1 - axis_index)])
    return _fit_coefficient_map(coeff, seed, selected, degree=2, axis=axis,
                                selection=selection, initial_source=initial_source,
                                max_nfev=max_nfev, wedge_scale=wedge_scale,
                                coefficient_tolerance=coefficient_tolerance)


def invert_physical_cubic_jet(coefficients, *, initial_shape, max_nfev=100,
                              wedge_scale=1.0, coefficient_tolerance=1e-10):
    """Fit all forty cubic coefficients with all twelve shape coordinates free.

    initial_shape must be a previously data-derived proposal in SHAPE_NAMES
    order. It is required so an external normal cubic branch or a fixed
    continuation chart can select the local solve. Numerical stationarity is
    distinct from exact coefficient closure and from optical compatibility.
    Returns (shape12, info), as invert_physical_jet does.
    """
    coeff = np.asarray(coefficients, dtype=float)
    if coeff.shape != (2, 20) or not np.isfinite(coeff).all():
        raise PhysicalJetError("Expected two finite twenty-coefficient rows")
    seed = _validate_shape(initial_shape, native_prior=True).copy()
    return _fit_coefficient_map(coeff, seed, np.arange(40), degree=3, axis='xy',
                                selection='all', initial_source='supplied_shape_proposal',
                                max_nfev=max_nfev, wedge_scale=wedge_scale,
                                coefficient_tolerance=coefficient_tolerance)


def _fit_coefficient_map(coeff, seed, selected, *, degree, axis, selection,
                          initial_source, max_nfev, wedge_scale, coefficient_tolerance):
    if (not isinstance(max_nfev, (int, np.integer)) or isinstance(max_nfev, bool)
            or max_nfev < 1):
        raise PhysicalJetError("Expected a positive integer evaluation budget")
    if (np.ndim(wedge_scale) or not np.isfinite(wedge_scale) or wedge_scale <= 0
            or np.ndim(coefficient_tolerance) or not np.isfinite(coefficient_tolerance)
            or coefficient_tolerance <= 0):
        raise PhysicalJetError("Expected positive finite coefficient scale and tolerance")
    if np.any(seed[:3] == 0):
        raise PhysicalJetError("The local inverse needs a fixed nonzero wedge branch")
    degrees = DEGREES if degree == 2 else CUBIC_DEGREES
    scale = np.power(float(wedge_scale), np.tile(degrees, 2)[selected])
    if not np.isfinite(scale).all() or np.any(scale == 0):
        raise PhysicalJetError("Coefficient scaling overflowed or underflowed")
    target = coeff.reshape(-1)[selected]
    state = dict(shape=None)
    evaluations = 0

    def evaluate(shape):
        nonlocal evaluations
        if state['shape'] is None or not np.array_equal(state['shape'], shape):
            jet, jac = _physical_jet(shape, degree, True)
            evaluations += 1
            state.update(shape=shape.copy(), jet=jet,
                         residual=(jet.reshape(-1)[selected] - target) / scale,
                         jacobian=jac[selected] / scale[:, None])
            if not np.isfinite(state['residual']).all() or not np.isfinite(state['jacobian']).all():
                raise PhysicalJetError("Nonfinite scaled coefficient residual or Jacobian")
        return state.copy()

    lo, hi = SHAPE_LO.copy(), SHAPE_HI.copy()
    lo[:3] = np.where(seed[:3] > 0, 0., lo[:3])
    hi[:3] = np.where(seed[:3] < 0, 0., hi[:3])
    current = seed.copy()
    final = evaluate(current)
    status, message, iterations = 0, 'Coefficient evaluation budget exhausted', 0
    stationary, gradient_measure, step_measure = False, np.inf, np.inf
    while True:
        residual = final['residual']
        scaled_jacobian = final['jacobian'] * SHAPE_SPAN
        step_scaled, _, rank, _ = np.linalg.lstsq(scaled_jacobian, -residual, rcond=None)
        step = SHAPE_SPAN * step_scaled
        gradient = scaled_jacobian.T @ residual
        gradient_measure = float(np.max(np.abs(gradient))
                                 / max(1., np.linalg.norm(scaled_jacobian, ord=2))
                                 / max(1., np.linalg.norm(residual)))
        step_measure = float(np.max(np.abs(step_scaled)))
        stationary = bool(gradient_measure <= coefficient_tolerance
                          and step_measure <= np.sqrt(coefficient_tolerance))
        closed = np.max(np.abs(residual)) <= coefficient_tolerance
        if rank < 12:
            status, message = -1, 'Selected coefficient Jacobian is numerically rank deficient'
            break
        if closed:
            status, message = 1, 'Selected coefficient residual closed'
            break
        if selection == 'all' and stationary:
            status, message = 2, 'All-coefficient least-squares stationarity reached'
            break
        if evaluations >= max_nfev:
            break
        cost = float(residual @ residual)
        directional = float(gradient @ step_scaled)
        fraction, accepted = 1., False
        for _ in range(30):
            proposal = current + fraction * step
            if np.all(proposal >= lo) and np.all(proposal <= hi):
                trial = evaluate(proposal)
                trial_cost = float(trial['residual'] @ trial['residual'])
                if trial_cost <= cost + 1e-4 * fraction * directional:
                    current, final, accepted = proposal, trial, True
                    iterations += 1
                    break
            if evaluations >= max_nfev:
                break
            fraction *= .5
        if not accepted:
            status = 0 if evaluations >= max_nfev else -2
            message = ('Coefficient evaluation budget exhausted' if status == 0
                       else 'No descending in-prior coefficient step')
            break
    # evaluate returns a snapshot, so rejected trials never replace final.
    raw_delta = final['jet'].reshape(-1) - coeff.reshape(-1)
    prior_valid = bool(np.isfinite(current).all() and np.all(current >= SHAPE_LO)
                       and np.all(current <= SHAPE_HI))
    scaled_error = float(np.max(np.abs(final['residual'])))
    all_scaled_error = float(np.max(np.abs(raw_delta)
                                   / np.power(float(wedge_scale), np.tile(degrees, 2))))
    success = (prior_valid and rank == 12 and status > 0
               and (scaled_error <= coefficient_tolerance
                    or (selection == 'all' and stationary)))
    info = dict(success=bool(success), solver_success=bool(status > 0), solver_status=status,
                message=message, nfev=evaluations, iterations=iterations,
                residual_inf=float(np.max(np.abs(raw_delta[selected]))),
                scaled_residual_inf=scaled_error,
                all_coefficients_residual_inf=float(np.max(np.abs(raw_delta))),
                all_coefficients_scaled_residual_inf=all_scaled_error,
                all_coefficients_consistent=bool(all_scaled_error <= coefficient_tolerance),
                normalized_gradient_inf=gradient_measure,
                scaled_newton_step_inf=step_measure, stationary=stationary,
                native_prior_valid=prior_valid, selection=selection, axis=axis, degree=degree,
                selected_rows=selected.tolist(), wedge_scale=float(wedge_scale),
                initial_source=initial_source,
                physical_validity_checked=False, accuracy_certified=False,
                scope='local coefficient inverse; no optical record evaluated')
    return current.copy(), info
