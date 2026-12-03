"""Executable fixed-chart construction; numerical proposals are not certificates.

This composes the September22 finite-record construction.  No forward model is
called on import, during seeding, or without an explicit ``forward`` callback
to the correction driver.  The independent point validator is opt-in and uses
the interval model.  The implementation has polynomial controls; it has not
established optical recovery, a useful basin, or full-prior coverage.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from .model import DT, HI, LO, RG, T_OBS, T_PTS
from .quadratic_init import INDEX, monomials, normal_quadratic_readout
from .constructive_rotors import fit_constructive_rotors
from .physical_jet import (invert_physical_jet, invert_physical_cubic_jet,
                           POWERS as QUADRATIC_POWERS, CUBIC_POWERS,
                           shape_to_native)
from .normal_cubic_init import normal_cubic_readout


class ConstructiveError(ValueError):
    """This numerical construction could not evaluate its chosen local chart."""


@dataclass(frozen=True)
class ConstructiveChart:
    rotor_chart: object
    order: tuple[int, int, int]
    axis: str
    shape_reference: tuple[float, ...]
    wedge_scale: float
    jet_degree: int = 3
    selection: str = 'all'


@dataclass
class ConstructiveCandidate:
    parameters: np.ndarray
    chart: ConstructiveChart
    diagnostics: dict


def _pattern(pattern):
    y = np.asarray(pattern, dtype=float)
    if y.shape != (T_PTS, 2) or not np.isfinite(y).all():
        raise ConstructiveError('Expected the finite native200-by2 ordered scan')
    return y


def _native(parameters):
    v = np.asarray(parameters, dtype=float)
    if v.shape != (18,) or not np.isfinite(v).all():
        raise ConstructiveError('Expected a finite18-vector')
    if np.any(v < LO) or np.any(v > HI):
        raise ConstructiveError('Candidate is outside the native prior')
    return v


def ordered_quadratic_coefficients(coefficients, order):
    """Reorder projected cubic coefficients into the physical jet's20 rows."""
    if tuple(sorted(order)) != (0, 1, 2):
        raise ConstructiveError('Physical order must be a permutation of three rotors')
    powers = [(0, 0, 0)]
    for degree in (1, 2):
        for i in order:
            power = [0, 0, 0]
            power[i] = degree
            powers.append(tuple(power))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        power = [0, 0, 0]
        power[order[i]] = power[order[j]] = 1
        powers.append(tuple(power))
    return np.asarray(coefficients)[:, [INDEX[p] for p in powers]]


def fit_polynomial_projection(pattern, speeds, phases_deg, degree):
    """Finite native least-squares projection, with arbitrary higher-order tail.

    The returned coefficients are NOT claimed to be exact physical jets.
    Unit-column scaling improves arithmetic without changing the fitted space.
    """
    y = _pattern(pattern)
    if degree not in (3, 4):
        raise ConstructiveError('Supported projection degrees are three and four')
    powers = monomials(degree)
    angles = 2*np.pi*np.arange(T_PTS)[:, None]*DT*np.asarray(speeds) + np.deg2rad(phases_deg)
    coefficients, diagnostics = [], []
    for axis, states in enumerate((np.cos(angles), np.sin(angles))):
        E = np.column_stack([np.prod(states**p, axis=1) for p in powers])
        norms = np.linalg.norm(E, axis=0)
        if np.any(norms == 0):
            raise ConstructiveError('Zero polynomial projection column')
        normalized = E/norms
        fitted, _, rank, singular = np.linalg.lstsq(normalized, y[:, axis], rcond=None)
        if rank != len(powers):
            raise ConstructiveError('Numerically deficient polynomial projection')
        coeff = fitted/norms
        coefficients.append(coeff)
        diagnostics.append(dict(rank=int(rank), columns=len(powers),
                                normalized_condition=float(singular[0]/singular[-1]),
                                residual_inf=float(np.max(np.abs(E@coeff-y[:, axis])))))
    return np.asarray(coefficients), powers, diagnostics


def ordered_physical_coefficients(coefficients, powers, order, jet_degree):
    if tuple(sorted(order)) != (0, 1, 2):
        raise ConstructiveError('Physical order must be a permutation of three rotors')
    desired = QUADRATIC_POWERS if jet_degree == 2 else CUBIC_POWERS
    index = {p: i for i, p in enumerate(powers)}
    columns = []
    for physical_power in desired:
        power = [0, 0, 0]
        for i in range(3):
            power[order[i]] = physical_power[i]
        columns.append(index[tuple(power)])
    return np.asarray(coefficients)[:, columns]


def _assemble(shape, rotors, order):
    order = np.asarray(order, dtype=int)
    return _native(shape_to_native(shape, rotors.frequencies[order],
                                   rotors.phases_deg[order]))


def seed_constructive(pattern, *, jet_degree=3, rotor_options=None, shape_options=None):
    """Data-only full18 proposals, with all physical-order/axis charts bounded.

    The native time grid and all18 unknowns are retained.  No truth parameter,
    supplied frequency or known beam is accepted.  Unsuccessful branches are
    recorded; another branch can continue.  No candidate is called physical
    or compatible until an independent point check passes.
    """
    y = _pattern(pattern)
    if jet_degree not in (2, 3):
        raise ConstructiveError('Supported physical jet degrees are two and three')
    ropts, sopts = dict(rotor_options or {}), dict(shape_options or {})
    for reserved in ('chart', 'dt', 'degree'):
        if reserved in ropts:
            raise ConstructiveError(f'Seeding owns rotor option {reserved}')
    for reserved in ('axis', 'initial_shape'):
        if reserved in sopts:
            raise ConstructiveError(f'Seeding owns physical option {reserved}')
    selection = sopts.pop('selection', 'all')
    if selection not in ('square', 'all') or (jet_degree == 3 and selection != 'all'):
        raise ConstructiveError('Cubic construction uses all physical coefficients')
    rotors = fit_constructive_rotors(y, dt=DT, degree=jet_degree+1, **ropts)
    if not rotors.ok:
        return [], dict(status='ROTOR_FRONTEND_FAILED', rotors=rotors.diagnostics,
                        rotor_status=rotors.status, physical_validity_checked=False,
                        accuracy_certified=False)
    coefficients, powers, projection = fit_polynomial_projection(
        y, rotors.frequencies, rotors.phases_deg, jet_degree+1)
    candidates, rejected = [], []
    for order in permutations(range(3)):
        jet = ordered_physical_coefficients(coefficients, powers, order, jet_degree)
        for axis in ('x', 'y'):
            try:
                if jet_degree == 2:
                    initial_shapes = [None]
                else:
                    a = 'xy'.index(axis)
                    cubic = {p: jet[a, i] for i, p in enumerate(CUBIC_POWERS) if sum(p) == 3}
                    branches, branch_info = normal_cubic_readout(jet[a, 1:4], cubic)
                    if not branches:
                        raise ConstructiveError(f'No cubic preseed: {branch_info}')
                    initial_shapes = [np.r_[b['shape8'], jet[:, 0], 0., 0.] for b in branches]
                for initial in initial_shapes:
                    try:
                        scale = sopts.get('wedge_scale')
                        if scale is None:
                            if initial is None:
                                a = 'xy'.index(axis)
                                preseed = normal_quadratic_readout(jet[a, 0], jet[a, 1:4],
                                                                  jet[a, 4:7], jet[a, 7:10])
                                scale = float(np.max(np.abs(preseed['wedge_sines'])))
                            else:
                                scale = float(np.max(np.abs(initial[:3])))
                        fit_options = dict(sopts, wedge_scale=scale)
                        if jet_degree == 2:
                            shape, info = invert_physical_jet(jet, axis=axis, selection=selection, **fit_options)
                        else:
                            shape, info = invert_physical_cubic_jet(jet, initial_shape=initial, **fit_options)
                        if not info['success']:
                            raise ConstructiveError(f'Physical jet solve did not close: {info}')
                        v = _assemble(shape, rotors, order)
                        chart = ConstructiveChart(rotors.chart, tuple(order), axis,
                                                  tuple(map(float, shape)), float(scale),
                                                  jet_degree, selection)
                        candidates.append(ConstructiveCandidate(v, chart, dict(
                            status='NUMERICAL_SEED', rotors=rotors.diagnostics,
                            projection=projection, shape=info,
                            physical_validity_checked=False, accuracy_certified=False)))
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                        rejected.append(dict(order=list(order), axis=axis, reason=str(exc)))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                rejected.append(dict(order=list(order), axis=axis, reason=str(exc)))
    return candidates, dict(status='NUMERICAL_SEEDS' if candidates else 'NO_PHYSICAL_JET_SEED',
                            count=len(candidates), rejected=rejected,
                            rotors=rotors.diagnostics, projection=projection,
                            physical_validity_checked=False, accuracy_certified=False)


def evaluate_chart(pattern, chart, *, rotor_options=None, shape_options=None):
    """Evaluate H on the SAME data-derived rotor/order/sign/shape chart."""
    y = _pattern(pattern)
    if not isinstance(chart, ConstructiveChart):
        raise ConstructiveError('Expected a data-derived ConstructiveChart')
    ropts, sopts = dict(rotor_options or {}), dict(shape_options or {})
    if any(k in ropts for k in ('chart', 'dt', 'degree')):
        raise ConstructiveError('The established rotor chart and native clock are fixed')
    if any(k in sopts for k in ('axis', 'initial_shape', 'wedge_scale', 'selection')):
        raise ConstructiveError('The established physical inverse chart is fixed')
    rotors = fit_constructive_rotors(y, chart=chart.rotor_chart, dt=DT,
                                     degree=chart.jet_degree+1, **ropts)
    if not rotors.ok:
        raise ConstructiveError(f'Cached rotor chart failed: {rotors.status}')
    coefficients, powers, projection = fit_polynomial_projection(
        y, rotors.frequencies, rotors.phases_deg, chart.jet_degree+1)
    jet = ordered_physical_coefficients(coefficients, powers, chart.order, chart.jet_degree)
    if chart.jet_degree == 2:
        shape, info = invert_physical_jet(jet, axis=chart.axis,
                                          initial_shape=np.asarray(chart.shape_reference),
                                          wedge_scale=chart.wedge_scale,
                                          selection=chart.selection, **sopts)
    else:
        shape, info = invert_physical_cubic_jet(jet,
                                                initial_shape=np.asarray(chart.shape_reference),
                                                wedge_scale=chart.wedge_scale, **sopts)
    if not info['success']:
        raise ConstructiveError(f'Cached physical chart failed: {info}')
    return _assemble(shape, rotors, chart.order), dict(rotors=rotors.diagnostics,
                                                      projection=projection, shape=info)


def correction_coordinates(parameters):
    """Native ordering, using wedge and beam sines for additive corrections."""
    v = _native(parameters).copy()
    v[3:6] = np.sin(np.deg2rad(v[3:6]))
    v[14:16] = np.sin(np.deg2rad(v[14:16]))
    return v


def native_coordinates(coordinates):
    v = np.asarray(coordinates, float).copy()
    if v.shape != (18,) or not np.isfinite(v).all():
        raise ConstructiveError('Expected finite18 correction coordinates')
    if np.any(np.abs(v[3:6]) >= 1) or np.any(np.abs(v[14:16]) >= 1):
        raise ConstructiveError('Correction leaves the physical sine branch')
    v[3:6] = np.rad2deg(np.arcsin(v[3:6]))
    v[14:16] = np.rad2deg(np.arcsin(v[14:16]))
    return _native(v)


def correct_constructive(pattern, candidates, *, forward, max_rounds=8,
                         residual_tolerance=1e-9, rotor_options=None,
                         shape_options=None):
    """Bounded round-robin evaluation of theta + H(y) - H(F(theta)).

    ``forward`` is an explicit numerical200-by2 callback.  Its errors and this
    routine's convergence diagnostics carry NO deterministic guarantee.  The
    full-record residual, not merely the correction step, determines numerical
    stopping.  A failed branch cannot silently change its order or block others.
    """
    y = _pattern(pattern)
    if not callable(forward):
        raise ConstructiveError('An explicit forward callback is required')
    if not isinstance(max_rounds, (int, np.integer)) or max_rounds < 0:
        raise ConstructiveError('max_rounds must be a nonnegative integer')
    if not np.isscalar(residual_tolerance) or not np.isfinite(residual_tolerance) or residual_tolerance < 0:
        raise ConstructiveError('Expected a finite nonnegative numerical residual tolerance')
    runs = []
    for candidate in candidates:
        start = _native(candidate.parameters).copy()
        run = dict(parameters=start, chart=candidate.chart, history=[], status='ACTIVE')
        try:
            # The SAME numerical H (including tolerances) must define both
            # H(y) and H(F(theta)); an earlier seed is not interchangeable.
            hy, initial_info = evaluate_chart(y, candidate.chart,
                                               rotor_options=rotor_options,
                                               shape_options=shape_options)
            run.update(parameters=hy, target=correction_coordinates(hy),
                       refreshed_target_diagnostics=initial_info)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            run['status'], run['reason'] = 'CHART_REFUSED', str(exc)
        runs.append(run)
    for iteration in range(max_rounds + 1):
        for run in runs:
            if run['status'] != 'ACTIVE':
                continue
            try:
                v = run['parameters']
                try:
                    modeled = _pattern(forward(v))
                except Exception as exc:
                    # A refused physical branch or ordinary callback failure
                    # cannot prevent another chart's bounded run.  Process
                    # interrupts (BaseException) are intentionally propagated.
                    raise ConstructiveError(f'Forward callback refused ({type(exc).__name__}): {exc}') from exc
                residual = float(np.max(np.abs(modeled-y)))
                item = dict(iteration=iteration, residual_inf=residual)
                run['history'].append(item)
                if residual <= residual_tolerance:
                    run['status'] = 'NUMERICAL_RESIDUAL_MET'
                    continue
                if iteration == max_rounds:
                    run['status'] = 'ITERATION_LIMIT'
                    continue
                hmodeled, diagnostics = evaluate_chart(modeled, run['chart'],
                                                       rotor_options=rotor_options,
                                                       shape_options=shape_options)
                updated = native_coordinates(correction_coordinates(v) + run['target']
                                             - correction_coordinates(hmodeled))
                item['native_step_scaled_inf'] = float(np.max(np.abs(updated-v)/RG))
                item['inverse_diagnostics'] = diagnostics
                run['parameters'] = updated
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                run['status'], run['reason'] = 'CHART_REFUSED', str(exc)
        if all(run['status'] != 'ACTIVE' for run in runs):
            break
    for run in runs:
        run.pop('target', None)
        run['physical_validity_checked'] = False
        run['accuracy_certified'] = False
    return runs


def enclosure_compatibility(midpoint, radius, observations, eta):
    """Deterministic componentwise comparison of supplied value enclosures.

    This pure arithmetic helper does not assert where the enclosures came
    from.  In particular it cannot certify physics or data provenance.
    """
    from .ivx import ihi, ilo, msub
    fm, fr, y = (np.asarray(v, float) for v in (midpoint, radius, observations))
    if fm.shape != fr.shape or fm.shape != y.shape or fm.size == 0:
        raise ConstructiveError('Enclosure and observation shapes must agree')
    if not np.isfinite(np.r_[fm.ravel(), fr.ravel(), y.ravel()]).all() or np.any(fr < 0):
        raise ConstructiveError('Expected finite enclosures with nonnegative radii')
    if not np.isscalar(eta) or not np.isfinite(eta) or eta < 0:
        raise ConstructiveError('eta must be a finite nonnegative hard error allowance')
    rm, rr = msub(fm, fr, y, np.zeros_like(y))
    upper = float(np.max(ihi(np.abs(rm), rr)))
    lower = max(0.0, float(np.max(ilo(np.abs(rm), rr))))
    status = ('COMPATIBLE_POINT' if upper <= eta else
              'INCOMPATIBLE_POINT' if lower > eta else 'UNRESOLVED_POINT')
    return dict(status=status, residual_upper=upper, residual_lower=lower,
                eta=float(eta), compatible=status == 'COMPATIBLE_POINT')


def check_native_candidate(parameters, pattern, *, eta):
    """Opt-in physical and observation check of one native-prior candidate.

    Uses the rigorous fmodel point enclosure under its A-fp/A-libm/A-blas
    assumptions at its stored binary64 native clock.  The caller supplies a
    hard TOTAL observation-discrepancy allowance, including any mismatch to
    other timestamps or floating optical generators.  This does not certify
    distance to the generating hardware or exclude another explanation.
    """
    from .fmodel import forward_point
    from .ivx import MarginError
    y, v = _pattern(pattern), _native(parameters)
    if not np.isscalar(eta) or not np.isfinite(eta) or eta < 0:
        raise ConstructiveError('eta must be a finite nonnegative hard error allowance')
    try:
        fm, fr, margins = forward_point(v, n_points=T_PTS, time_limit=T_OBS)
    except MarginError as exc:
        return dict(status='PHYSICAL_CHECK_REFUSED', reason=str(exc),
                    proved_violation=bool(getattr(exc, 'proved_violation', False)),
                    physical_validity_checked=False, compatible=False,
                    accuracy_certified=False, global_uniqueness_certified=False)
    result = enclosure_compatibility(fm, fr, y.reshape(-1), eta)
    result.update(physical_validity_checked=True, margins=margins,
                  accuracy_certified=False, global_uniqueness_certified=False,
                  scope='One point, native200 stored fmodel times, under interval arithmetic assumptions')
    return result
