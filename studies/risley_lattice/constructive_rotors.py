"""Local rotor readout for the constructive finite-record theorem.

The first call uses a rank-three Hankel/Prony fit on first differences. All
63 cubic (or optionally 129 quartic) columns are fit without ridge, merging, or truncating
accepted singular values. A cached chart bypasses Prony and freezes labels,
frequency bounds, and signed phase branches. This is a numerical proposal
mechanism, not an optical recovery or deterministic accuracy certificate.
"""
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .model import DT, LO, HI


class RotorFitError(ValueError):
    """The requested local numerical rotor chart is unavailable."""


def lattice_labels(degree=3):
    if not isinstance(degree, (int, np.integer)) or degree not in (3, 4):
        raise RotorFitError("Lattice degree must be 3 or 4")
    return np.array(sorted(
        (m for m in product(range(-degree, degree+1), repeat=3)
         if sum(map(abs, m)) <= degree),
        key=lambda m: (sum(map(abs, m)), m)), dtype=int)


LABELS = lattice_labels(3)
ZERO_ROW = int(np.flatnonzero(np.all(LABELS == 0, axis=1))[0])
FUNDAMENTAL_ROWS = np.array([
    int(np.flatnonzero(np.all(LABELS == np.eye(3, dtype=int)[i], axis=1))[0])
    for i in range(3)])


@dataclass(frozen=True)
class RotorChart:
    """A data-derived fixed local root and signed-phase chart.

    The reference is a starting point, never a known physical speed. Reuse
    this object unchanged in all evaluations of one defect-correction run.
    """
    reference_frequencies: tuple
    lower_frequencies: tuple
    upper_frequencies: tuple
    phase_signs: tuple
    reference_phases_deg: tuple
    dt: float
    n_points: int
    degree: int = 3


@dataclass
class RotorFit:
    ok: bool
    status: str
    frequencies: np.ndarray | None = None
    phases_deg: np.ndarray | None = None
    signed_amplitudes: np.ndarray | None = None
    labels: np.ndarray = field(default_factory=lambda: LABELS.copy())
    coefficients: np.ndarray | None = None
    chart: RotorChart | None = None
    diagnostics: dict = field(default_factory=dict)


def _signal(pattern, dt):
    raw = np.asarray(pattern)
    if raw.ndim == 2 and raw.shape[1] == 2:
        if np.iscomplexobj(raw):
            raise RotorFitError("Two-axis positions must be real")
        z = np.asarray(raw[:, 0], float) + 1j*np.asarray(raw[:, 1], float)
    elif raw.ndim == 1:
        z = np.asarray(raw, complex)
    else:
        raise RotorFitError("Expected ordered two-axis positions or a complex trace")
    if len(z) < 66 or not np.isfinite(z).all():
        raise RotorFitError("The cubic local chart needs at least 66 finite samples")
    if np.ndim(dt) != 0 or not np.isfinite(dt) or dt <= 0:
        raise RotorFitError("Expected positive sample spacing")
    if not np.isfinite(np.linalg.norm(z-z.mean())):
        raise RotorFitError("Signal scale overflow")
    return z, np.arange(len(z), dtype=float)*float(dt)


def prony_frequencies(pattern, *, dt=DT, rank_rtol=1e-12, method="hankel"):
    """Rank-three Prony initialization on the original first differences.

    The default rank-three Hankel pencil uses the full time span more stably
    than a short autoregressive recurrence. The latter is available as
    method='recurrence'. Both share the theorem's isolated three-exponential
    small-perturbation limit. The pencil truncates only this INITIALIZER;
    the subsequent full lattice fit never truncates accepted columns.
    Root moduli are diagnostic; no phase is read from differenced amplitudes.
    """
    z, _ = _signal(pattern, dt)
    difference = np.diff(z)
    scale = float(np.linalg.norm(difference))
    if scale == 0:
        raise RotorFitError("No varying signal for Prony initialization")
    if not 0 < rank_rtol < 1:
        raise RotorFitError("Invalid Prony rank tolerance")
    d = difference/scale
    if method == "hankel":
        width = min(80, len(d)//2)
        hankel = np.lib.stride_tricks.sliding_window_view(d, width)
        u, singular, _ = np.linalg.svd(hankel, full_matrices=False)
        if singular[2] <= rank_rtol*singular[0]:
            raise RotorFitError("Prony Hankel matrix has fewer than three resolved components")
        basis = u[:, :3]
        shift, _, rank, _ = np.linalg.lstsq(basis[:-1], basis[1:], rcond=rank_rtol)
        if rank != 3:
            raise RotorFitError("Prony shift map is numerically rank deficient")
        roots = np.linalg.eigvals(shift)
        diagnostics = dict(method="rank3_first_difference_hankel_prony",
                           hankel_shape=list(hankel.shape),
                           retained_rank=3,
                           retained_condition=float(singular[0]/singular[2]),
                           fourth_to_third_singular_ratio=float(singular[3]/singular[2]),
                           initializer_rank_projection=True)
    elif method == "recurrence":
        windows = np.lib.stride_tricks.sliding_window_view(d, 4)
        recurrence, _, rank, singular = np.linalg.lstsq(
            windows[:, :3], -windows[:, 3], rcond=rank_rtol)
        if rank != 3 or singular[-1] <= rank_rtol*singular[0]:
            raise RotorFitError("Prony recurrence is numerically rank deficient")
        roots = np.roots(np.r_[1.0, recurrence[::-1]])
        diagnostics = dict(method="overdetermined_first_difference_prony",
                           recurrence_windows=int(len(windows)), recurrence_rank=int(rank),
                           recurrence_condition=float(singular[0]/singular[-1]),
                           recurrence_relative_residual=float(np.linalg.norm(
                               windows[:, :3]@recurrence+windows[:, 3])/
                               np.linalg.norm(windows[:, 3])),
                           initializer_rank_projection=False)
    else:
        raise RotorFitError("Prony method must be 'hankel' or 'recurrence'")
    if not np.isfinite(roots).all() or np.any(np.abs(roots) <= 1e-12):
        raise RotorFitError("Prony produced an invalid root")
    frequencies = np.angle(roots)/(2*np.pi*dt)
    order = np.lexsort((frequencies, -np.abs(frequencies)))
    frequencies, roots = frequencies[order], roots[order]
    if np.any(frequencies < LO[:3]) or np.any(frequencies > HI[:3]):
        raise RotorFitError("Prony frequencies lie outside the native speed prior")
    separation = min(abs(roots[i]-roots[j]) for i in range(3) for j in range(i))
    if separation <= 1e-8:
        raise RotorFitError("Prony roots do not define separated labels")
    diagnostics.update(
        root_moduli=np.abs(roots).tolist(), root_separation=float(separation),
        initial_frequencies=frequencies.tolist())
    return frequencies, diagnostics


class _LatticeProblem:
    """SVD-based unregularized variable projection and its full derivative."""
    def __init__(self, z, t, rank_rtol, degree=3):
        self.labels = lattice_labels(degree)
        if len(z) < len(self.labels)+3:
            raise RotorFitError("Too few samples for the lattice and three frequency directions")
        self.mean = complex(z.mean())
        self.scale = float(np.linalg.norm(z-self.mean)/np.sqrt(len(z)))
        if self.scale == 0:
            raise RotorFitError("No varying signal for lattice refinement")
        self.y = (z-self.mean)/self.scale
        self.t_center = float(t.mean())
        self.t = t-self.t_center
        self.sqrt_n = np.sqrt(len(z))
        self.rank_rtol = rank_rtol
        self.nfev = 0

    def evaluate(self, frequencies, *, jacobian=True):
        self.nfev += 1
        frequencies = np.asarray(frequencies, float)
        e = np.exp(2j*np.pi*np.outer(self.t, self.labels@frequencies))
        u, singular, vh = np.linalg.svd(e/self.sqrt_n, full_matrices=False)
        if singular[-1] <= self.rank_rtol*singular[0]:
            raise RotorFitError("Frequency lattice is numerically rank deficient")
        # No accepted singular value is truncated or regularized.
        coefficient = (vh.conj().T@((u.conj().T@self.y)/singular))/self.sqrt_n
        residual = e@coefficient-self.y
        jac = None
        if jacobian:
            columns = []
            for j in range(3):
                de = e*(2j*np.pi*self.t[:, None]*self.labels[None, :, j])
                direct = de@coefficient
                projected = direct-u@(u.conj().T@direct)
                # Full derivative of the minimized residual, including the
                # term that vanishes only at a zero residual.
                transpose_term = u@((vh@(de.conj().T@residual))/
                                     (self.sqrt_n*singular))
                columns.append(projected-transpose_term)
            jc = np.column_stack(columns)
            jac = np.vstack((jc.real, jc.imag))
        return dict(frequencies=frequencies.copy(), coefficient=coefficient,
                    residual=residual, jacobian=jac,
                    residual_real=np.r_[residual.real, residual.imag],
                    cost=float(np.vdot(residual, residual).real/2),
                    condition=float(singular[0]/singular[-1]),
                    smallest_singular=float(singular[-1]))

    def original_coefficients(self, point):
        c = point["coefficient"]*self.scale*np.exp(
            -2j*np.pi*(self.labels@point["frequencies"])*self.t_center)
        c[ZERO_ROW] += self.mean
        return c


def _local_bounds(initial, radius):
    lower = np.maximum(LO[:3], initial-radius)
    upper = np.minimum(HI[:3], initial+radius)
    lower = np.where(initial > 0, np.maximum(lower, 0.), lower)
    upper = np.where(initial < 0, np.minimum(upper, 0.), upper)
    # Midpoint walls prohibit generator relabeling inside a run.
    for i in range(3):
        for j in range(i):
            middle = (initial[i]+initial[j])/2
            if initial[i] < initial[j]:
                upper[i] = min(upper[i], middle)
                lower[j] = max(lower[j], middle)
            else:
                lower[i] = max(lower[i], middle)
                upper[j] = min(upper[j], middle)
    if np.any(lower >= initial) or np.any(initial >= upper):
        raise RotorFitError("Initial frequencies do not lie inside a local label chart")
    return lower, upper


def lattice_varpro(pattern, initial_frequencies, *, dt=DT, bounds=None,
                   max_nfev=120, rank_rtol=1e-12, gradient_tol=1e-8,
                   degree=3):
    """Local full-column fit; return frequencies, labels, coefficients, diagnostics.

    A damped Gauss-Newton step uses the exact variable-projection Jacobian.
    Rank-deficient trial designs are rejected during backtracking. A small
    residual is not the stopping criterion: stationarity and boundary status
    are returned explicitly. No global-basin assertion is made.
    """
    z, t = _signal(pattern, dt)
    initial = np.asarray(initial_frequencies, float)
    if initial.shape != (3,) or not np.isfinite(initial).all():
        raise RotorFitError("Expected three finite initial signed frequencies")
    if not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise RotorFitError("max_nfev must be a positive integer")
    if not 0 < rank_rtol < 1 or not np.isfinite(gradient_tol) or gradient_tol <= 0:
        raise RotorFitError("Invalid rank or gradient tolerance")
    lower, upper = (_local_bounds(initial, 0.12) if bounds is None else
                    tuple(np.asarray(v, float) for v in bounds))
    if (lower.shape != (3,) or upper.shape != (3,) or
            not np.isfinite(np.r_[lower, upper]).all() or
            np.any(lower >= initial) or np.any(initial >= upper) or
            np.any(lower < LO[:3]) or np.any(upper > HI[:3])):
        raise RotorFitError("Initial frequencies must be strictly inside native local bounds")
    problem = _LatticeProblem(z, t, rank_rtol, degree)
    point = problem.evaluate(initial)
    initial_cost = point["cost"]
    rejected_rank = 0
    accepted_steps = 0
    status = "evaluation_limit"
    frequency_condition = np.inf
    max_step = min(0.04, float(np.min(upper-lower))/3)
    while True:
        r, jac = point["residual_real"], point["jacobian"]
        gradient = jac.T@r
        gradient_inf = float(np.max(np.abs(gradient)))
        if gradient_inf <= gradient_tol:
            status = "stationary"
            break
        if problem.nfev >= max_nfev:
            break
        step, _, rank, singular = np.linalg.lstsq(jac, -r, rcond=rank_rtol)
        frequency_condition = float(singular[0]/singular[-1]) if singular[-1] else np.inf
        if rank != 3:
            status = "frequency_jacobian_rank_loss"
            break
        step *= min(1.0, max_step/max(float(np.max(np.abs(step))), 1e-300))
        alpha = 1.0
        for j, movement in enumerate(step):
            if movement > 0:
                alpha = min(alpha, 0.995*(upper[j]-point["frequencies"][j])/movement)
            elif movement < 0:
                alpha = min(alpha, 0.995*(lower[j]-point["frequencies"][j])/movement)
        descent = float(gradient@step)
        if descent >= 0 or not np.isfinite(descent):
            status = "non_descent_step"
            break
        moved = False
        while alpha > 2**-24 and problem.nfev < max_nfev:
            trial_n = point["frequencies"]+alpha*step
            try:
                trial = problem.evaluate(trial_n)
            except RotorFitError:
                rejected_rank += 1
                alpha /= 2
                continue
            if trial["cost"] <= point["cost"]+1e-4*alpha*descent:
                point = trial
                accepted_steps += 1
                moved = True
                break
            alpha /= 2
        if not moved:
            status = "evaluation_limit" if problem.nfev >= max_nfev else "line_search_stalled"
            break
    n = point["frequencies"]
    relative_margin = np.minimum(n-lower, upper-n)/(upper-lower)
    boundary_hit = bool(np.min(relative_margin) < 1e-6)
    r, jac = point["residual_real"], point["jacobian"]
    gradient_inf = float(np.max(np.abs(jac.T@r)))
    jac_singular = np.linalg.svd(jac, compute_uv=False)
    frequency_condition = float(jac_singular[0]/jac_singular[-1]) if jac_singular[-1] else np.inf
    frequency_rank = int(np.sum(jac_singular > rank_rtol*jac_singular[0]))
    stationary = gradient_inf <= gradient_tol and frequency_rank == 3
    if frequency_rank != 3:
        status = "frequency_jacobian_rank_loss"
    original = problem.original_coefficients(point)
    raw_residual = point["residual"]*problem.scale
    diagnostics = dict(
        status=status, stationary=bool(stationary), boundary_hit=boundary_hit,
        nfev=int(problem.nfev), accepted_steps=accepted_steps,
        rejected_rank_trials=rejected_rank, lattice_columns=len(problem.labels),
        lattice_degree=degree,
        amplitude_regularization="none", line_merging=False,
        lattice_condition=point["condition"],
        lattice_smallest_normalized_singular=point["smallest_singular"],
        frequency_jacobian_condition=frequency_condition,
        frequency_jacobian_rank=frequency_rank,
        normalized_gradient_inf=gradient_inf, gradient_tolerance=gradient_tol,
        initial_normalized_cost=initial_cost, final_normalized_cost=point["cost"],
        complex_residual_inf=float(np.max(np.abs(raw_residual))),
        complex_residual_rms=float(np.sqrt(np.mean(np.abs(raw_residual)**2))),
        data_rms=problem.scale, lower_frequencies=lower.tolist(),
        upper_frequencies=upper.tolist(), relative_boundary_margin=relative_margin.tolist(),
        accuracy_certified=False, optical_validity_checked=False)
    return n.copy(), problem.labels.copy(), original, diagnostics


def _phases(coefficients, data_scale, signs=None, labels=LABELS):
    rows = [int(np.flatnonzero(np.all(labels == np.eye(3, dtype=int)[i], axis=1))[0])
            for i in range(3)]
    fundamental = coefficients[rows]
    if np.any(np.abs(fundamental) <= 1e-10*data_scale):
        raise RotorFitError("A fundamental amplitude is numerically unresolved")
    if signs is None:
        signs = np.where(fundamental.real >= 0, 1, -1)
    else:
        signs = np.asarray(signs, int)
        if signs.shape != (3,) or np.any(np.abs(signs) != 1):
            raise RotorFitError("Invalid cached phase signs")
    phases = np.rad2deg(np.angle(fundamental*signs))
    if np.any(phases < LO[6:9]) or np.any(phases > HI[6:9]):
        raise RotorFitError("Fundamental phase leaves the fixed native signed sector")
    return phases, signs*np.abs(fundamental), signs


def fit_constructive_rotors(pattern, *, chart=None, dt=DT, max_nfev=120,
                            chart_radius_hz=0.12, rank_rtol=1e-12,
                            gradient_tol=1e-8, degree=None):
    """Data-only rotor proposal, or reevaluation on an unchanged cached chart.

    A cached chart bypasses Prony entirely. Returned frequencies/phases stay
    in its original labels; no physical prism order is selected here. The
    caller must keep its separate physical-order chart fixed as well.
    Degree defaults to 3 for a new chart and inherits a cached chart's degree.
    """
    diagnostics = dict(accuracy_certified=False, optical_validity_checked=False)
    frequencies = coefficients = phases = amplitudes = None
    labels = LABELS.copy()
    try:
        z, _ = _signal(pattern, dt)
        if degree is None:
            degree = chart.degree if isinstance(chart, RotorChart) else 3
        labels = lattice_labels(degree)
        if chart is None:
            if not np.isfinite(chart_radius_hz) or chart_radius_hz <= 0:
                raise RotorFitError("Expected a positive local chart radius")
            initial, prony = prony_frequencies(z, dt=dt, rank_rtol=rank_rtol)
            diagnostics["prony"] = prony
            lower, upper = _local_bounds(initial, chart_radius_hz)
            signs = None
        else:
            if not isinstance(chart, RotorChart):
                raise RotorFitError("Expected a RotorChart")
            if chart.n_points != len(z) or chart.dt != float(dt):
                raise RotorFitError("Cached rotor chart belongs to a different sample grid")
            if chart.degree != degree:
                raise RotorFitError("Cached rotor chart belongs to a different lattice degree")
            initial = np.asarray(chart.reference_frequencies, float)
            lower = np.asarray(chart.lower_frequencies, float)
            upper = np.asarray(chart.upper_frequencies, float)
            signs = chart.phase_signs
            diagnostics["prony"] = dict(method="bypassed_cached_chart")
        frequencies, labels, coefficients, fit_info = lattice_varpro(
            z, initial, dt=dt, bounds=(lower, upper), max_nfev=max_nfev,
            rank_rtol=rank_rtol, gradient_tol=gradient_tol, degree=degree)
        diagnostics.update(fit_info)
        phases, amplitudes, signs = _phases(coefficients, fit_info["data_rms"], signs, labels)
        if chart is None:
            chart = RotorChart(tuple(frequencies), tuple(lower), tuple(upper),
                               tuple(int(s) for s in signs), tuple(phases),
                               float(dt), len(z), degree)
        ok = bool(fit_info["stationary"] and not fit_info["boundary_hit"])
        status = "ok" if ok else ("chart_boundary" if fit_info["boundary_hit"] else fit_info["status"])
        return RotorFit(ok, status, frequencies, phases, amplitudes,
                        labels, coefficients, chart, diagnostics)
    except (RotorFitError, np.linalg.LinAlgError) as exc:
        diagnostics["failure"] = str(exc)
        return RotorFit(False, str(exc), frequencies, phases, amplitudes,
                        labels, coefficients, chart, diagnostics)
