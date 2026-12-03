"""Data-only search for a certified ambiguity of the actual observation.

Weak Jacobian directions and constrained profile fits only propose endpoints.
The decision uses ``ambiguity.certify_pair`` on every observation and on both
physical endpoints in the original 18-coordinate prior. Search failure and
budget exhaustion return UNRESOLVED, never an impossibility or uniqueness claim.
"""
import hashlib
import time

import numpy as np
from scipy.optimize import least_squares

from .ambiguity import certify_pair
from .model import DT, LO, HI, NAMES
from .precision import smooth_jacobian
from .separable import affine_geometry, LINEAR


class _BudgetExpired(Exception):
    pass


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _scalar(value, name, *, positive=False):
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite real scalar")
    result = float(raw)
    if not np.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"Invalid {name}")
    return result


def find_actual_ambiguity(x18, pattern, *, eta, tolerance=0.001,
                          time_limit=None, max_seconds=30.,
                          max_directions=6, max_nfev=160,
                          clock="binary64_arange"):
    """Find two physical systems incompatible with a common accuracy guarantee.

    ``x18`` must be an in-prior numerical estimate, obtained without supplying
    the truth. It is independently checked against this record before search.
    Every successful result proves that no single estimate can be within the
    requested native-coordinate tolerances of every system compatible with
    *this actual record* and the declared hard componentwise error ``eta``.

    No parameters are assumed known. Fixing one coordinate during a proposal
    fit constructs a separated endpoint; it does not narrow the inference
    prior. All 18 coordinates remain unknown in the final two-system claim.
    The scope is the sampled independent-axis model and ivx's arithmetic
    assumptions. It does not prove absence of a solution, global uniqueness,
    or impossibility at a different observation/error allowance/tolerance.
    ``clock='ideal_k_over_20'`` verifies exact rational sample times; numerical
    proposal fits may still use binary64 times because they do not decide NO.
    """
    start = time.monotonic()
    if np.iscomplexobj(x18) or np.iscomplexobj(pattern):
        raise ValueError("Estimate and observations must be real")
    x = np.asarray(x18, dtype=float).copy()
    y = np.asarray(pattern, dtype=float)
    if x.shape != (18,) or not np.isfinite(x).all() or np.any(x < LO) or np.any(x > HI):
        raise ValueError("Expected a finite in-prior 18-vector")
    if y.ndim != 2 or y.shape[1] != 2 or len(y) < 1 or not np.isfinite(y).all():
        raise ValueError("Expected nonempty finite observations with shape (n, 2)")
    eta = _scalar(eta, "eta")
    seconds = _scalar(max_seconds, "max_seconds", positive=True)
    duration = len(y) * DT if time_limit is None else _scalar(time_limit, "time_limit", positive=True)
    if clock not in ("binary64_arange", "ideal_k_over_20"):
        raise ValueError("Unsupported clock")
    if clock == "ideal_k_over_20":
        ideal_duration = len(y) / 20.
        if time_limit is not None and duration not in (ideal_duration, len(y) * DT):
            raise ValueError("The ideal_k_over_20 clock requires time_limit=n_samples/20")
        duration = ideal_duration
    raw_tol = np.asarray(tolerance)
    if raw_tol.dtype.kind not in "iuf" or raw_tol.shape not in ((), (18,)):
        raise ValueError("tolerance must be a real scalar or 18-vector")
    tol = np.broadcast_to(raw_tol.astype(float), (18,)).copy()
    if not np.isfinite(tol).all() or np.any(tol <= 0):
        raise ValueError("tolerance must be finite and positive")
    for name, value in (("max_directions", max_directions), ("max_nfev", max_nfev)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if max_directions > 18:
        raise ValueError("max_directions cannot exceed 18")
    deadline = start + seconds
    result = dict(status="unresolved", model="independent_axis", eta=eta,
                  tolerance=tol.tolist(), grid=dict(n_samples=len(y), time_limit=duration,
                                                  all_samples=True, clock=clock),
                  proposal_clock="binary64_arange",
                  record_sha256=hashlib.sha256(np.asarray(y, dtype="<f8").tobytes()).hexdigest(),
                  budget=dict(max_seconds=seconds, max_directions=int(max_directions),
                              max_nfev_per_endpoint=int(max_nfev)),
                  trials=[], global_accuracy="unresolved")

    def check_budget():
        if time.monotonic() >= deadline:
            raise _BudgetExpired

    def finish(reason):
        result.update(reason=reason, seconds=time.monotonic() - start)
        return result

    def pair(a, b):
        if clock == "ideal_k_over_20":
            from .decision_clock import certify_actual_pair_ideal
            proof = certify_actual_pair_ideal(a, b, y, eta=eta, tolerance=tol)
            bounds = proof.get("observation_bounds", [])
            proof["actual_observation_eta"] = (max(bounds) if bounds and all(
                value is not None for value in bounds) else None)
            return proof
        return certify_pair(a, b, n_points=len(y), time_limit=duration,
                            pattern=y, eta=eta, tolerance=tol)

    def verify(a, b, route):
        check_budget()
        proof = pair(a, b)
        result["trials"].append(dict(route=route, endpoint_physics=bool(proof["ok"]),
            actual_observation_eta=proof.get("actual_observation_eta"),
            certified=bool(proof.get("actual_accuracy_impossible", False))))
        if proof.get("actual_accuracy_impossible", False):
            # The actual-observation predicate, not the easier midpoint-record
            # predicate, is the sole decision gate.
            result.update(status="proved_unrecoverable",
                decision="accuracy_impossible_at_declared_tolerance",
                global_accuracy="proved_impossible_at_declared_tolerance",
                endpoints=[a.tolist(), b.tolist()], proof=_plain(proof),
                offending_coordinates=[NAMES[j] for j in np.flatnonzero(proof["exceeds_tolerance"])])
            return True
        return False

    def profile(seed, coordinate, fixed_value):
        free = np.arange(18) != coordinate
        base = seed.copy()
        base[coordinate] = fixed_value
        scale = HI[free] - LO[free]
        best = [base.copy(), np.inf]

        def unpack(q):
            v = base.copy()
            v[free] = q
            return v

        def fun(q):
            check_budget()
            v = unpack(q)
            offset, design = affine_geometry(v, len(y), duration)
            residual = (offset + design @ v[LINEAR] - y.ravel()) / eta
            value = float(np.max(abs(residual)))
            if value < best[1]:
                best[:] = [v.copy(), value]
            return residual

        def jac(q):
            check_budget()
            return smooth_jacobian(unpack(q), len(y), duration)[:, free] / eta

        fitted = least_squares(fun, np.clip(base[free], LO[free], HI[free]),
            jac=jac, bounds=(LO[free], HI[free]), x_scale=scale,
            ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=max_nfev)
        # Least squares may favor an endpoint with a worse componentwise
        # maximum. Keep the best evaluated actual-record candidate instead.
        fun(fitted.x)
        return best[0], dict(nfev=int(fitted.nfev), scaled_max_residual=best[1])

    try:
        check_budget()
        reference = pair(x, x)
        result["reference"] = _plain(reference)
        if not reference.get("ok", False):
            return finish("starting_estimate_physical_branch_not_certified")
        if not reference.get("ambiguous_actual_observation", False):
            return finish("starting_estimate_not_proved_compatible")
        if eta == 0:
            return finish("zero_allowance_requires_exact_endpoint_equality")
        check_budget()
        J = smooth_jacobian(x, len(y), duration) * tol
        if not np.isfinite(J).all():
            return finish("nonfinite_proposal_jacobian")
        _, singular_values, vt = np.linalg.svd(J, full_matrices=J.shape[0] < 18)
        result["proposal_singular_values"] = singular_values.tolist()
        directions = vt[::-1][:max_directions] * tol
        profiles = []
        profiled_coordinates = set()
        for index, direction in enumerate(directions):
            check_budget()
            coordinate = int(np.argmax(abs(direction) / tol))
            # 5% slack makes the strict final separation test insensitive to
            # endpoint subtraction rounding. The interval proof decides it.
            step = direction * (1.05 * tol[coordinate] / abs(direction[coordinate]))
            if step[coordinate] < 0:
                step = -step
            proposals = [(x - step, x + step, "symmetric"),
                         (x.copy(), x + 2 * step, "positive"),
                         (x - 2 * step, x.copy(), "negative")]
            feasible = [(a, b, label) for a, b, label in proposals
                        if np.all(a >= LO) and np.all(a <= HI)
                        and np.all(b >= LO) and np.all(b <= HI)]
            for a, b, label in feasible:
                if verify(a, b, f"weak_direction:{index}:{label}"):
                    return finish("two_physical_endpoints_fit_the_actual_observation")
            if feasible and coordinate not in profiled_coordinates:
                profiles.append((index, coordinate, *feasible[0]))
                profiled_coordinates.add(coordinate)
        for index, coordinate, a, b, label in profiles:
            check_budget()
            try:
                pa, info_a = profile(a, coordinate, a[coordinate])
                pb, info_b = profile(b, coordinate, b[coordinate])
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                result["trials"].append(dict(route=f"profile:{coordinate}", reason=str(error)))
                continue
            result["trials"].append(dict(route=f"profile_fit:{coordinate}",
                                         endpoints=[info_a, info_b]))
            if verify(pa, pb, f"profile:{index}:{NAMES[coordinate]}:{label}"):
                return finish("two_physical_endpoints_fit_the_actual_observation")
        return finish("bounded_candidate_search_found_no_certified_witness")
    except _BudgetExpired:
        return finish("search_budget_exhausted")
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        result["proposal_error"] = str(error)
        return finish("proposal_computation_failed")
