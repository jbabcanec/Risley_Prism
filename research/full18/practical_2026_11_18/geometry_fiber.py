"""Exact primal/dual bounds for the shared four-coordinate scanner geometry.

The normal entry points take the actual 200 observations on k/20. The
conditional fiber calculation can accept a fourteen-dimensional optical box.
Only a full physical point witness is returned by the blind YES proposer.
"""

from fractions import Fraction as Q
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, linprog, lsq_linear

FULL18 = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(FULL18 / name)
    for name in ("certificate_engine", "feasibility_2026_11_18", "total_decision_2026_11_18")
]
import engine
import joint_lp
from witness import check

BOUNDS = ((-5, 5), (-5, 5), (2, 15), (50, 200))


def request(pairs, epsilon, optical_box, bits):
    keys = set(engine.OPTICAL)
    if set(optical_box) not in (keys, set(engine.NAMES)):
        raise ValueError("expected fourteen optical chart coordinates or a full scanner")
    box = {}
    for key in engine.OPTICAL:
        value = optical_box[key]
        if not isinstance(value, (list, tuple)):
            value = (value, value)
        if len(value) != 2:
            raise ValueError("expected a point or a pair of endpoints")
        box[key] = [str(engine.rational(v)) for v in value]
    box.update({k: list(map(str, b)) for k, b in zip(engine.GEOMETRY, BOUNDS)})
    result = {
        "model": engine.MODEL,
        "provenance": "coupled workpiece shared geometry",
        "sampling": {"count": 200, "step": "1/20", "start": "0"},
        "bits": bits,
        "box": box,
        "observations": [[str(engine.rational(v)) for v in p] for p in pairs],
        "epsilon": str(engine.rational(epsilon)),
    }
    engine.validate(result)
    return result


def _rows(req):
    # Trace without data so that an observation disjoint at the proposal
    # geometry cannot truncate coefficients at a later measured time.
    trace = engine.certify({k: v for k, v in req.items() if k not in ("observations", "epsilon")})
    rows, bounds, coverage = joint_lp.extract_rows(req, trace)
    return rows, bounds, coverage, trace


def _system(rows, bounds, epsilon, upper, mode):
    # In minimax mode t is the extra data error. In clearance mode -t is
    # the common positive flight margin with every data row held fixed.
    selector = {
        "minimax": lambda row: row.delta,
        "clearance": lambda row: int(row.strict),
        "joint": lambda row: 1,
    }[mode]
    coeff = [row.a + (Q(-selector(row)),) for row in rows]
    rhs = [
        epsilon * row.delta - row.b - (2 * row.coefficient_error if upper else 0) for row in rows
    ]
    for j, (lo, hi) in enumerate(bounds):
        unit = tuple(Q(i == j) for i in range(5))
        coeff.extend([tuple(-v for v in unit), unit])
        rhs.extend([-lo, hi])
    return coeff, rhs


def _basis_solution(matrix, rhs, indices):
    try:
        active = [matrix[i] for i in indices]
        point = joint_lp._solve(active, [rhs[i] for i in indices])
        dual = joint_lp._solve(list(zip(*active)), (0, 0, 0, 0, -1))
    except ArithmeticError:
        return None
    return point, dual


def _vertex(rows, bounds, epsilon, upper, mode="minimax"):
    """Use HiGHS only to identify five rows, then solve them exactly."""
    matrix, rhs = _system(rows, bounds, epsilon, upper, mode)
    m = len(rows)
    objective = [0, 0, 0, 0, 1]
    A = np.array(matrix, dtype=float)
    initial = np.asarray([(float(lo) + float(hi)) / 2 for lo, hi in bounds] + [0.0])
    # Recenter the LP using rational residual arithmetic. This preserves
    # small band differences that subtracting two binary64 readings loses.
    center = tuple(Q.from_float(v) for v in initial)
    scale = Q(1)
    best = None
    for _ in range(3):
        shifted = [b - sum(a * x for a, x in zip(row, center)) for row, b in zip(matrix, rhs)]
        b = np.array([float(v / scale) for v in shifted])
        result = linprog(
            objective,
            A_ub=A,
            b_ub=b,
            bounds=[(None, None)] * 5,
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not result.success:
            break
        center = tuple(x + scale * Q.from_float(float(v)) for x, v in zip(center, result.x))
        near = np.argsort(abs(result.ineqlin.residual), kind="stable")
        support = list(np.flatnonzero(result.ineqlin.marginals < -1e-12))
        # A rank-deficient geometry matrix can have many tied rows. Keep
        # independent rows (including hardware bounds) to lift a vertex.
        chosen = []
        for i in [*support, *near]:
            if len(chosen) == 5:
                break
            if np.linalg.matrix_rank(A[chosen + [i]]) > len(chosen):
                chosen.append(i)
        bases = [chosen] if len(chosen) == 5 else []
        if len(support) == 5 and support != chosen:
            bases.append(support)
        for indices in bases:
            solved = _basis_solution(matrix, rhs, indices)
            if solved is None:
                continue
            vertex, dual = solved
            geometry = vertex[:4]
            if any(not lo <= x <= hi for x, (lo, hi) in zip(geometry, bounds)):
                continue
            residuals = [
                sum(a * x for a, x in zip(row, geometry)) - b for row, b in zip(matrix[:m], rhs[:m])
            ]
            if any(v > 0 for a, v in zip(matrix, residuals) if not a[-1]):
                continue
            worst = max(v for a, v in zip(matrix, residuals) if a[-1])
            weights = {int(i): w for i, w in zip(indices, dual) if i < m and w > 0}
            cert = None
            if weights:
                norm = sum(weights.values())
                cert = joint_lp.dual_evidence(
                    rows, bounds, epsilon, {i: w / norm for i, w in weights.items()}
                )
            found = {
                "geometry": geometry,
                "primal": worst,
                "dual": cert,
                "data_violation": max(
                    (v for v, row in zip(residuals, rows) if row.delta), default=None
                ),
                "strict": all(v < 0 for v, row in zip(residuals, rows) if row.strict),
            }
            if best is None or worst < best["primal"]:
                best = found
            if worst == vertex[-1] and all(w >= 0 for w in dual):
                return found
        # The corrected basis usually already proves optimality. Zoom into
        # the latest geometry to distinguish close or degenerate active rows.
        scale /= 10**6
    return best


class GeometryFiber:
    """Compile one optical cell for repeated tolerance decisions on the same workpiece."""

    def __init__(self, pairs, optical_box, bits=112):
        self.req = request(pairs, 0, optical_box, bits)
        self.pairs = tuple(tuple(map(Q, p)) for p in self.req["observations"])
        self.rows, self.bounds, self.coverage, trace = _rows(self.req)
        self.obstruction = trace["witness"] if trace["status"] == "excluded" else None
        self.optics = {k: self.req["box"][k] for k in engine.OPTICAL}
        self.point = all(lo == hi for lo, hi in self.optics.values())
        self.fits = {}

    def minimax(self, upper):
        # The optimum geometry of min max |F-y| is independent of epsilon.
        if upper not in self.fits:
            self.fits[upper] = _vertex(self.rows, self.bounds, Q(0), upper)
        return self.fits[upper]

    def decide(self, epsilon):
        epsilon = engine.rational(epsilon)
        if epsilon < 0:
            raise ValueError("negative tolerance")
        base = {
            "scope": "given optical box, full geometry prior",
            "bits": self.req["bits"],
            "optical_box": {k: list(v) for k, v in self.optics.items()},
            "coverage": dict(self.coverage),
        }
        if self.obstruction is not None:
            return base | {
                "status": "FIBER_EXCLUDED",
                "optical_obstruction": self.obstruction.copy(),
            }
        if not self.rows:
            return base | {"status": "PENDING"}
        lower = self.minimax(False) if any(row.delta for row in self.rows) else None
        if lower is None:
            lower = _vertex(self.rows, self.bounds, epsilon, False, mode="joint")
        if lower and lower["dual"]:
            weights = {w["row"]: Q(w["weight"]) for w in lower["dual"]["weights"]}
            base["dual"] = joint_lp.dual_evidence(self.rows, self.bounds, epsilon, weights)
            if base["dual"]["excludes_strict_physical"]:
                return base | {"status": "FIBER_EXCLUDED"}
        if not self.point or not self.coverage["complete_affine_rows"]:
            return base | {"status": "PENDING"}
        upper = self.minimax(True)
        if upper is None:
            return base | {"status": "PENDING"}
        violation = upper["data_violation"] - epsilon
        if violation <= 0 and not upper["strict"]:
            # A zero-flight vertex can minimize the fit alongside genuine
            # scanners. Maximize strict clearance under every closed data band.
            upper = _vertex(self.rows, self.bounds, epsilon, True, mode="clearance")
            if upper is None:
                return base | {"status": "PENDING"}
            violation = upper["data_violation"]
        if upper["strict"]:
            base["rigorous_upper_violation"] = str(violation)
            if violation <= 0:
                chart = {k: endpoints[0] for k, endpoints in self.optics.items()}
                chart.update({k: str(v) for k, v in zip(engine.GEOMETRY, upper["geometry"])})
                verified = check(self.pairs, epsilon, chart)
                if verified["status"] == "YES":
                    return base | {"status": "YES", "chart": chart, "witness": verified}
        return base | {"status": "PENDING"}


def analyze_fiber(pairs, epsilon, optical_box, bits=112):
    """Check all four geometry coordinates jointly on their full native prior."""
    return GeometryFiber(pairs, optical_box, bits).decide(epsilon)


def verify_fiber_exclusion(pairs, epsilon, optical_box, proof):
    """Rebuild the interval rows and replay the optical-box obstruction."""
    if not isinstance(proof, dict) or proof.get("status") != "FIBER_EXCLUDED":
        return False
    try:
        req = request(pairs, epsilon, optical_box, proof["bits"])
        if proof["optical_box"] != {k: req["box"][k] for k in engine.OPTICAL}:
            return False
        rows, bounds, _, trace = _rows(req)
        if "optical_obstruction" in proof:
            return (
                trace["status"] == "excluded" and trace["witness"] == proof["optical_obstruction"]
            )
        d = proof["dual"]
        return (
            Q(d["epsilon"]) == engine.rational(epsilon)
            and d["excludes_strict_physical"]
            and joint_lp.verify_dual(rows, bounds, d)
        )
    except (ArithmeticError, KeyError, ValueError, TypeError):
        return False


GEO = np.array([16, 17, 13, 12])
OPT = np.array([*range(12), 14, 15])


class Profile:
    """Search the fourteen optical axes; solve a bounded geometry LS at every trial."""

    def __init__(self, xy):
        import blind_fit as fit

        self.fit = fit
        self.xy = xy
        self.center = (fit.LOW[GEO] + fit.HIGH[GEO]) / 2
        self.radius = (fit.HIGH[GEO] - fit.LOW[GEO]) / 2
        self.cache = None

    def at(self, optics):
        if self.cache is not None and np.array_equal(optics, self.cache[0]):
            return self.cache[1:]
        full = np.empty(18)
        full[OPT], full[GEO] = optics, self.center
        probes = np.broadcast_to(full, (5, 18)).astype(complex).copy()
        probes[np.arange(1, 5), GEO] += 1e-20j * self.radius
        screens = self.fit.forward_batch(probes)
        columns = screens[:, 1:].imag / 1e-20
        rhs = self.xy - screens[:, 0].real
        bounded = np.linalg.lstsq(columns, rhs, rcond=None)[0]
        if max(abs(bounded)) > 1:
            bounded = lsq_linear(columns, rhs, bounds=(-1, 1), method="bvls").x
        full[GEO] += bounded * self.radius
        residual = columns @ bounded - rhs
        free = abs(bounded) < 1 - 1e-10
        self.cache = (optics.copy(), full, residual, columns[:, free])
        return self.cache[1:]

    def error(self, optics):
        return self.at(optics)[1]

    def jac(self, optics):
        full, _, free = self.at(optics)
        derivative = self.fit.jacobian(full)[:, OPT]
        # Variable-projection Gauss–Newton. Omitting the residual-dependent
        # term only affects search. The projection works also at deficient rank.
        return derivative - free @ np.linalg.lstsq(free, derivative, rcond=None)[0]


def _optical_proposals(profile, modes, epsilon):
    import blind_fit as fit
    from itertools import permutations

    def optimize(start, budget):
        solution = least_squares(
            profile.error,
            start,
            jac=profile.jac,
            bounds=(fit.LOW[OPT], fit.HIGH[OPT]),
            max_nfev=budget,
            x_scale="jac",
            ftol=5e-14,
            xtol=5e-14,
            gtol=1e-13,
        )
        return profile.at(solution.x)[0]

    ranked = []
    for order in permutations(range(3)):
        seed = fit.starting_point(*modes, order)[OPT]
        try:
            x = optimize(seed, 32)
            worst = np.max(abs(fit.forward(x) - profile.xy))
            ranked.append((worst, x))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
    for _, seed in sorted(ranked, key=lambda pair: pair[0]):
        try:
            x = optimize(seed[OPT], 300)
            x = fit.tighten_max_error(x, profile.xy, steps=10, local=True)
            numerical = max(abs(fit.forward(x) - profile.xy))
            if numerical <= max(1.1 * float(epsilon), 2e-12):
                yield fit.chart(x)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue


def _proposals(pairs, epsilon):
    import blind_fit as fit
    from profile_fit import pencil_proposal

    target = np.array(pairs, dtype=float).reshape(200, 2)
    profile = Profile(target.ravel())
    spectra = []
    try:
        frequencies, weights, offset, _ = pencil_proposal(fit.TIMES, target)
        if len(frequencies) == 3:
            spectra.append((offset, frequencies, weights))
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        pass
    modes = fit.spectrum(target[:, 0] + 1j * target[:, 1])
    if modes is not None:
        # Over a partial revolution the FFT has poor frequency resolution.
        first = 0 if not spectra or max(abs(spectra[0][1])) * np.ptp(fit.TIMES) >= 1 else 1
        spectra.insert(first, modes)
    for modes in spectra:
        yield from _optical_proposals(profile, modes, epsilon)


def propose(pairs, epsilon):
    """Find a candidate from the workpiece; return only a verified whole-record chart."""
    from contextlib import nullcontext
    from blind_fit import threadpool_limits

    epsilon = engine.rational(epsilon)
    if len(pairs) != 200 or epsilon < 0:
        raise ValueError("expected 200 observations and a nonnegative exact tolerance")
    with threadpool_limits(limits=1) if threadpool_limits else nullcontext():
        for chart in _proposals(pairs, epsilon):
            result = check(pairs, epsilon, chart)
            if result["status"] == "YES":
                return chart
            # The four floating geometry settings can lose the last digits
            # at an active minimax band. Reconstruct them from interval rows.
            fiber = analyze_fiber(pairs, epsilon, chart)
            if fiber["status"] == "YES":
                return fiber["chart"]
    return None
