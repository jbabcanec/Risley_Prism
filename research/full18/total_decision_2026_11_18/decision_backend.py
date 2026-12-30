"""Exact-model accelerator for the rational-clock optical graph.

Only a complete model replay yields YES. UNSAT_HINT identifies an original
set of measured rows for the separate rational refutation search. An expired
budget or a failed solver lift has no mathematical interpretation.
"""

import atexit
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import sys
from time import monotonic


KIND = "algebraic_graph_model_v1"
Z3_DIRECTORY = Path(__file__).resolve().parents[3] / ".codex-deps" / "z3_exact"


@lru_cache(maxsize=1)
def _arithmetic():
    # Rational-only certificates can be replayed using the standard library.
    if str(Z3_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(Z3_DIRECTORY))
    import z3
    from z3 import z3num
    if not Path(z3.__file__).resolve().is_relative_to(Z3_DIRECTORY.resolve()):
        raise ImportError("Expected the repository's isolated exact Z3 installation")
    return z3, z3num


def _encode(value):
    z3, _ = _arithmetic()
    value = z3.simplify(value)
    if z3.is_rational_value(value):
        return str(value.as_fraction())
    if z3.is_algebraic_value(value):
        return {"polynomial_low_to_high": [str(c.as_long()) for c in value.poly()],
                "real_root_index_1_based": value.index()}
    raise ValueError("non-algebraic model coordinate")


def _polynomial(coefficients, x):
    result = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        result = result*x + coefficient
    return result


@lru_cache(maxsize=512)
def _root(coefficients, index):
    z3, zn = _arithmetic()
    real_roots = zn.isolate_roots(_polynomial(coefficients, z3.RealVar(0)))
    if not 1 <= index <= len(real_roots):
        raise ValueError("root index outside distinct real roots")
    root = real_roots[index-1]
    return root.as_fraction() if root.is_rational() else root


atexit.register(_root.cache_clear)


def _decode(value):
    if isinstance(value, str):
        return Fraction(value)
    if not isinstance(value, dict) or set(value) != {
            "polynomial_low_to_high", "real_root_index_1_based"}:
        raise ValueError("expected a fraction string or a real root")
    raw = value["polynomial_low_to_high"]
    index = value["real_root_index_1_based"]
    if (not isinstance(raw, list) or len(raw) < 2 or type(index) is not int or index < 1
            or any(not isinstance(c, str) for c in raw)):
        raise ValueError("invalid polynomial or root index")
    coefficients = tuple(int(c) for c in raw)
    if coefficients[-1] == 0:
        raise ValueError("polynomial has zero leading coefficient")
    return _root(coefficients, index)


def _holds(relation, value):
    if relation == "eq":
        return value == 0
    if relation == "ge":
        return value >= 0
    if relation == "gt":
        return value > 0
    raise ValueError("unknown polynomial sign relation")


def _evaluate(poly, values, powers):
    total = 0
    for term, coefficient in poly.items():
        product = coefficient
        for name, exponent in term:
            value = values[name]
            if exponent != 1:
                key = (name, exponent)
                if key not in powers:
                    powers[key] = value**exponent
                value = powers[key]
            product = product * value
        total = total + product
    return total


def verify_algebraic_model(graph, receipt):
    """Re-isolate each root and evaluate all original polynomials at the point.

    This uses no satisfiability solver, search history or floating arithmetic.
    The caller rebuilds graph from their own times, positions and epsilon.
    """
    if not isinstance(receipt, dict) or receipt.get("kind") != KIND:
        return False
    raw = receipt.get("values")
    if not isinstance(raw, dict) or set(raw) != set(graph.variables):
        return False
    try:
        values = {key: _decode(v) for key, v in raw.items()}
        powers = {}
        return all(_holds(rel, _evaluate(poly, values, powers)) for rel, poly in graph.atoms)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return False


def native_display(chart):
    """Human-readable physical settings; the certificate retains exact chart values."""
    def approximate(value):
        value = _decode(value)
        return float(value if isinstance(value, Fraction) else value.approx(18).as_fraction())
    c = {name: approximate(value) for name, value in chart.items()}
    def angle_group(prefix, scale):
        return [scale*math.atan(c[f"{prefix}{j}"]) for j in (1, 2, 3)]
    return {"rotor_speeds_Hz": angle_group("v", 20/math.pi),
            "wedge_angles_degrees": angle_group("r", 180/math.pi),
            "initial_phases_degrees": angle_group("p", 360/math.pi),
            "glass_indices": [c[f"n{j}"] for j in (1, 2, 3)],
            "beam_angles_degrees": [math.degrees(math.atan(c[name])) for name in ("tx", "ty")],
            "source_xy": [c["bx"], c["by"]], "screen_distance": c["d"], "common_gap": c["g"]}


def _optics():
    if __package__:
        from . import optical_graph
    else:
        import optical_graph
    return optical_graph


class _RejectedPoint(Exception):
    def __init__(self, reason, row=None):
        super().__init__(reason)
        self.row = row


def _square_root(value):
    if value < 0:
        raise ArithmeticError("negative square root in real algebraic arithmetic")
    if isinstance(value, (Fraction, int)):
        fraction = Fraction(value)
        a, b = math.isqrt(fraction.numerator), math.isqrt(fraction.denominator)
        if a*a == fraction.numerator and b*b == fraction.denominator:
            return Fraction(a, b)
    _, zn = _arithmetic()
    if not isinstance(value, zn.Numeral):
        value = zn.Numeral(value)
    root = value.root(2)
    return root.as_fraction() if root.is_rational() else root


def _serialize(value):
    if isinstance(value, (int, Fraction)):
        return str(value)
    if value.is_rational():
        return str(value.as_fraction())
    z3, _ = _arithmetic()
    return _encode(z3.AlgebraicNumRef(value.as_ast(), value.ctx))


def _tick(v, standard, m):
    """Principal m-th root of exp(2i atan(v)) on the full speed prior."""
    if m == 1 or v == 0:
        return standard
    if m & (m-1) == 0:
        cosine, sine = standard
        for _ in range(m.bit_length()-1):
            cosine = _square_root((1+cosine)/2)
            sine = sine/(2*cosine)
        return cosine, sine
    z3, zn = _arithmetic()
    # Substitute the exact cosine parameter after forming T_m(x)-a.
    # The largest real root equals cos(|2 atan(v)|/m) since |2 atan(v)|<pi.
    a, x = z3.RealVar(0), z3.RealVar(1)
    lo, hi = z3.RealVal(1), x
    for digit in bin(m)[2:]:
        odd = 2*lo*hi-x
        lo, hi = (2*lo*lo-1, odd) if digit == "0" else (odd, 2*hi*hi-1)
    cosine = standard[0]
    if not isinstance(cosine, zn.Numeral):
        cosine = zn.Numeral(cosine)
    roots = zn.isolate_roots(lo-a, [cosine])
    c = roots[-1]
    if c.is_rational():
        c = c.as_fraction()
    s = _square_root(1-c*c)
    return c, s if v > 0 else -1*s


def _product(z, w):
    return z[0]*w[0]-z[1]*w[1], z[0]*w[1]+z[1]*w[0]


def _dot(a, b):
    return a[0]*b[0]+a[1]*b[1]


def _lift(graph, times, pairs, eps, chart):
    """Construct all graph coordinates from the 18 exact public coordinates."""
    if set(chart) != set(graph.native):
        raise ValueError("expected all eighteen native chart coordinates")
    w = {key: _decode(value) for key, value in chart.items()}
    w.update(_optics().prior_lift(w))
    def store(tag, pair):
        w[tag+"_re"], w[tag+"_im"] = pair
        return pair
    def cayley(t):
        return (1-t*t)/(1+t*t), 2*t/(1+t*t)

    # Check the complete chart prior before attempting an optical root.
    for (rel, poly), label in zip(graph.atoms, graph.labels):
        if label == "incident_x":
            break
        if not _holds(rel, _evaluate(poly, w, {})):
            raise _RejectedPoint("scanner lies outside its native prior")
    if not times:
        return w
    tx, ty = w["tx"], w["ty"]
    z0 = 1/_square_root(1+tx*tx+ty*ty)
    initial = (tx*z0, ty*z0)
    w["incident_z"], w["incident_x"], w["incident_y"] = z0, *initial
    start = (w["bx"]+6*tx, w["by"]+6*ty)
    ticks = [int(t*graph.denominator) for t in times]
    m = graph.denominator//20
    levels = max(m, max(map(abs, ticks))).bit_length()
    phases, powers = [], []
    def power(k, flag, table):
        result = None
        remaining = abs(k)
        while remaining:
            bit = remaining & -remaining
            level = bit.bit_length()-1
            result = (table[level] if result is None else
                      store(f"{flag}_b{level}", _product(result, table[level])))
            remaining -= bit
        if result is None:
            return Fraction(1), Fraction(0)
        return result if k > 0 else (result[0], -1*result[1])
    for j in (1, 2, 3):
        tag = f"s{j}"
        phases.append(store(tag+"_phase", cayley(w[f"p{j}"])))
        v = w[f"v{j}"]
        standard = store(tag+"_standard", cayley(v))
        tick = standard if m == 1 else store(tag+"_tick", _tick(v, standard, m))
        table = [tick]
        for level in range(1, levels):
            table.append(store(f"{tag}_sq{level}", _product(table[-1], table[-1])))
        if m > 1:
            power(m, tag+"_link", table)
        powers.append(table)
    screens = {}
    for row, (k, observed) in enumerate(zip(ticks, pairs, strict=True)):
        if k not in screens:
            q, position = initial, start
            for j in (1, 2, 3):
                tag = f"k{row}_j{j}"
                phase = phases[j-1]
                if k:
                    phase = store(tag+"_oriented", _product(phase, power(k, tag, powers[j-1])))
                u = tuple(w[f"r{j}"]*v for v in phase)
                w[tag+"_ux"], w[tag+"_uy"] = u
                h2 = w[f"n{j}"]**2 - _dot(q, q)
                if h2 <= 0:
                    raise _RejectedPoint("glass axial guard", row)
                H = w[tag+"_H"] = _square_root(h2)
                incoming = H-_dot(u, q)
                if incoming <= 0:
                    raise _RejectedPoint("incoming normal guard", row)
                A = (q[0]+u[0]*H, q[1]+u[1]*H)
                D, projection = 1+_dot(u,u), _dot(u,A)
                discriminant = projection*projection + D*(1-_dot(A,A))
                if discriminant <= 0:
                    raise _RejectedPoint("total internal reflection or grazing", row)
                Z = w[tag+"_Z"] = (projection+_square_root(discriminant))/D
                if Z <= 0:
                    raise _RejectedPoint("outgoing axial guard", row)
                outgoing = (A[0]-u[0]*Z, A[1]-u[1]*Z)
                w[tag+"_X"], w[tag+"_Y"] = outgoing
                glass = w[tag+"_glass_flight"] = (3+_dot(u,position))/incoming
                if glass <= 0:
                    raise _RejectedPoint("internal forward traversal", row)
                hit = (position[0]+glass*q[0], position[1]+glass*q[1])
                w[tag+"_exit_x"], w[tag+"_exit_y"] = hit
                air = w[tag+"_air_flight"] = (w["d" if j==3 else "g"]-_dot(u,hit))/Z
                if air <= 0:
                    raise _RejectedPoint("external forward traversal", row)
                position = (hit[0]+air*outgoing[0], hit[1]+air*outgoing[1])
                w[tag+"_next_x"], w[tag+"_next_y"] = position
                q = outgoing
            screens[k] = position
        if any(x < y-eps or x > y+eps for x, y in zip(screens[k], observed)):
            raise _RejectedPoint("outside measurement band", row)
    return w


def certify_chart(times, pairs, epsilon, chart):
    """Exact arbitrary-rational-time point test, including closed-band contacts.

    A rejected chart concerns only that scanner. A YES includes a portable
    algebraic assignment for every defining equality and inequality.
    """
    optics = _optics()
    times = tuple(map(optics.exact, times))
    pairs = tuple(tuple(map(optics.exact, pair)) for pair in pairs)
    epsilon = optics.exact(epsilon)
    graph = optics.build_graph(times, pairs, epsilon)
    normalized = {k: v if isinstance(v, dict) else str(optics.exact(v)) for k, v in chart.items()}
    try:
        values = _lift(graph, times, pairs, epsilon, normalized)
    except _RejectedPoint as exc:
        return {"status": "PENDING", "candidate_rejected": True,
                "reason": str(exc), "failed_row": exc.row}
    return _checked_values(graph, {k: _serialize(v) for k, v in values.items()}, [])


def _solve_graph(graph, deadline):
    """Internal SAT/UNSAT/interrupt for one exact existential graph."""
    z3, _ = _arithmetic()
    variables = {name: z3.Real(name) for name in graph.variables if not name.startswith("limit_")}
    powers, scalars = {}, {}
    solver = z3.SolverFor("QF_NRA")
    optics = _optics()
    # Eliminate only the deterministic prior gates. Each even cap polynomial
    # has degree/2 negative simple real roots. Validate the selected positive
    # root against its rational isolator before substituting it in the prior.
    for name, spec in optics.cap_descriptors().items():
        polynomial = tuple(spec.polynomial)
        root = _root(polynomial, (len(polynomial)-1)//2 + spec.positive_root_index)
        if not spec.lower < root < spec.upper:
            raise ArithmeticError("angular endpoint failed its isolating interval")
        cap = z3.AlgebraicNumRef(root.as_ast(), root.ctx)
        for key in optics.CAP_GROUPS[name]:
            solver.add(variables[key] >= -cap, variables[key] <= cap)
    for label, (rel, poly) in zip(graph.labels, graph.atoms, strict=True):
        if monotonic() >= deadline:
            return "pending", "budget exhausted constructing polynomial constraints"
        if label.startswith("limit_"):
            # The equivalent native bounds above include both endpoints.
            continue
        parts = []
        for monomial, coefficient in poly.items():
            if coefficient not in scalars:
                scalars[coefficient] = z3.RealVal(str(coefficient))
            term = scalars[coefficient]
            for name, exponent in monomial:
                if exponent == 1:
                    term = term*variables[name]
                else:
                    key = (name, exponent)
                    if key not in powers:
                        powers[key] = variables[name]**exponent
                    term = term*powers[key]
            parts.append(term)
        expression = z3.Sum(parts) if parts else z3.RealVal(0)
        solver.add(_holds(rel, expression))
    remaining = deadline-monotonic()
    if remaining <= 0:
        return "pending", "budget exhausted constructing polynomial constraints"
    solver.set(timeout=max(1, min(2**31-1, int(1000*remaining))))
    answer = solver.check()
    if answer == z3.sat:
        model = solver.model()
        return "sat", {name: model.eval(var, model_completion=True) for name, var in variables.items()}
    if answer == z3.unsat:
        return "unsat", None
    return "pending", solver.reason_unknown()


def _checked_values(graph, encoded, active):
    receipt = {"kind": KIND, "values": encoded}
    if not verify_algebraic_model(graph, receipt):
        raise ArithmeticError("returned algebraic point failed an original graph atom")
    chart = {k: receipt["values"][k] for k in graph.native}
    return {"status": "YES", "certificate": receipt, "chart_exact": chart,
            "scanner_native_approximate": native_display(chart), "active_rows": active}


def try_decision(times, pairs, epsilon, seconds, *, active_rows=None):
    """Try exact candidate/refinement queries within a caller's wall allowance.

    Every restriction uses the actual timestamps from the input and the same
    native chart. A full fixed-scanner failure can identify a conflicting row
    because each physically admissible sample has a unique lift for a given
    scanner. Only an unrestricted active-set UNSAT is a refutation hint.
    Pass the active_rows returned by a timed attempt to resume its sample
    set. Indices always refer to the original input order. An external
    worker deadline should also cover native solver operations.
    """
    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive and finite")
    optics = _optics()
    deadline = monotonic() + seconds
    times = tuple(map(optics.exact, times))
    pairs = tuple(tuple(map(optics.exact, pair)) for pair in pairs)
    epsilon = optics.exact(epsilon)
    if active_rows is None:
        active = list(range(len(times))) if len(times) < 3 else [0]
    else:
        active = list(active_rows)
        if (isinstance(active_rows, (str, bytes)) or
                any(type(i) is not int or not 0 <= i < len(times) for i in active) or
                len(set(active)) != len(active)):
            raise ValueError("active_rows must contain distinct indices in the original workpiece")
        active.sort()
    full = optics.build_graph(times, pairs, epsilon)
    def subset(indices):
        if len(indices) == len(times):
            return full
        return optics.build_graph([times[i] for i in indices], [pairs[i] for i in indices], epsilon)
    def pending(reason):
        return {"status": "PENDING", "reason": reason, "active_rows": active}

    while monotonic() < deadline:
        graph = subset(active)
        answer, result = _solve_graph(graph, deadline)
        if answer == "pending":
            return pending(result)
        if answer == "unsat":
            return {"status": "UNSAT_HINT", "active_rows": active}
        if len(active) == len(times):
            encoded = {k: _encode(v) for k, v in result.items()}
            native = {k: _decode(encoded[k]) for k in full.native}
            encoded.update({k: _serialize(v) for k, v in optics.prior_lift(native).items()})
            return _checked_values(full, encoded, active)
        fixed = {key: _encode(result[key]) for key in graph.native}
        try:
            values = _lift(full, times, pairs, epsilon, fixed)
        except _RejectedPoint as exc:
            if exc.row is None or exc.row in active:
                raise ArithmeticError("active model failed at an active constraint") from exc
            active = sorted([*active, exc.row])
            continue
        return _checked_values(full, {k: _serialize(v) for k, v in values.items()}, active)
    return pending("budget exhausted")
