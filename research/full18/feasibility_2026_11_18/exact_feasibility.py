"""Resource-bounded exact existence query on the original full18 prior.

The optional isolated Z3 backend is loaded only in a worker process. The
external deadline covers compilation, the solver and exact model checking.
"""

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent / "continuation_2026_10_14" / "elimination_backend"


def _exact(value):
    if isinstance(value, bool) or not isinstance(value, (Fraction, str, int)):
        raise TypeError("an exact rational number is required")
    return Fraction(value)


def _record(pairs, epsilon):
    if len(pairs) != 200 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("expected 200 planar observations on the exact k/20 clock")
    epsilon = _exact(epsilon)
    if epsilon < 0:
        raise ValueError("negative measurement error")
    return [[str(_exact(a)), str(_exact(b))] for a, b in pairs], str(epsilon)


def _encode(z3, value):
    value = z3.simplify(value)
    if z3.is_rational_value(value):
        exact = value.as_fraction()
        return str(exact), float(exact)
    if z3.is_algebraic_value(value):
        return ({"polynomial_low_to_high": [str(c) for c in value.poly()],
                 "real_root_index_1_based": value.index()},
                float(value.approx(20).as_fraction()))
    raise ValueError("the solver did not return an exact real algebraic number")


def _checked_model(compiler, problem, model):
    z3 = compiler.z3
    for assertion in problem.constraints:
        if not z3.is_true(z3.simplify(model.eval(assertion, model_completion=True))):
            return {"status": "UNKNOWN", "reason": "the returned model failed exact validation"}
    v = {k: model.eval(a, model_completion=True) for k, a in problem.physical.items()}
    t2 = v["beam_x"]**2 + v["beam_y"]**2
    q = 1 + t2
    values = {"tx": v["beam_x"], "ty": v["beam_y"], "bx": v["source_x"],
              "by": v["source_y"], "g": v["gap"], "d": v["distance"]}
    for j in (1, 2, 3):
        values[f"v{j}"] = v[f"speed_{j}"]
        values[f"r{j}"] = v[f"wedge_{j}"]
        values[f"p{j}"] = v[f"phase_{j}"]
        squared_index = (v["index_h"]**2+t2)/q if j == 1 else 1+v[f"index_c{j}"]/q
        values[f"n{j}"] = z3.Sqrt(squared_index)
    chart, approximate = {}, {}
    for k, value in values.items():
        chart[k], approximate[k] = _encode(z3, value)
    from witness import native_display
    result = {"status": "YES", "reason": "exact model satisfied every original assertion",
              "checked_assertions": len(problem.constraints), "chart_exact": chart,
              "scanner_native_approximate": native_display(approximate)}
    if all(isinstance(value, str) for value in chart.values()):
        result["chart"] = chart
    return result


def _worker(request):
    started = time.monotonic()
    sys.path.insert(0, str(BACKEND))
    import compiler

    pairs, epsilon = _record(request["pairs"], request["epsilon"])
    samples = tuple(compiler.Sample(k, Fraction(x), Fraction(y)) for k, (x, y) in enumerate(pairs))
    record = compiler.Record(samples, Fraction(epsilon), request["digest"], "caller observations")
    problem = compiler.build_problem(record, variant="lifted")
    meta = problem.metadata
    if (meta["selected_samples"] != list(range(200)) or
            meta["constraint_counts"]["observation"] != 800 or
            not meta["full_native_prior_unchanged"] or not meta["complete_record"]):
        raise ValueError("compiled query did not retain the required full record and prior")
    provenance = {"compiled_samples": 200, "compiled_observation_inequalities": 800,
                  "compiled_assertions": len(problem.constraints),
                  "z3_version": compiler.z3.get_version_string(),
                  "nlsat_memory_limit_mb": 768}
    remaining = request["seconds"] - (time.monotonic() - started)
    if remaining <= 0:
        return {**provenance, "status": "UNKNOWN", "reason": "compilation exhausted the deadline"}
    solver = problem.solver(timeout_ms=max(1, min(2**31-1, int(remaining*1000))))
    answer = solver.check()
    if answer == compiler.z3.sat:
        result = _checked_model(compiler, problem, solver.model())
        if result["status"] == "YES":
            result.update(checked_samples=200, checked_scalar_coordinates=400,
                          max_component_error_upper=epsilon)
    elif answer == compiler.z3.unsat:
        result = {"status": "NO", "reason": "exact full-prior NLSAT query is UNSAT",
                  "verification": "trusted exact backend decision, without independent proof replay"}
    else:
        result = {"status": "UNKNOWN", "reason": solver.reason_unknown() or "solver returned UNKNOWN"}
    return {**provenance, **result}


def exact_decision(pairs, epsilon, seconds):
    """Decide the full-prior, 200-sample feasibility query within a wall budget.

    A YES carries the native chart in chart_exact. A rational coordinate is
    a fraction string. An irrational coordinate is the indicated distinct
    real root, in increasing order, of its polynomial over the rationals.
    NO trusts the exact solver on the complete compiled formula.
    """
    from witness import MODEL, record_digest
    pairs, epsilon = _record(pairs, epsilon)
    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be a positive finite wall-time allowance")
    request = {"pairs": pairs, "epsilon": epsilon, "seconds": float(seconds),
               "digest": record_digest(pairs)}
    result = {"model": MODEL, "clock": "k/20, k=0..199", "epsilon": epsilon,
              "observations_sha256": request["digest"], "method": "exact full-prior NLSAT"}
    try:
        worker = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--worker"],
            input=json.dumps(request), text=True, capture_output=True, timeout=float(seconds),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if worker.returncode != 0:
            return {**result, "status": "UNKNOWN",
                    "reason": f"exact worker exited with code {worker.returncode}"}
        answer = json.loads(worker.stdout)
    except subprocess.TimeoutExpired:
        return {**result, "status": "UNKNOWN", "reason": "exact worker reached its wall-time limit"}
    except (OSError, ValueError) as exc:
        return {**result, "status": "UNKNOWN", "reason": f"exact worker unavailable: {exc}"}
    return {**result, **answer}


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    try:
        outcome = _worker(json.load(sys.stdin))
    except Exception as exc:
        outcome = {"status": "UNKNOWN", "reason": f"exact backend failed: {type(exc).__name__}: {exc}"}
    print(json.dumps(outcome))
