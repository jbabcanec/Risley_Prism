"""Exact optical contacts, clock-root branches and algebraic receipt mutation."""

from copy import deepcopy
from contextlib import redirect_stdout
from fractions import Fraction as F
from io import StringIO
import json
from unittest.mock import patch

import decision_backend as backend
from decide_workpiece import run_worker
from decision_backend import certify_chart, verify_algebraic_model
from optical_graph import NATIVE, build_graph, cap_descriptors


def check_refinement_resumption():
    times = [F(3,20), F(1,20), F(3,20)]
    observations = [(0,0), (0,0), (1,0)]
    first = build_graph(times[:1], observations[:1], 0)
    conflict = build_graph([times[0], times[2]], [observations[0], observations[2]], 0)
    flat = dict.fromkeys(NATIVE, 0)
    flat.update(n1="3/2", n2="3/2", n3="3/2", d=50, g=2)
    z3, _ = backend._arithmetic()
    model = {name: z3.RealVal(value) for name, value in flat.items()}
    steps = iter([(first, ("sat", model)), (conflict, ("pending", "test deadline")),
                  (conflict, ("unsat", None))])

    def solve(graph, deadline):
        expected, result = next(steps)
        assert graph == expected, "a retry lost a failed row or changed its original ordinal"
        return result

    # Simulate a timeout after a real fixed-scanner lift identifies the
    # conflicting reading. The worker's second attempt must retain that row.
    data = [[str(t), str(x), str(y)] for t, (x, y) in zip(times, observations)]
    stdout = StringIO()
    with patch.object(backend, "_solve_graph", solve), redirect_stdout(stdout), \
            patch("sys.stdin", StringIO(json.dumps([data, "0", None]))):
        run_worker("exact")
    assert json.loads(stdout.getvalue()) == {"status": "UNSAT_HINT", "active_rows": [0, 2]}
    assert next(steps, None) is None
    original_order = [2, 0]
    with patch.object(backend, "_solve_graph", return_value=("pending", "test deadline")) as call:
        result = backend.try_decision(times, observations, 0, 20, active_rows=original_order)
    assert result["active_rows"] == [0, 2] and original_order == [2, 0]
    assert call.call_args.args[0] == conflict
    for bad in ([True], [-1], [3], [0, 0], [1.5], ""):
        try:
            backend.try_decision(times, observations, 0, 20, active_rows=bad)
        except ValueError:
            continue
        raise AssertionError(f"invalid subset accepted: {bad!r}")


def check():
    check_refinement_resumption()
    # Two parallel slabs and a tilted final prism at normal incidence. If
    # r=16/81 and n=3/2 then sqrt(1+(1-n^2)r^2)=79/81 exactly. The screen
    # follows a rational-radius circle at rational unit-vector orientations.
    c = dict.fromkeys(NATIVE, "0")
    n, r = F(3,2), F(16,81)
    c.update(n1="13/10", n2="9/5", n3=str(n), r3=str(r), g="2", d="50")
    axial = (n*r*r+F(79,81))/(1+r*r)
    radius = 50*r*(n-axial)/axial
    # The standard rotor step is exactly three fundamental steps on this
    # record. Choose a negative rational half-angle on that fine clock.
    t = F(-1,25)
    c["v3"] = str((3*t-t**3)/(1-3*t*t))
    cosine, sine = (1-t*t)/(1+t*t), 2*t/(1+t*t)
    times = [0, "-1/60", "1/60", 0]
    observed = [(radius,0), (radius*cosine,-radius*sine),
                (radius*cosine,radius*sine), (radius,0)]
    eps = F(1,10**30)
    touched = [(x+eps,y-eps) for x,y in observed]
    yes = certify_chart(times, touched, eps, c)
    assert yes["status"] == "YES"
    graph = build_graph(times,touched,eps)
    receipt = yes["certificate"]
    assert verify_algebraic_model(graph,receipt)
    assert verify_algebraic_model(build_graph(times,observed,0),receipt)
    assert not verify_algebraic_model(build_graph(times,touched,eps/2),receipt)
    bad = deepcopy(receipt)
    bad["values"]["limit_wedge_r3_squared"] = "0"
    assert not verify_algebraic_model(graph,bad)
    bad = deepcopy(receipt)
    bad["values"]["k0_j3_glass_flight"] = "0"
    assert not verify_algebraic_model(graph,bad)
    changed = list(observed)
    changed[-1] = (radius+2*eps,0)
    rejected = certify_chart(times,changed,eps,c)
    assert rejected["candidate_rejected"] and rejected["failed_row"] == 3
    # The production-length acquisition can be constructed without a truth
    # file. Every measured value and the closed-band verdict are exact.
    full_times = [F(k,20) for k in range(200)]
    full_observed = []
    x, y = radius, F(0)
    for _ in full_times:
        full_observed.append((x,y))
        x, y = (4*x-3*y)/5, (3*x+4*y)/5
    c["v3"] = "1/3"
    production = certify_chart(full_times,full_observed,0,c)
    assert production["status"] == "YES"
    # Put an actual native speed precisely on the nonlinear upper prior face.
    # A zero wedge preserves the same full scan there.
    cap = cap_descriptors()["speed_step"]
    c["v1"] = {"polynomial_low_to_high": [str(k) for k in cap.polynomial],
               "real_root_index_1_based": (len(cap.polynomial)-1)//2+cap.positive_root_index}
    static_times, static_data = [0], [(radius,0)]
    boundary = certify_chart(static_times,static_data,0,c)
    assert boundary["status"] == "YES"
    static = build_graph(static_times,static_data,0)
    assert verify_algebraic_model(static,boundary["certificate"])
    bad = deepcopy(boundary["certificate"])
    # The serializer may select a smaller minimal polynomial than cap.polynomial.
    bad["values"]["v1"] = deepcopy(c["v1"])
    bad["values"]["v1"]["real_root_index_1_based"] -= 1
    assert not verify_algebraic_model(static,bad)
    return {"moving_rows": len(times), "full_moving_rows": len(full_times),
            "full_graph_coordinates": len(production["certificate"]["values"]),
            "clock_denominator": graph.denominator,
            "checked_atoms": len(graph.atoms), "strict_flight_mutation_rejected": True,
            "irrational_native_prior_endpoint": "accepted"}


if __name__ == "__main__":
    print(check())
