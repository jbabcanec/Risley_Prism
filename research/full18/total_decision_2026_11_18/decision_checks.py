"""Adversarial checks for the public decision and proof-replay interfaces."""

from copy import deepcopy
from fractions import Fraction as Q
from types import SimpleNamespace

from algebraic_witness import candidate, integer_vector, verify_yes
from decide_workpiece import HERE, decide, proof_race, quick_yes, read_workpiece, verify_result
from nonexistence import verify_no


def decision(times, pairs, eps, status, kind):
    result = decide(times, pairs, eps, fit_seconds=0, exact_seconds=0)
    assert result["status"] == status and result["certificate"]["kind"] == kind
    assert verify_result(times, pairs, eps, result)
    wrong = dict(result, status="NO" if status == "YES" else "YES")
    assert not verify_result(times, pairs, eps, wrong)
    return result


def check():
    decision([], [], 0, "YES", "rational_flat_stack")
    decision([10**5000], [(0,0)], 0, "YES", "rational_flat_stack")
    times = ["-7/13", "-7/13"]
    pairs = [(0,0),(2,0)]
    exact = decision(times, pairs, 1, "YES", "rational_flat_stack")
    assert exact["max_component_error_upper"] == "1"
    wrong_chart = deepcopy(exact)
    wrong_chart["chart"]["bx"] = "10"
    assert not verify_result(times, pairs, 1, wrong_chart)
    narrower = 1-Q(1,10**32)
    quick = quick_yes(times, pairs, 1, fit_seconds=0)
    assert quick is not None and verify_result(times, pairs, 1, quick)
    assert quick_yes(times, pairs, narrower, fit_seconds=0) is None
    contradiction = decision(times, pairs, narrower, "NO", "polynomial_contradiction")
    assert len(contradiction["certificate"]["identity"]["multipliers"]) == 2
    assert not verify_result(times, pairs, 1, contradiction)
    times, pairs, eps = read_workpiece(HERE/"two_spot_workpiece.json")
    motion = decision(times, pairs, eps, "NO", "short_time_motion")
    assert Q(motion["certificate"]["motion_upper"]) < Q(33,1000)
    for t, p in zip(times, pairs):
        decision([t], [p], 0, "YES", "rational_flat_stack")
    decision([3,0], [(0,0),(0,700)], 1, "NO", "screen_support")
    decision(["-1/3", "1/7", "3/11"], [(Q(5,3),-9)]*3, 0, "YES", "rational_flat_stack")
    try:
        decide([0], ["12"], 0)
    except ValueError:
        pass
    else:
        raise AssertionError("malformed planar pair admitted")
    print("Workpiece controls passed, including exact band contact, conflicting bands and fast motion.")

    x = (("x",1),)
    x2, x4 = (("x",2),), (("x",4),)
    irr = SimpleNamespace(variables=("x",), atoms=[("eq", {x4:1, x2:-4, ():4}), ("gt", {x:1})])
    s, _, proof = proof_race(irr)
    assert s == "YES" and verify_yes(irr, proof)
    wrong = dict(proof, coordinates={"x":["0"]})
    assert not verify_yes(irr, wrong)
    # The exhaustive decoder covers this multivariate irrational point even
    # without the univariate shortcut. Encode its exact finite list's rank.
    graph = SimpleNamespace(variables=("x","y"), atoms=irr.atoms + [("eq",{(("y",1),):1,x:-1})])
    vector = [1,3,0,2, 2,0,4,0, 0,1,2,0, 1,1,2,0]
    rank = 0
    for head in reversed(vector):
        rank = (2*rank+1) << head
    assert integer_vector(rank) == vector
    p = candidate(graph.variables, vector)
    assert verify_yes(graph,p)
    # Select sqrt(2) with a reducible field polynomial. Vanishing at only
    # the selected real root must survive a polynomial remainder that is nonzero.
    p = dict(p, polynomial=[6,0,-5,0,1], interval=["1","3/2"])
    assert verify_yes(graph,p)
    open_graph = SimpleNamespace(variables=("x",), atoms=[("gt",{x:1}), ("ge",{x2:-1})])
    s, _, proof = proof_race(open_graph)
    assert s == "NO" and verify_no(open_graph, proof)
    closed_graph = SimpleNamespace(variables=("x",), atoms=[("ge",{x:1}), ("ge",{x2:-1})])
    assert not verify_no(closed_graph, proof)
    print("Proof search certified the isolated irrational witness and refuted the excluded endpoint.")


if __name__ == "__main__":
    check()
