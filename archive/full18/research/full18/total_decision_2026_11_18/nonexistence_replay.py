"""Replay exact global NO certificates and attack their strictness and coefficients."""

from copy import deepcopy
from fractions import Fraction as Q
from itertools import islice
from types import SimpleNamespace
import json
import sys

from nonexistence import DIRECT, NULL, _column, _encode, _from_columns, _slacks, no_search_steps, verify_no
from optical_graph import build_graph


def found(graph, budget):
    for steps, proof in enumerate(islice(no_search_steps(graph), budget), 1):
        if proof is not None:
            assert verify_no(graph, proof)
            assert verify_no(graph, json.loads(json.dumps(proof)))
            return steps, proof
    raise AssertionError("control did not return a proof")


def graph_of(*atoms):
    names = sorted({name for _, p in atoms for m in p for name, _ in m})
    return SimpleNamespace(variables=tuple(names), atoms=atoms)


def optical_contact():
    # Condition a real graph on its first exit hitting the next entrance. The
    # external reference direction has positive Z. Strict air flight is impossible.
    graph = build_graph([0], [[0, 0]], 200)
    plane = graph.labels.index("k0_j1_next_plane")
    air_index = graph.labels.index("k0_j1_air_forward")
    z_index = graph.labels.index("k0_j1_forward_air")
    air, z = "k0_j1_air_flight", "k0_j1_Z"
    touch = dict(graph.atoms[plane][1])
    assert touch.pop(tuple(sorted(((air, 1), (z, 1))))) == 1
    contact_index = len(graph.atoms)
    conditioned = SimpleNamespace(variables=graph.variables, atoms=(*graph.atoms, ("eq", touch)))
    slack = _slacks(conditioned)
    a, b = slack[air_index], slack[z_index]
    ab = tuple(sorted(((a, 2), (b, 2))))
    aa = tuple(sorted(((a, 2), (air, 1))))
    cert = {"kind": NULL, "multipliers": [[plane, _encode({ab: -1})],
            [contact_index, _encode({ab: 1})], [air_index, _encode({(): 1})],
            [z_index, _encode({aa: 1})]], "squares": []}
    assert verify_no(conditioned, cert)
    weak_atoms = list(conditioned.atoms)
    weak_atoms[air_index] = ("ge", graph.atoms[air_index][1])
    assert not verify_no(SimpleNamespace(variables=graph.variables, atoms=weak_atoms), cert)
    assert not verify_no(graph, cert)

    # Exact native setting for the weak contact, developed in nonexistence.md.
    tx, bx, r, q, h = Q(5, 12), Q(17, 4), Q(1, 4), Q(5, 13), Q(20, 13)
    assert tx*Q(12, 13) == q and q*q + Q(12, 13)**2 == 1
    assert Q(13, 10)**2 < h*h+q*q < Q(9, 5)**2
    hit = bx + 6*tx + 5*q/h
    assert r*hit == 2 and hit == 8
    def norm_residual(Z):
        B = q+r*(h-Z)
        return B*B+Z*Z-1
    assert norm_residual(Q(1,2)) < 0 < norm_residual(1)
    assert 8+2*(5+53) < 200
    return cert


def replay_weak_point():
    """Optional exact algebraic replay of every atom at the explicit weak point."""
    import decision_backend as algebra
    from optical_graph import prior_lift

    graph = build_graph([0], [[0, 0]], 200)
    w = dict.fromkeys(graph.native, Q(0))
    w.update(tx=Q(5, 12), bx=Q(17, 4), r1=Q(1, 4), g=2, d=50,
             n1=algebra._square_root(Q(425, 169)), n2=Q(3, 2), n3=Q(3, 2))
    w.update(prior_lift(w))
    w.update(incident_x=Q(5, 13), incident_y=0, incident_z=Q(12, 13))
    # (10/13-Z/4)^2+Z^2=1. The positive root fixes every outgoing air direction.
    Z = (Q(5, 13) + algebra._square_root(Q(25, 169)+Q(17, 4)*Q(69, 169)))/Q(17, 8)
    B = Q(10, 13)-Z/4
    H = algebra._square_root(Q(9, 4)-B*B)
    screen = Q(8)
    for j in (1, 2, 3):
        for group in ("phase", "standard"):
            w[f"s{j}_{group}_re"], w[f"s{j}_{group}_im"] = 1, 0
        if j == 1:
            axial, glass, hit, air = Q(20, 13), Q(13, 4), Q(8), 0
        else:
            axial, glass = H, 3/H
            hit = screen+glass*B
            air = (2 if j == 2 else 50)/Z
        screen = hit+air*B
        values = {"ux": w[f"r{j}"], "uy": 0, "H": axial, "X": B, "Y": 0, "Z": Z,
                  "glass_flight": glass, "air_flight": air, "exit_x": hit,
                  "exit_y": 0, "next_x": screen, "next_y": 0}
        w.update({f"k0_j{j}_{key}": value for key, value in values.items()})
    assert set(w) == set(graph.variables)
    failed = [label for label, (rel, poly) in zip(graph.labels, graph.atoms, strict=True)
              if not algebra._holds(rel, algebra._evaluate(poly, w, {}))]
    assert failed == ["k0_j1_air_forward"] and w["k0_j1_air_flight"] == 0
    return {"atoms": len(graph.atoms), "only_failed_strict_guard": failed[0]}


def check():
    x = (("clearance", 1),)
    x2 = (("clearance", 2),)
    # Open optical-type guard with a squared residual band of radius zero.
    # The weak problem has the point x=0 and positive x approach the boundary.
    strict = graph_of(("gt", {x: 1}), ("ge", {x2: -1}))
    steps, refutation = found(strict, 1000)
    assert refutation["kind"] == NULL and refutation["squares"]
    weak = graph_of(("ge", {x: 1}), ("ge", {x2: -1}))
    assert not verify_no(weak, refutation)
    broken = deepcopy(refutation)
    broken["squares"] = []
    assert not verify_no(strict, broken)
    forged = deepcopy(refutation)
    forged["squares"][0][0] = 0.9999999999999999
    assert not verify_no(strict, forged)

    # Equality on an upper endpoint is allowed; simultaneous closed readings
    # with disjoint boxes on the *same clock time* have no possible scanner.
    times = ["-7/13","-7/13"]
    record = build_graph(times, [[0,0],[3,0]], Q(1))
    steps_optical, optical_proof = found(record, len(record.atoms)+1)
    assert optical_proof["kind"] == DIRECT and len(optical_proof["multipliers"]) == 2
    touching = build_graph(times, [[0,0],[2,0]], Q(1))
    assert not verify_no(touching, optical_proof)
    forged = deepcopy(optical_proof)
    forged["multipliers"][0][1] = "-1"
    assert not verify_no(record, forged)
    forged["multipliers"][0][0] = -1
    assert not verify_no(record, forged)

    # Exercise the exact same column decoder and linear solve as the exhaustive
    # tier: f=x^2+1, square x^2 gives -1=-f+x^2.
    single = graph_of(("eq", {x2: 1, (): 1}))
    cols = [_column(0, single.variables, [single.atoms[0][1]])]
    for k in range(1, 1000, 2):
        c = _column(k, single.variables, [single.atoms[0][1]])
        if c is not None and c[2] == {x: 1}:
            cols.append(c)
            break
    assert len(cols) == 2
    exhaustive_proof = _from_columns(cols)
    assert verify_no(single, exhaustive_proof)
    assert not verify_no(graph_of(("eq", {x2: 1, (): -1})), exhaustive_proof)

    return {"weak_closure": {"steps": steps, "proof": refutation},
            "timed_optics": {"steps": steps_optical,
                             "rows": [record.labels[i] for i, _ in optical_proof["multipliers"]],
                             "proof": optical_proof},
            "exhaustive_columns": exhaustive_proof, "conditioned_optical_contact": optical_contact()}


if __name__ == "__main__":
    result = check()
    if "--weak-model" in sys.argv[1:]:
        result["weak_optical_point"] = replay_weak_point()
    print(json.dumps(result, indent=2))
