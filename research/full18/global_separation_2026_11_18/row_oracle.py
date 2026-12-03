"""Exact separation of one measured row on the original native chart.

The claim checked for row i is p(x,q) >= 0 on every scanner meeting that
row's closed measurement box and the specified physical guards. A proof is
an independently verifiable refutation of the original row plus p(x,q) < 0.
"""

from dataclasses import replace
from math import isfinite
from pathlib import Path
import sys
from time import monotonic

if __package__ and "." in __package__:
    from ..total_decision_2026_11_18 import decision_backend, nonexistence, optical_graph
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "total_decision_2026_11_18"))
    import decision_backend
    import nonexistence
    import optical_graph


GEOMETRY = frozenset(("d", "g", "bx", "by"))
PHYSICAL_GUARDS = frozenset(
    ["incident_axial"] +
    [f"k0_j{j}_{test}" for j in (1, 2, 3)
     for test in ("glass_axial", "incoming_normal", "outgoing_normal",
                  "forward_air", "glass_forward", "air_forward")]
)


def _potential(terms):
    if not isinstance(terms, dict):
        raise ValueError("expected a decoded polynomial dictionary")
    poly = {}
    for monomial, value in terms.items():
        if type(monomial) is not tuple or any(
            type(power) is not tuple or len(power) != 2 for power in monomial
        ):
            raise ValueError("expected a tuple of native variable powers")
        if any(name not in optical_graph.NATIVE or type(exponent) is not int or exponent < 1
               for name, exponent in monomial):
            raise ValueError("invalid native variable or exponent")
        if tuple(sorted(monomial)) != monomial or len(dict(monomial)) != len(monomial):
            raise ValueError("variable names must be in strictly increasing order")
        if sum(exponent for name, exponent in monomial if name in GEOMETRY) > 1:
            raise ValueError("a row potential must be affine in the joint geometry")
        coefficient = optical_graph.exact(value)
        if coefficient:
            poly[monomial] = coefficient
    return poly


def row_graph(times, pairs, eps, index, terms, clearance=0):
    """Build the one-row violation graph, using the actual selected timestamp.

    At clearance zero all physical tests retain their strict original signs.
    With a positive exact rational clearance c, the 19 physical guard
    values must each be >= c in their native graph units. They are the
    incident axial component, and for each of three prisms the glass and
    outgoing-air axial components, both normal components, and both flight
    lengths. Clock branch gates and closed native/measurement bounds retain
    their original definitions. This is a restricted domain when c > 0.

    For fixed optical coordinates the direction vectors and normal values
    are fixed. Positive incoming normal and outgoing axial components make
    the successive flight lengths and transverse hits affine in (d,g,bx,by).
    Both flight floors and the measurement boxes therefore cut convex fibers.
    """
    if len(times) != len(pairs) or type(index) is not int or not 0 <= index < len(times):
        raise ValueError("expected matching record lengths and an in-range row ordinal")
    floor = optical_graph.exact(clearance)
    if floor < 0:
        raise ValueError("physical clearance must be nonnegative")
    poly = _potential(terms)
    graph = optical_graph.build_graph([times[index]], [pairs[index]], eps)
    atoms = []
    seen_guards = set()
    for label, atom in zip(graph.labels, graph.atoms, strict=True):
        op, original = atom
        if label in PHYSICAL_GUARDS:
            if op != "gt" or label in seen_guards:
                raise ValueError("physical guard disagrees with the optical graph")
            seen_guards.add(label)
            if floor:
                atom = ("ge", dict(optical_graph.Expr(original) - floor))
        elif op == "gt" and not _clock_branch(label):
            raise ValueError("unclassified strict inequality in the optical graph")
        atoms.append(atom)
    if seen_guards != PHYSICAL_GUARDS:
        raise ValueError("missing physical guard in the optical graph")
    atoms.append(("gt", {m: -c for m, c in poly.items()}))
    return replace(graph, atoms=tuple(atoms), labels=(*graph.labels, "row_potential_negative"))


def _clock_branch(label):
    rotor, separator, level = label.partition("_principal_")
    return bool(separator) and rotor in ("s1", "s2", "s3") and level.isdecimal()


def row_negative_steps(times, pairs, eps, index, terms, clearance=0):
    """Yield proof-search slices for the statement that the row has no violation."""
    graph = row_graph(times, pairs, eps, index, terms, clearance)
    yield from nonexistence.no_search_steps(graph)


def verify_row(times, pairs, eps, index, terms, proof, clearance=0):
    """Rebuild the restricted violation graph and check a rational contradiction."""
    try:
        graph = row_graph(times, pairs, eps, index, terms, clearance)
        return nonexistence.verify_no(graph, proof)
    except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError, OverflowError):
        return False


def find_violation(times, pairs, eps, index, terms, seconds, clearance=0):
    """Return a fully replayed counterexample model, or None if none was found.

    A solver timeout or an UNSAT report supplies no row proof. The separate
    rational proof search can produce such a proof. Solver initialization
    and exact model extraction/replay can exceed the native solver time limit.
    """
    if isinstance(seconds, bool) or not isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive and finite")
    deadline = monotonic() + seconds
    graph = row_graph(times, pairs, eps, index, terms, clearance)
    answer, model = decision_backend._solve_graph(graph, deadline)
    if answer != "sat":
        return None
    encoded = {name: decision_backend._encode(value) for name, value in model.items()}
    native = {name: decision_backend._decode(encoded[name]) for name in graph.native}
    encoded.update({name: decision_backend._serialize(value)
                    for name, value in optical_graph.prior_lift(native).items()})
    receipt = {"kind": decision_backend.KIND, "values": encoded}
    if not decision_backend.verify_algebraic_model(graph, receipt):
        raise ArithmeticError("candidate counterexample failed exact replay")
    return receipt
