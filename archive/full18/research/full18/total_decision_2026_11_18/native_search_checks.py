"""Exercise native proposal generation and independent exact optical replay."""

from fractions import Fraction as Q
from itertools import islice

import decision_backend as backend
import native_search as search
from optical_graph import build_graph
from decide_workpiece import decide, verify_result


def check():
    times = (Q(0), Q(1, 20))
    readings = ((Q(887, 100), Q(0)), (Q(732, 100), Q(-502, 100)))
    epsilon = Q(1, 100)
    result = search.native_worker(times, readings, epsilon)
    assert result["status"] == "YES"
    graph = build_graph(times, readings, epsilon)
    assert backend.verify_algebraic_model(graph, result["certificate"])
    assert not backend.verify_algebraic_model(build_graph(times, readings, 0), result["certificate"])
    public = decide(times, readings, epsilon, fit_seconds=0, exact_seconds=0)
    assert public["status"] == "YES" and verify_result(times, readings, epsilon, public)
    # The catalogue includes an irrational strictly between 0 and 1. Its
    # rank and an ordinary rational rank occur together in a finite composition.
    examples = tuple(islice(search.scalar_stream(), 8))
    irrational_index, root = next((i, a) for i, a in enumerate(examples)
                                  if not isinstance(a, Q) and 0 < a < 1)
    ranks = list(search.rank_vectors(irrational_index+1, 2))
    assert (irrational_index, 1) in ranks and len(ranks) == irrational_index+2
    encoded = backend._serialize(root)
    assert isinstance(encoded, dict) and backend._decode(encoded) == root
    return {"source": result["native_search"], "verified_atoms": len(graph.atoms),
            "screen_readings": tuple(tuple(map(str, p)) for p in readings),
            "irrational_catalogue_example": encoded}


if __name__ == "__main__":
    print(check())
