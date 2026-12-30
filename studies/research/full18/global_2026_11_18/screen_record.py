"""Run observation-only global tests on one coupled 200-sample workpiece record."""

import argparse
import json
from fractions import Fraction as Q
from pathlib import Path

from bridge_cone import grid_proof
from corotation import exact_number, exclude_resonance, precision
from corotation_decide import decide_ambiguity, verify_proposal
from positive_radius import check_prior_inequalities, radius_certificate


def read_scan(path, epsilon):
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=Q)
    if data.get("model") not in (None, "coupled_vector_snell_three_prism",
                                  "Exact coupled full-vector Snell, three ordered prisms"):
        raise ValueError("this certificate requires the coupled full18 optical model")
    if "samples" in data:
        rows = data["samples"]
        if [exact_number(r["sample"]) for r in rows] != list(range(200)):
            raise ValueError("expected sample IDs 0 through 199 in order")
        times = [r["time_exact"] for r in rows]
        pairs = [(r["x"], r["y"]) for r in rows]
    else:
        times, pairs = data["timestamps"], data["observations"]
    if list(map(exact_number, times)) != [Q(k,20) for k in range(200)]:
        raise ValueError("expected the exact k/20 clock for k=0 through 199")
    if len(pairs) != 200 or any(len(p) != 2 for p in pairs):
        raise ValueError("expected 200 planar positions")
    if epsilon is None:
        if "observation_error_per_coordinate_exact" not in data:
            raise ValueError("supply --epsilon for a record without a declared coordinate allowance")
        epsilon = exact_number(data["observation_error_per_coordinate_exact"])
    if epsilon < 0:
        raise ValueError("negative error allowance")
    return [tuple(map(exact_number, p)) for p in pairs], epsilon


def screen(pairs, epsilon, cells_per_hz, strides, proposal=None):
    check_prior_inequalities()
    guards = radius_certificate(pairs, epsilon)
    folded = grid_proof([p[1] for p in pairs], epsilon, cells_per_hz)
    with precision(100):
        witnesses = []
        for stride in strides:
            cert = exclude_resonance(pairs, epsilon, stride)
            if cert is not None:
                witnesses.append(cert)
    if proposal is not None:
        ambiguity = verify_proposal(pairs, epsilon, proposal)
    else:
        try:
            ambiguity = decide_ambiguity(pairs, epsilon)
        except ImportError:
            ambiguity = {"status": "undecided", "proposal_search": "requires NumPy and SciPy"}
    return {"model": "coupled_vector_snell_three_prism", "clock": "k/20, k=0..199",
            "component_error": str(epsilon), "full18_recovery": ambiguity["status"],
            "physical_existence": ambiguity.get("physical_existence", "unverified"),
            "ambiguity_test": ambiguity, "transmission": guards,
            "folded_speed_and_beam_sign": folded,
            "axial_modular_speed_exclusions": witnesses}


if __name__ == "__main__":
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("record", type=Path)
    app.add_argument("--epsilon", type=Q, help="hard coordinate error, e.g. 1/100000")
    app.add_argument("--cells-per-hz", type=int, default=200)
    app.add_argument("--witness", type=Path, help="replay a previously proposed ambiguity witness")
    app.add_argument("--stride", action="append", type=int, choices=range(1,40),
                     help="test one stride, repeatable; default tests all 39")
    args = app.parse_args()
    try:
        xy, eta = read_scan(args.record, args.epsilon)
        proposal = None
        if args.witness:
            saved = json.loads(args.witness.read_text(encoding="utf-8-sig"))
            proposal = saved.get("ambiguity_test", saved)["proposal"]
        result = screen(xy, eta, args.cells_per_hz, args.stride or range(1,40), proposal)
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        app.error(str(exc))
    print(json.dumps(result, indent=2))
