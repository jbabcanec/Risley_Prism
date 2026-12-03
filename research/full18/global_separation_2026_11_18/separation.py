"""Construct and replay row-separable full-prior NO certificates."""

import argparse
from dataclasses import replace
from fractions import Fraction
from itertools import islice
import json
from pathlib import Path
import sys

if __package__:
    from . import clearance, row_oracle
else:
    import clearance
    import row_oracle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "total_decision_2026_11_18"))
from decide_workpiece import header, normalize, read_workpiece, support_check

KIND = "geometry_affine_separation_v1"
COVER = "geometry_helly_cover_v1"
OPTICS = tuple(v for v in row_oracle.optical_graph.NATIVE if v not in row_oracle.GEOMETRY)


def _normalized(rows, count, local=False):
    if type(rows) is not list or not rows or (local and len(rows) > 5):
        raise ValueError("expected nonempty indexed rows; a Helly leaf uses at most five")
    total = row_oracle.optical_graph.Expr()
    decoded = {}
    for row in rows:
        index = row["row"]
        if type(index) is not int or not 0 <= index < count or index in decoded:
            raise ValueError("row index is repeated or outside this workpiece")
        poly = row_oracle.nonexistence._decode(row["terms"], row_oracle.optical_graph.NATIVE)
        poly = row_oracle._potential(poly)
        if local and any(name not in row_oracle.GEOMETRY for m in poly for name, _ in m):
            raise ValueError("a Helly leaf requires affine functions of the four geometry settings")
        total += row_oracle.optical_graph.Expr(poly)
        decoded[index] = poly
    if total != {(): -1}:
        raise ValueError("the row polynomials must sum identically to -1")
    return decoded


def _bounded_graph(times, pairs, eps, index, poly, floor, bounds):
    graph = row_oracle.row_graph(times, pairs, eps, index, poly, floor)
    atoms, labels = list(graph.atoms), list(graph.labels)
    for name, (lo, hi) in sorted(bounds.items()):
        variable = row_oracle.optical_graph.Expr({((name, 1),): Fraction(1)})
        atoms.extend((("ge", dict(variable - lo)), ("ge", dict(hi - variable))))
        labels.extend(("cell_lower_" + name, "cell_upper_" + name))
    return replace(graph, atoms=tuple(atoms), labels=tuple(labels))


def _leaves(certificate, leaf_key="rows"):
    if certificate["kind"] == KIND:
        yield certificate["rows"], {}
        return
    if certificate["kind"] != COVER:
        raise ValueError("unknown separation certificate")
    # Start with the whole chart. The native angular caps and the glass
    # bounds put every optical coordinate inside [-2,2].
    pending = [(certificate["tree"], {})]
    while pending:
        node, bounds = pending.pop()
        if leaf_key in node:
            if set(node) != {leaf_key}:
                raise ValueError("a leaf must contain only its proof")
            yield node[leaf_key], bounds
            continue
        if set(node) != {"axis", "cut", "left", "right"} or node["axis"] not in OPTICS:
            raise ValueError("expected a complete optical binary split")
        name = node["axis"]
        cut = row_oracle.optical_graph.exact(node["cut"])
        lo, hi = bounds.get(name, (Fraction(-2), Fraction(2)))
        if not lo < cut < hi:
            raise ValueError("cut must lie strictly inside its inherited interval")
        pending.append((node["right"], bounds | {name: (cut, hi)}))
        pending.append((node["left"], bounds | {name: (lo, cut)}))


def _support(times, pairs, eps, i):
    return support_check((times[i],), (pairs[i],), eps)


def _valid_row(times, pairs, eps, index, polynomial, proof, floor, bounds):
    if proof["kind"] == "anchored_local_bound_v1":
        if __package__:
            from .anchored import verify_anchored
        else:
            from anchored import verify_anchored
        return verify_anchored(times, pairs, eps, index, polynomial, proof, floor)
    if proof["kind"] == "empty_row_screen_support_v1":
        support = _support(times, pairs, eps, index)
        return bool(support) and proof == {"kind": "empty_row_screen_support_v1", "support": support}
    if bounds:
        graph = _bounded_graph(times, pairs, eps, index, polynomial, floor, bounds)
        return row_oracle.nonexistence.verify_no(graph, proof)
    return row_oracle.verify_row(times, pairs, eps, index, polynomial, proof, floor)


def verify_certificate(times, pairs, eps, certificate):
    """Verify the polynomial identity and every row implication on its exact domain."""
    try:
        times, pairs, eps = normalize(times, pairs, eps)
        floor = row_oracle.optical_graph.exact(certificate["clearance"])
        if not clearance.authorized_clearance(times, pairs, eps, floor):
            return False
        local = certificate["kind"] == COVER
        for rows, bounds in _leaves(certificate):
            polys = _normalized(rows, len(times), local)
            for row in rows:
                i = row["row"]
                if not _valid_row(times, pairs, eps, i, polys[i], row["nonnegativity"], floor, bounds):
                    return False
        return True
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, OverflowError):
        return False


def prove_proposal(times, pairs, eps, proposal, *, steps_per_row=None):
    """Complete a normalized proposal with proofs. A bounded miss returns None."""
    times, pairs, eps = normalize(times, pairs, eps)
    if steps_per_row is not None and (type(steps_per_row) is not int or steps_per_row < 0):
        raise ValueError("step budget must be a nonnegative integer")
    # A JSON roundtrip gives the caller a reusable, untouched proposal.
    cert = json.loads(json.dumps(proposal))
    floor = row_oracle.optical_graph.exact(cert["clearance"])
    if not clearance.authorized_clearance(times, pairs, eps, floor):
        raise ValueError("physical clearance lacks a full-prior existence guarantee")
    jobs = []
    for rows, bounds in _leaves(cert):
        polys = _normalized(rows, len(times), cert["kind"] == COVER)
        for row in rows:
            if "nonnegativity" in row:
                continue
            i = row["row"]
            if support := _support(times, pairs, eps, i):
                row["nonnegativity"] = {"kind": "empty_row_screen_support_v1", "support": support}
            else:
                graph = _bounded_graph(times, pairs, eps, i, polys[i], floor, bounds)
                jobs.append((row, row_oracle.nonexistence.no_search_steps(graph)))
    for row, steps in jobs:
        candidates = steps if steps_per_row is None else islice(steps, steps_per_row)
        proof = next((item for item in candidates if item is not None), None)
        if proof is None:
            return None
        row["nonnegativity"] = proof
    if not verify_certificate(times, pairs, eps, cert):
        raise ValueError("completed row certificates failed exact replay")
    return header(times, pairs, eps) | {"status": "NO", "certificate": cert}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("proposal", type=Path, help="bare separation certificate or normalized row list")
    parser.add_argument("--epsilon", type=Fraction)
    parser.add_argument("--steps-per-row", type=int, help="optional limit on proof-search iterations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    times, pairs, eps = read_workpiece(args.record, args.epsilon)
    proposal = json.loads(args.proposal.read_text(encoding="utf-8-sig"))
    if isinstance(proposal, list):
        proposal = {"kind": KIND, "clearance": "0", "rows": proposal}
    result = prove_proposal(times, pairs, eps, proposal, steps_per_row=args.steps_per_row)
    if result is None:
        parser.exit(2, "Row proof budget exhausted. No workpiece verdict.\n")
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
