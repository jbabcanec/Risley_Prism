"""Full-prior exclusion by shared, independently checked one-row support cuts.

The certificate has kind "lifted_agreement_cover_v1", an exact rational
clearance, a list of cuts and a tree. Each cut has row, direction, bound and
nonnegativity. Its direction is a sparse mapping on agreement.LIFT. The
claim direction·lift <= bound applies to the entire selected row. A leaf
has one field, multipliers, indexed by outer LP constraint labels. Internal
nodes have axis, cut, left and right. Every split covers its boundary twice.
"""

import argparse
from collections.abc import Mapping
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from . import agreement, clearance, separation
else:
    import agreement
    import clearance
    import separation

KIND = "lifted_agreement_cover_v1"


def _cut(item):
    if isinstance(item, agreement.Cut):
        return item
    if not isinstance(item, Mapping):
        raise ValueError("expected a lifted support cut")
    return agreement.Cut(item["row"], item["direction"], item["bound"])


def verify_lifted_certificate(times, pairs, eps, certificate):
    """Replay each global row cut once, then all the rational cell contradictions."""
    try:
        times, pairs, eps = separation.normalize(times, pairs, eps)
        if not times or certificate["kind"] != KIND:
            return False
        floor = agreement.optics.exact(certificate["clearance"])
        if not clearance.authorized_clearance(times, pairs, eps, floor):
            return False
        entries = certificate["cuts"]
        if type(entries) is not list or not entries:
            return False
        cuts = [_cut(entry) for entry in entries]
        for cut, entry in zip(cuts, entries, strict=True):
            poly = cut.potential()
            if cut.row >= len(times) or not separation._valid_row(
                    times, pairs, eps, cut.row, poly, entry["nonnegativity"], floor, {}):
                return False
        cover = {"kind": separation.COVER, "tree": certificate["tree"]}
        for multipliers, box in separation._leaves(cover, leaf_key="multipliers"):
            if not agreement.verify_outer_conflict(cuts, multipliers, box=box, max_variance=0):
                return False
        return True
    except (KeyError, TypeError, ValueError, OverflowError, IndexError, ZeroDivisionError):
        return False


def build_lifted_cover(cuts, max_depth, *, max_nodes=None, axis_order=None, balls=()):
    """Return a complete LP proof tree for supplied cuts, or None within the limits.

    max_depth=0 checks only the entire prior. max_nodes counts all attempted
    LPs, including the root. axis_order may permute all 14 optical coordinates.
    Splitting their midpoints cyclically ensures every infinite branch shrinks
    in all optics. This constructs the tree only. The cuts and their original
    row proofs are bound by verify_lifted_certificate when assembling a NO.
    Optional balls carry a full optical center and indices into the cut pool.
    A box inside a certified ball has closed-form multipliers.
    """
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("maximum split depth must be a nonnegative integer")
    if max_nodes is not None and (type(max_nodes) is not int or max_nodes < 0):
        raise ValueError("node budget must be a nonnegative integer or None")
    order = agreement.OPTICS if axis_order is None else tuple(axis_order)
    if len(order) != len(agreement.OPTICS) or set(order) != set(agreement.OPTICS):
        raise ValueError("axis_order must permute all fourteen optical coordinates")
    cuts = tuple(_cut(item) for item in cuts)
    for cut in cuts:
        cut.coefficients()
    if not cuts:
        return None
    balls = tuple(balls)
    if balls:
        if __package__:
            from .anchored import ball_conflict
        else:
            from anchored import ball_conflict
    root = {}
    pending = [(root, {}, 0)]
    visited = 0
    while pending:
        if max_nodes is not None and visited >= max_nodes:
            return None
        node, box, depth = pending.pop()
        visited += 1
        conflict = None
        for ball in balls:
            conflict = ball_conflict(ball["center"], cuts, box, indices=ball["indices"])
            if conflict is not None:
                break
        if conflict is None:
            conflict = agreement.find_outer_conflict(cuts, box=box, max_variance=0)
        if conflict is not None:
            node["multipliers"] = conflict
            continue
        if depth == max_depth:
            return None
        axis = order[depth % len(order)]
        lo, hi = box.get(axis, (Fraction(-2), Fraction(2)))
        middle = (lo + hi) / 2
        left, right = {}, {}
        node.update(axis=axis, cut=str(middle), left=left, right=right)
        pending.append((right, box | {axis:(middle, hi)}, depth+1))
        pending.append((left, box | {axis:(lo, middle)}, depth+1))
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("cut_file", type=Path, help="JSON object with clearance and cuts with row proofs")
    parser.add_argument("--epsilon", type=Fraction)
    parser.add_argument("--max-depth", type=int, required=True)
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    times, pairs, eps = separation.read_workpiece(args.record, args.epsilon)
    source = json.loads(args.cut_file.read_text(encoding="utf-8-sig"), parse_float=str)
    floor = agreement.optics.exact(source["clearance"])
    if not clearance.authorized_clearance(times, pairs, eps, floor):
        parser.error("requested physical floor lacks a full-prior existence guarantee")
    tree = build_lifted_cover(source["cuts"], args.max_depth, max_nodes=args.max_nodes,
                              balls=source.get("balls", ()))
    if tree is None:
        parser.exit(2, "No complete optical cover found within these limits. No workpiece verdict.\n")
    cert = {"kind": KIND, "clearance": str(floor), "cuts": source["cuts"], "tree": tree}
    if not verify_lifted_certificate(times, pairs, eps, cert):
        parser.error("support proofs or optical-cell contradictions failed replay")
    result = separation.header(times, pairs, eps) | {"status": "NO", "certificate": cert}
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
