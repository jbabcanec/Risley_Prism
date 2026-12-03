"""Convert a local affine geometry separator into quadratic support candidates.

anchored_cuts(center, rows, lambdas={row: weight, ...}) uses exact rationals.
Alternatively supply neighborhood_radius_squared=r². In that mode validity
requires evidence that every L_i is nonnegative on its row for ||x-c||² < r².
The final lifted cover independently checks each global support before deciding
a workpiece. Constructing these candidates alone produces no workpiece verdict.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

if __package__:
    from . import agreement, separation
else:
    import agreement
    import separation


KIND = "anchored_local_bound_v1"


def _center(center):
    if not isinstance(center, Mapping) or set(center) != set(agreement.OPTICS):
        raise ValueError("the center must specify all fourteen optical coordinates")
    return {n: agreement.optics.exact(center[n]) for n in agreement.OPTICS}


@lru_cache(maxsize=1)
def _geometry_box():
    """Read the four affine interval constraints from the original native prior."""
    graph = agreement.optics.build_graph((), (), 0)
    atoms = dict(zip(graph.labels, graph.atoms, strict=True))
    box = {}
    for name in agreement.GEOMETRY:
        lo_op, lower = atoms[name + "_lower"]
        hi_op, upper = atoms[name + "_upper"]
        lo, hi = -lower.get((), 0), upper.get((), 0)
        var = agreement.optics.Expr({((name, 1),): Fraction(1)})
        if lo_op != "ge" or hi_op != "ge" or lower != var-lo or upper != hi-var or lo > hi:
            raise ArithmeticError("unexpected native geometry prior for " + name)
        box[name] = lo, hi
    return box


def _deficit(poly):
    minimum = poly.get((), 0)
    for n, (lo, hi) in _geometry_box().items():
        weight = poly.get(((n, 1),), 0)
        minimum += weight * (lo if weight >= 0 else hi)
    return max(0, -minimum)


def _cut(center, row, poly, weight):
    direction = {n: 2*weight*c for n, c in center.items() if weight*c}
    if weight:
        direction["norm2"] = -weight
    for n in agreement.GEOMETRY:
        if coefficient := poly.get(((n, 1),)):
            direction[n] = -coefficient
    bound = poly.get((), 0) + weight*sum(c*c for c in center.values())
    return agreement.Cut(row, direction, bound)


@dataclass(frozen=True)
class AnchoredCuts:
    """Global support candidates; radius_squared=None represents infinite radius.

    Given valid cuts, their sum excludes every scanner with squared optical
    distance strictly below radius_squared. Equality can allow agreement.
    """
    cuts: tuple
    radius_squared: Fraction | None


def anchored_cuts(center, rows, *, lambdas=None, neighborhood_radius_squared=None):
    """Return agreement.Cuts for L_i(q) + lambda_i * ||x-center||².

    center supplies all 14 native optical chart coordinates. rows is the
    separation proposal list (one to five original row ordinals with affine
    geometry terms summing identically to -1). Specify either a row-indexed
    lambdas mapping or the squared radius of a proved neighborhood. The
    latter chooses lambda_i = max(0, -min_Q L_i)/r² on the native geometry box Q.
    """
    center = _center(center)
    if type(rows) is not list or not 1 <= len(rows) <= 5:
        raise ValueError("expected a list of one to five local geometry scores")
    if any(not isinstance(row, Mapping) or type(row.get("row")) is not int for row in rows):
        raise ValueError("expected an integer ordinal on every row")
    polys = separation._normalized(rows, max(row["row"] for row in rows) + 1, local=True)
    if (lambdas is None) == (neighborhood_radius_squared is None):
        raise ValueError("supply either a row weight mapping or a squared neighborhood radius")
    if lambdas is None:
        r2 = agreement.optics.exact(neighborhood_radius_squared)
        if r2 <= 0:
            raise ValueError("a neighborhood must have positive squared radius")
        weights = {row: _deficit(poly)/r2 for row, poly in polys.items()}
    else:
        if (not isinstance(lambdas, Mapping) or set(lambdas) != set(polys)
                or any(type(key) is not int for key in lambdas)):
            raise ValueError("supply an exact weight for each original row ordinal")
        weights = {row: agreement.optics.exact(value) for row, value in lambdas.items()}
        if any(weight < 0 for weight in weights.values()):
            raise ValueError("radial weights must be nonnegative")
    cuts = tuple(_cut(center, row, poly, weights[row]) for row, poly in polys.items())
    total = sum(weights.values())
    return AnchoredCuts(cuts, Fraction(1, 1)/total if total else None)


def ball_conflict(center, cuts, box, *, indices=None):
    """Compile rational Farkas multipliers when the whole box is inside this ball.

    cuts is the complete indexed sequence passed to agreement.verify_outer_conflict.
    indices selects the one to five anchored cuts in that sequence (default: all).
    The center and selected coefficients must reconstruct a normalized anchored
    family. The closed optical box uses agreement's [-2,2] defaults for omitted
    axes. Return None at or beyond the radius, where this formula gives no proof.
    """
    center = _center(center)
    selected = tuple(range(len(cuts))) if indices is None else tuple(indices)
    if (not 1 <= len(selected) <= 5 or
            any(type(j) is not int or not 0 <= j < len(cuts) for j in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("supply one to five distinct ordinals from the global cut pool")
    total, bias = Fraction(0), Fraction(0)
    geom = dict.fromkeys(agreement.GEOMETRY, Fraction(0))
    for index in selected:
        direction, bound = cuts[index].coefficients()
        weight = -direction.get("norm2", 0)
        if weight < 0 or any(direction.get(n, 0) != 2*weight*c for n, c in center.items()):
            raise ValueError("selected cut has the wrong center or radial coefficient")
        total += weight
        bias += bound
        for n in geom:
            geom[n] += direction.get(n, 0)
    if any(geom.values()) or bias != total*sum(c*c for c in center.values()) - 1:
        raise ValueError("the selected affine geometry scores must sum to minus one")
    box = agreement._box({} if box is None else box)
    farthest2 = sum(max((lo-center[n])**2, (hi-center[n])**2)
                    for n, (lo, hi) in box.items())
    margin = 1 - total*farthest2
    if margin <= 0:
        return None
    multipliers = {f"cut_{index}": str(1/margin) for index in selected}
    if total:
        multipliers["secant"] = str(total/margin)
        for n, (lo, hi) in box.items():
            slope = total*(lo+hi-2*center[n])
            if slope:
                face = "upper_" if slope > 0 else "lower_"
                multipliers[face+n] = str(abs(slope)/margin)
    return multipliers


def verify_anchored(times, pairs, eps, i, polynomial, proof, floor):
    """Replay a global support proof from a local rational refutation and a box bound.

    Within the supplied optical box, local_proof establishes L >= 0 on
    the selected row. Outside the box the squared distance to its interior
    center is at least the smallest squared distance to a constrained face.
    The physical guard floor and observation bounds come from the caller.
    """
    try:
        if (not isinstance(proof, Mapping) or set(proof) != {
                "kind", "center", "bounds", "affine_terms", "penalty", "local_proof"}
                or proof["kind"] != KIND):
            return False
        center = _center(proof["center"])
        raw_box = proof["bounds"]
        if not isinstance(raw_box, Mapping) or not raw_box or set(raw_box).difference(center):
            return False
        bounds = {}
        distances = []
        for name, limits in raw_box.items():
            if not isinstance(limits, (list, tuple)) or len(limits) != 2:
                return False
            lo, hi = map(agreement.optics.exact, limits)
            if not lo < center[name] < hi:
                return False
            bounds[name] = lo, hi
            distances.extend((center[name]-lo, hi-center[name]))
        weight = agreement.optics.exact(proof["penalty"])
        row = agreement.row_oracle
        affine = row._potential(row.nonexistence._decode(proof["affine_terms"], agreement.GEOMETRY))
        if weight < 0 or weight * min(distances)**2 < _deficit(affine):
            return False
        if _cut(center, i, affine, weight).potential() != row._potential(polynomial):
            return False
        graph = separation._bounded_graph(times, pairs, eps, i, affine, floor, bounds)
        return row.nonexistence.verify_no(graph, proof["local_proof"])
    except (TypeError, ValueError, IndexError, KeyError, ZeroDivisionError, OverflowError):
        return False
