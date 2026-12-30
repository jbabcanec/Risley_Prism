"""SMT-LIB queries for agreement of lifted scanner rows.

write_agreement(stream, times, pairs, epsilon) writes exact feasibility.
With mode="hull" it writes the intersection of the convex hulls of the
lifted rows in 19 dimensions. Hull SAT can reflect positive optical
variance. Each hull uses at most 20 points, by Carathéodory's theorem.

For smaller queries, write_support tests one proposed upper support bound
with one row graph. write_outer uses any collection of already certified
such cuts in a 19-variable linear program and a secant for a chosen optical
box. Outer UNSAT excludes that box conditional on the supplied cuts. A
positive clearance concerns its restricted domain unless separately authorized.
All graph and master coefficients are rational.
"""

from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Mapping

if __package__:
    from . import clearance as guard_bounds
    from . import row_oracle, synthesize
else:
    import clearance as guard_bounds
    import row_oracle
    import synthesize

optics = row_oracle.optical_graph
OPTICS = tuple(n for n in optics.NATIVE if n not in row_oracle.GEOMETRY)
GEOMETRY = tuple(n for n in optics.NATIVE if n in row_oracle.GEOMETRY)
LIFT = (*OPTICS, *GEOMETRY, "norm2")
COPIES = len(LIFT) + 1
SIGNS = {"eq": "=", "gt": ">", "ge": ">="}


def _coord(name):
    return optics.Expr({((name, 1),): Fraction(1)})


def _smt(poly, names):
    terms = (synthesize._product(names, mon, synthesize._number(c)) for mon, c in poly.items())
    return synthesize._combine("+", terms, "0")


def _emit_atoms(out, graph, names, floor):
    for (relation, coefficients), label in zip(graph.atoms, graph.labels, strict=True):
        if floor and relation == "gt" and not row_oracle._clock_branch(label):
            prefix, _, suffix = label.partition("_")
            native_label = "k0_" + suffix if prefix.startswith("k") and prefix[1:].isdecimal() else label
            if native_label not in row_oracle.PHYSICAL_GUARDS:
                raise ValueError("unknown physical guard in optical graph")
            relation, coefficients = "ge", optics.Expr(coefficients) - floor
        print(f"(assert ({SIGNS[relation]} {_smt(coefficients, names)} 0))", file=out)


def _declare(out, names):
    for name in names:
        print(f"(declare-const {name} Real)", file=out)


def _norm(names):
    return synthesize._combine("+", (f"(* {names[n]} {names[n]})" for n in OPTICS), "0")


def _floor(clearance):
    floor = optics.exact(clearance)
    if floor < 0:
        raise ValueError("physical clearance must be nonnegative")
    return floor


def write_agreement(stream, times, pairs, epsilon, *, mode="exact", clearance=0):
    """Stream the exact shared scanner graph or the explicitly requested hull relaxation.

    Each lifted point is (14 optics, 4 geometry, ||optics||²). For positive
    weights, zero variance forces every optical setting to equal the mean.
    The common mean geometry then belongs to each fixed-optics convex row
    fiber, including when physical inequalities are strict. Thus zero
    variance can be compiled directly to one shared scanner graph.
    """
    times, pairs, eps = synthesize.normalize(times, pairs, epsilon)
    floor = _floor(clearance)
    if mode not in ("exact", "hull"):
        raise ValueError("agreement mode must be 'exact' or 'hull'")
    print("(set-logic QF_NRA)", file=stream)
    if mode == "exact" or not times:
        # Even an empty record retains its original native prior.
        graph = optics.build_graph(times, pairs, eps)
        names = {n: n for n in graph.variables}
        _declare(stream, graph.variables)
        _emit_atoms(stream, graph, names, floor)
    else:
        _declare(stream, ("mean_" + n for n in LIFT))
        for row, (time, pair) in enumerate(zip(times, pairs, strict=True)):
            graph = optics.build_graph((time,), (pair,), eps)
            columns = {n: [] for n in LIFT}
            weights = []
            for j in range(COPIES):
                prefix = f"r{row}_c{j}__"
                weight = prefix + "weight"
                names = {n: prefix + n for n in graph.variables}
                _declare(stream, (*names.values(), weight))
                _emit_atoms(stream, graph, names, floor)
                print(f"(assert (>= {weight} 0))", file=stream)
                weights.append(weight)
                for n in LIFT:
                    value = _norm(names) if n == "norm2" else names[n]
                    columns[n].append(f"(* {weight} {value})")
            total = synthesize._combine("+", weights, "0")
            print(f"(assert (= {total} 1))", file=stream)
            for n in LIFT:
                mean = synthesize._combine("+", columns[n], "0")
                print(f"(assert (= mean_{n} {mean}))", file=stream)
    print("(check-sat)", file=stream)


@dataclass(frozen=True)
class Cut:
    """Claim direction·lift <= bound over an entire row; sparse native coordinate map."""
    row: int
    direction: Mapping
    bound: object

    def coefficients(self):
        if type(self.row) is not int or self.row < 0:
            raise ValueError("cut row must be a nonnegative index")
        if not isinstance(self.direction, Mapping) or set(self.direction).difference(LIFT):
            raise ValueError("cut direction must use only lifted coordinate names")
        return {n: optics.exact(c) for n, c in self.direction.items()}, optics.exact(self.bound)

    def potential(self):
        """Polynomial bound − direction·lift for exact row nonnegativity replay."""
        coefs, bound = self.coefficients()
        potential = optics.Expr.of(bound)
        for n, c in coefs.items():
            if n == "norm2":
                for optic in OPTICS:
                    potential -= c * _coord(optic) * _coord(optic)
            else:
                potential -= c * _coord(n)
        return potential


def write_support(stream, times, pairs, epsilon, cut, *, clearance=0):
    """Search for one strict violation of a rational cut; include equality in the valid side."""
    times, pairs, eps = synthesize.normalize(times, pairs, epsilon)
    graph = row_oracle.row_graph(times, pairs, eps, cut.row, cut.potential(), _floor(clearance))
    print("(set-logic QF_NRA)", file=stream)
    names = {n: n for n in graph.variables}
    _declare(stream, names.values())
    _emit_atoms(stream, graph, names, 0)
    print("(check-sat)", file=stream)


def _box(box):
    if not isinstance(box, Mapping) or set(box).difference(OPTICS):
        raise ValueError("expected a box on optical coordinates only")
    result = {}
    for n in OPTICS:
        lo, hi = map(optics.exact, box.get(n, (-2, 2)))
        if lo > hi:
            raise ValueError("optical box has reversed endpoints")
        result[n] = lo, hi
    return result


def secant_error(box):
    """Maximum excess of the sum of coordinate secants over ||m||² on this box."""
    return sum((hi - lo)**2 for lo, hi in _box(box).values()) / 4


def _halfspaces(cuts, box, max_variance, cut_indices=None):
    """Return the outer LP as labeled rational affine polynomials >= 0."""
    box = _box({} if box is None else box)
    max_variance = optics.exact(max_variance)
    if max_variance < 0:
        raise ValueError("the requested variance must be nonnegative")
    halfspaces = {}
    intervals = box | {"d": (50, 200), "g": (2, 15), "bx": (-5, 5), "by": (-5, 5)}
    for n, (lo, hi) in intervals.items():
        halfspaces["lower_" + n] = _coord(n) - lo
        halfspaces["upper_" + n] = hi - _coord(n)
    moment = _coord("norm2")
    halfspaces["moment_nonnegative"] = moment
    upper = optics.Expr.of(max_variance)
    lower = optics.Expr()
    for n, (lo, hi) in box.items():
        center = (lo + hi) / 2
        upper += (lo + hi) * _coord(n) - lo * hi
        lower += 2 * center * _coord(n) - center**2
    halfspaces["secant"] = upper - moment
    halfspaces["tangent"] = moment - lower
    selected = enumerate(cuts) if cut_indices is None else ((i, cuts[i]) for i in cut_indices)
    for index, cut in selected:
        coefs, bound = cut.coefficients()
        lhs = sum((c * _coord(n) for n, c in coefs.items()), optics.Expr())
        halfspaces[f"cut_{index}"] = bound - lhs
    return halfspaces


def write_outer(stream, cuts, *, box=None, max_variance=0):
    """Write an LRA necessary condition for variance <= max_variance on a box.

    Cuts must hold on the rows used to define the convex hulls (global row
    supports suffice). The box constrains the common mean. For K>=1 and
    any mean m in it, ||m||² <= U(m) = sum((lo+hi)*m-lo*hi). Thus
    t-U(m) <= max_variance is necessary. Geometry and the optical default
    [-2,2] bounds follow from the native prior, and t>=0 holds for all hulls.
    """
    halfspaces = _halfspaces(cuts, box, max_variance)
    names = {n: "mean_" + n for n in LIFT}
    print("(set-logic QF_LRA)", file=stream)
    _declare(stream, names.values())
    for poly in halfspaces.values():
        print(f"(assert (>= {_smt(poly, names)} 0))", file=stream)
    print("(check-sat)", file=stream)


def _replay(halfspaces, multipliers):
    if not isinstance(multipliers, Mapping):
        return False
    total = optics.Expr()
    for label, raw_weight in multipliers.items():
        weight = optics.exact(raw_weight)
        if weight < 0 or label not in halfspaces:
            return False
        total += weight * halfspaces[label]
    return total == {(): -1}


def verify_outer_conflict(cuts, multipliers, *, box=None, max_variance=0):
    """Replay a rational Farkas identity for this box, conditional on cut validity."""
    try:
        if not isinstance(multipliers, Mapping) or any(type(key) is not str for key in multipliers):
            return False
        if not isinstance(cuts, (list, tuple)):
            cuts = tuple(cuts)
        indices = []
        for label in multipliers:
            if label.startswith("cut_"):
                index = int(label[4:])
                if not 0 <= index < len(cuts) or label != f"cut_{index}":
                    return False
                indices.append(index)
        # The full receipt checks the pool once. A leaf only needs the
        # supports whose multipliers occur in its own rational identity.
        return _replay(_halfspaces(cuts, box, max_variance, indices), multipliers)
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return False


def find_outer_conflict(cuts, *, box=None, max_variance=0):
    """Return exact rational contradiction multipliers for the outer LP, or None."""
    halfspaces = _halfspaces(cuts, box, max_variance)
    z3, _ = row_oracle.decision_backend._arithmetic()
    solver = z3.SolverFor("QF_LRA")
    weights = {label: z3.Real("w_" + label) for label in halfspaces}
    for weight in weights.values():
        solver.add(weight >= 0)
    for mon in ((), *(((n, 1),) for n in LIFT)):
        column = [(poly[mon], weights[label]) for label, poly in halfspaces.items() if mon in poly]
        target = -1 if not mon else 0
        solver.add(z3.Sum([z3.Q(c.numerator, c.denominator) * w for c, w in column]) == target)
    answer = solver.check()
    if answer == z3.unsat:
        return None
    if answer != z3.sat:
        raise RuntimeError("linear conflict search failed: " + solver.reason_unknown())
    model = solver.model()
    proof = {}
    for label, w in weights.items():
        value = model.eval(w, model_completion=True).as_fraction()
        if value:
            proof[label] = str(value)
    if not _replay(halfspaces, proof):
        raise ArithmeticError("linear contradiction failed rational replay")
    return proof


def verify_workpiece_cell(times, pairs, epsilon, cuts, multipliers, support_proofs, *,
                          box=None, clearance=0):
    """Check exclusion of scanners in this optical cell, replaying its active support cuts.

    support_proofs maps LP labels such as "cut_2" to rational one-row
    nonnegativity proofs. The default box covers the entire native optical
    prior. At a positive authorized clearance the box conclusion concerns
    scanners surviving that floor. A cover of the entire prior is required
    to transfer exclusion at a positive floor to the original strict model.
    """
    try:
        times, pairs, eps = synthesize.normalize(times, pairs, epsilon)
        cuts = tuple(cuts)
        floor = _floor(clearance)
        if not times or not guard_bounds.authorized_clearance(times, pairs, eps, floor):
            return False
        if not verify_outer_conflict(cuts, multipliers, box=box):
            return False
        if not isinstance(support_proofs, Mapping):
            return False
        for index, cut in enumerate(cuts):
            key = f"cut_{index}"
            if optics.exact(multipliers.get(key, 0)) > 0:
                if not row_oracle.verify_row(times, pairs, eps, cut.row, cut.potential(),
                                             support_proofs[key], floor):
                    return False
        return True
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
        return False
