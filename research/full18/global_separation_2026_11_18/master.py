"""Find normalized row potentials on a finite sample, using exact rational LRA.

The measured rays enter through samples supplied by the caller. A polynomial
that passes these finite constraints still needs verification on its whole row.
"""

from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
import sys


BACKEND = Path(__file__).resolve().parents[1] / "total_decision_2026_11_18"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from decision_backend import _arithmetic
from optical_graph import NATIVE, exact


GEOMETRY = frozenset(("bx", "by", "g", "d"))
CHART = frozenset(NATIVE)


def _monomial(factors):
    powers = {}
    for name, power in factors:
        if name not in CHART or type(power) is not int or power <= 0 or name in powers:
            raise ValueError("expected distinct native coordinates with positive integer powers")
        powers[name] = power
    if sum(powers.get(name, 0) for name in GEOMETRY) > 1:
        raise ValueError("potentials must be jointly affine in the four geometry coordinates")
    return tuple(sorted(powers.items()))


def geometry_affine_basis(optical_monomials):
    """Extend a sparse optical basis by its products with bx, by, g and d."""
    optical = {_monomial(factors) for factors in optical_monomials}
    if () not in optical or any(name in GEOMETRY for mon in optical for name, _ in mon):
        raise ValueError("expected optical monomials including the constant ()")
    terms = set(optical)
    for mon in optical:
        terms.update(tuple(sorted((*mon, (name, 1)))) for name in GEOMETRY)
    return tuple(sorted(terms))


def _features(point, basis):
    if not isinstance(point, Mapping) or set(point) != CHART:
        raise ValueError("a sample must specify all eighteen native chart coordinates")
    values = {name: exact(value) for name, value in point.items()}
    powers = {(name, n): values[name]**n for name, n in {pair for mon in basis for pair in mon}}
    result = []
    for mon in basis:
        value = Fraction(1)
        for pair in mon:
            value *= powers[pair]
        result.append(value)
    return tuple(result)


def fit_potentials(samples_by_row, monomials):
    """Return nonzero row polynomials, or None for an infeasible finite master.

    samples_by_row maps a nonnegative integer observation index to an iterable
    of rational dictionaries in optical_graph.NATIVE chart coordinates.
    monomials includes (), together with the desired sparse optical or
    optical-times-geometry products. Terms and rows can arrive in any order.
    A row omitted from the output has the zero polynomial.
    """
    if not isinstance(samples_by_row, Mapping) or not samples_by_row:
        raise ValueError("expected at least one indexed row")
    if any(type(row) is not int or row < 0 for row in samples_by_row):
        raise ValueError("expected nonnegative integer row indices")
    basis = tuple(sorted({_monomial(factors) for factors in monomials}))
    if not basis or basis[0] != ():
        raise ValueError("basis must contain the constant monomial ()")
    features = {row: set(_features(point, basis) for point in samples_by_row[row])
                for row in sorted(samples_by_row)}

    z3, _ = _arithmetic()
    solver = z3.SolverFor("QF_LRA")
    columns = {row: [z3.Real(f"p_{row}_{j}") for j in range(len(basis))] for row in features}
    for j, mon in enumerate(basis):
        solver.add(z3.Sum([coeff[j] for coeff in columns.values()]) == (-1 if not mon else 0))
    for row, vectors in features.items():
        for vector in sorted(vectors):
            solver.add(z3.Sum([z3.Q(v.numerator, v.denominator)*c
                               for c, v in zip(columns[row], vector) if v]) >= 0)
    status = solver.check()
    if status == z3.unsat:
        return None
    if status != z3.sat:
        raise RuntimeError(f"exact finite separation master did not finish: {solver.reason_unknown()}")

    model = solver.model()
    coeffs = {row: [model.eval(c, model_completion=True).as_fraction() for c in unknowns]
              for row, unknowns in columns.items()}
    for j, mon in enumerate(basis):
        if sum(c[j] for c in coeffs.values()) != (-1 if not mon else 0):
            raise ArithmeticError("finite master failed its exact normalization check")
    for row, vectors in features.items():
        if any(sum(c*v for c, v in zip(coeffs[row], point)) < 0 for point in vectors):
            raise ArithmeticError("finite master failed its exact sample check")

    return [{"row": row, "terms": [[str(c), [list(pair) for pair in mon]]
                                   for c, mon in zip(unscaled, basis) if c]}
            for row, unscaled in coeffs.items() if any(unscaled)]
