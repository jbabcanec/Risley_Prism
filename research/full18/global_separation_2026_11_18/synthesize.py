"""Find geometry-affine row potentials directly from a timed workpiece.

    python synthesize.py workpiece.json --degree 1 --smt2 rows.smt2
    python synthesize.py workpiece.json --degree 0 --search-seconds 10
    python synthesize.py workpiece.json --degree 0 --search-seconds 10 --prove --steps-per-row 1000 --output result.json

The input and optional --epsilon override follow decide_workpiece.py.
--degree bounds total optical degree. Every optical monomial also gets its
four separate products with bx, by, g and d. Alternatively --basis takes a
JSON file of monomials in the master's format, for example [[],[["bx",1]]].
--clearance defaults to the original strict physical guards at zero. --rows
selects original row ordinals. --bounds takes a JSON optical box, for example
{"v1":["-1/2","1/2"]}. A result applies on the specified box and clearance.

build_problem(times, pairs, epsilon, degree=0) exposes write_smt2(stream)
and search(seconds). search_and_prove(seconds, steps_per_row=None) attempts
full-prior proof replay after synthesis. On success it returns the ordinary
NO decision receipt. Otherwise the original search result carries a
proof_status explaining why it yielded no workpiece decision. Omitting
--steps-per-row gives the independent proof search unlimited iterations.
An SMT-LIB SAT answer means a separator exists in this
basis at this clearance. The search returns rational proposals for independent
row proof generation. An UNSAT answer concerns only the selected basis.
The time limit applies to the solver check, excluding construction and model
extraction. A caller can run the CLI in a worker for a strict wall deadline.
"""

import argparse
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement
import json
from math import isfinite, prod
from pathlib import Path

if __package__:
    from . import master, row_oracle, separation
else:
    import master
    import row_oracle
    import separation

from decide_workpiece import normalize, read_workpiece


def degree_basis(degree):
    """Optical polynomials through total degree d, jointly affine in geometry."""
    if type(degree) is not int or degree < 0:
        raise ValueError("optical degree must be a nonnegative integer")
    optics = tuple(name for name in master.NATIVE if name not in master.GEOMETRY)
    return master.geometry_affine_basis(
        Counter(combo).items() for d in range(degree + 1)
        for combo in combinations_with_replacement(optics, d)
    )


def _number(value):
    value = Fraction(value)
    magnitude = str(abs(value.numerator))
    if value.denominator != 1:
        magnitude = f"(/ {magnitude} {value.denominator})"
    return f"(- {magnitude})" if value < 0 else magnitude


def _combine(op, terms, unit):
    terms = list(terms)
    if len(terms) == 1:
        return terms[0]
    return "(" + op + " " + " ".join(terms) + ")" if terms else unit


def _product(names, mon, coefficient):
    factors = [] if coefficient == "1" else [coefficient]
    for name, power in mon:
        # Multiplication keeps this a pure ordered-ring formula.
        factors.extend([names[name]] * power)
    return _combine("*", factors, "1")


def _coeff(row, j):
    return f"c_{row}_{j}"


@dataclass(frozen=True)
class SynthesisProblem:
    times: tuple
    pairs: tuple
    epsilon: Fraction
    clearance: Fraction
    basis: tuple
    rows: tuple
    bounds: tuple

    def _lines(self):
        """Free constants are existentially assigned by SMT satisfiability."""
        yield "(set-logic NRA)"
        rows = self.rows
        for j, mon in enumerate(self.basis):
            yield f"; c_ROW_{j} multiplies " + (" ".join(f"{s}^{e}" for s, e in mon) or "1")
            for row in rows:
                yield f"(declare-const {_coeff(row, j)} Real)"
            column = _combine("+", (_coeff(row, j) for row in rows), "0")
            yield f"(assert (= {column} {'0' if mon else '(- 1)'}))"
        signs = {"eq": "=", "ge": ">=", "gt": ">"}
        for row in rows:
            graph = separation._bounded_graph(self.times, self.pairs, self.epsilon, row, {},
                                              self.clearance, dict(self.bounds))
            slot = graph.labels.index("row_potential_negative")
            if graph.labels.count("row_potential_negative") != 1 or graph.atoms[slot] != ("gt", {}):
                raise ArithmeticError("one-row checker disagrees on its potential slot")
            names = {name: f"ray{row}__{name}" for name in graph.variables}
            bound = " ".join(f"({name} Real)" for name in names.values())
            yield f"(assert (forall ({bound}) (=> (and"
            for i, (relation, polynomial) in enumerate(graph.atoms):
                if i == slot:
                    continue
                terms = (_product(names, mon, _number(c)) for mon, c in polynomial.items())
                expr = _combine("+", terms, "0")
                yield f" ({signs[relation]} {expr} 0)"
            potential = _combine("+", (_product(names, mon, _coeff(row, j))
                                       for j, mon in enumerate(self.basis)), "0")
            yield f") (>= {potential} 0))))"
        yield "(check-sat)"

    def write_smt2(self, stream):
        """Write a complete SMT-LIB query incrementally to an open text stream."""
        for line in self._lines():
            stream.write(line + "\n")

    def search(self, seconds):
        """Attempt one fixed-basis search and return a JSON-serializable result."""
        if isinstance(seconds, bool) or not isfinite(seconds) or seconds <= 0:
            raise ValueError("solver seconds must be positive and finite")
        z3, _ = master._arithmetic()
        solver = z3.SolverFor("NRA")
        solver.from_string("\n".join(self._lines()))
        solver.set(timeout=max(1, int(1000 * min(seconds, (2**31-1)/1000))))
        answer = solver.check()
        scope = {"rows": list(self.rows), "clearance": str(self.clearance),
                 "bounds": {name: list(map(str, limits)) for name, limits in self.bounds}}
        if answer == z3.unsat:
            return scope | {"status": "NO_SEPARATOR_IN_BASIS"}
        if answer != z3.sat:
            return scope | {"status": "SEARCH_INCONCLUSIVE", "reason": solver.reason_unknown()}
        model = solver.model()
        coeffs = [[z3.simplify(model.eval(z3.Real(_coeff(row, j)), model_completion=True))
                   for j in range(len(self.basis))] for row in self.rows]
        if any(not (z3.is_rational_value(c) or z3.is_algebraic_value(c))
               for row in coeffs for c in row):
            return scope | {"status": "SEARCH_INCONCLUSIVE",
                            "reason": "solver returned a non-numeral coefficient"}
        coeffs = _rationalize(z3, coeffs, self.basis)
        for j, mon in enumerate(self.basis):
            if sum(row[j] for row in coeffs) != (0 if mon else -1):
                raise ArithmeticError("candidate failed exact coefficient normalization")
        return scope | {"status": "RATIONAL_PROPOSAL", "potentials": [
            {"row": i, "terms": [[str(c), [list(power) for power in mon]]
                                  for c, mon in zip(row, self.basis, strict=True) if c]}
            for i, row in zip(self.rows, coeffs, strict=True) if any(row)]}

    def search_and_prove(self, seconds, *, steps_per_row=None):
        """Try synthesis, then independently certify eligible proposals for this workpiece."""
        if steps_per_row is not None and (type(steps_per_row) is not int or steps_per_row < 0):
            raise ValueError("proof step budget must be a nonnegative integer")
        result = self.search(seconds)
        if result["status"] != "RATIONAL_PROPOSAL":
            return result | {"proof_status": "NO_PROPOSAL"}
        if self.bounds:
            return result | {"proof_status": "REQUIRES_OPTICAL_COVER"}
        if not separation.clearance.authorized_clearance(self.times, self.pairs, self.epsilon,
                                                         self.clearance):
            return result | {"proof_status": "CLEARANCE_NOT_AUTHORIZED"}
        proposal = {"kind": separation.KIND, "clearance": str(self.clearance),
                    "rows": result["potentials"]}
        receipt = separation.prove_proposal(self.times, self.pairs, self.epsilon, proposal,
                                            steps_per_row=steps_per_row)
        if receipt is None:
            return result | {"proof_status": "ROW_PROOF_BUDGET_EXHAUSTED"}
        return receipt


def _rationalize(z3, coeffs, basis):
    if all(z3.is_rational_value(c) for row in coeffs for c in row):
        return [[c.as_fraction() for c in row] for row in coeffs]
    # p'_i=(k+1)p_i+1 has row margin one and still sums to -1. Round the
    # first k-1 rows, then enforce normalization exactly in the last. At
    # precision L the worst last-row change is (k-1)*sum |mon| * 10^(-L).
    k = len(coeffs)
    optics = row_oracle.optical_graph
    bounds = {key: cap.upper for group, cap in optics.cap_descriptors().items()
              for key in optics.CAP_GROUPS[group]}
    bounds.update(n1=2, n2=2, n3=2, bx=5, by=5, g=15, d=200)
    weight = sum(prod(bounds[name]**e for name, e in mon) for mon in basis)
    precision = 1
    while 10**precision <= 2 * max(k-1, 1) * weight:
        precision += 1
    rows = []
    for row in coeffs[:-1]:
        shifted = [z3.simplify((k+1)*c + int(not mon))
                   for c, mon in zip(row, basis, strict=True)]
        rows.append([c.as_fraction() if z3.is_rational_value(c)
                     else c.approx(precision).as_fraction() for c in shifted])
    rows.append([(0 if mon else -1) - sum(row[j] for row in rows)
                 for j, mon in enumerate(basis)])
    return rows


def build_problem(times, pairs, epsilon, *, degree=None, basis=None, clearance=0,
                  bounds=None, rows=None):
    """Query a rational record or selected original rows restricted to an optical box.

    bounds maps native optical names to inclusive rational (lower, upper)
    pairs. Unlisted coordinates retain their native prior. A proposal on a
    restricted box is eligible for that box's cover leaf.
    """
    times, pairs, epsilon = normalize(times, pairs, epsilon)
    clearance = master.exact(clearance)
    if clearance < 0:
        raise ValueError("clearance must be nonnegative")
    if basis is None:
        basis = degree_basis(0 if degree is None else degree)
    else:
        if degree is not None:
            raise ValueError("provide an optical degree or an explicit basis")
        basis = tuple(sorted({master._monomial(mon) for mon in basis}))
        if () not in basis:
            raise ValueError("basis must contain the constant monomial []")
    rows = tuple(range(len(times))) if rows is None else tuple(rows)
    if any(type(i) is not int or not 0 <= i < len(times) for i in rows) or len(set(rows)) != len(rows):
        raise ValueError("rows must be distinct observation ordinals in this workpiece")
    bounds = {} if bounds is None else bounds
    if not isinstance(bounds, Mapping) or any(k not in separation.OPTICS for k in bounds):
        raise ValueError("bounds must be a mapping on native optical coordinates")
    box = []
    for name, interval in sorted(bounds.items()):
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError("each optical bound needs an exact lower and upper endpoint")
        lo, hi = map(master.exact, interval)
        if lo > hi:
            raise ValueError("optical lower bound exceeds upper bound")
        box.append((name, (lo, hi)))
    return SynthesisProblem(times, pairs, epsilon, clearance, basis, tuple(sorted(rows)), tuple(box))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path)
    parser.add_argument("--epsilon", type=Fraction, help="inclusive coordinate error override")
    parser.add_argument("--clearance", type=Fraction, default=0, help="physical guard floor")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--degree", type=int, help="total optical degree, default 0")
    choices.add_argument("--basis", type=Path, help="JSON array of sparse monomials")
    parser.add_argument("--rows", type=int, nargs="+", help="selected original observation ordinals")
    parser.add_argument("--bounds", type=Path, help="JSON object of optical coordinate intervals")
    parser.add_argument("--smt2", type=Path, help="write the quantified NRA query")
    parser.add_argument("--search-seconds", type=float, help="try Z3 for the supplied duration")
    parser.add_argument("--prove", action="store_true", help="replay row proofs for a full-prior NO")
    parser.add_argument("--steps-per-row", type=int, help="optional proof-search iteration limit")
    parser.add_argument("--output", type=Path, help="write the search result or decision receipt as JSON")
    args = parser.parse_args()
    if args.smt2 is None and args.search_seconds is None:
        parser.error("supply --smt2 or --search-seconds")
    if (args.prove or args.output is not None) and args.search_seconds is None:
        parser.error("--prove and --output require --search-seconds")
    if args.steps_per_row is not None and (not args.prove or args.steps_per_row < 0):
        parser.error("--steps-per-row requires --prove and a nonnegative limit")
    if args.smt2 and args.output and args.smt2.resolve() == args.output.resolve():
        parser.error("the SMT-LIB query and JSON result require distinct output paths")
    args_basis = (json.loads(args.basis.read_text(encoding="utf-8-sig"))
                  if args.basis is not None else None)
    box = (json.loads(args.bounds.read_text(encoding="utf-8-sig"), parse_float=Fraction)
           if args.bounds is not None else None)
    problem = build_problem(*read_workpiece(args.record, args.epsilon), degree=args.degree,
                            basis=args_basis, clearance=args.clearance, bounds=box, rows=args.rows)
    if args.smt2 is not None:
        with args.smt2.open("w", encoding="ascii", newline="\n") as stream:
            problem.write_smt2(stream)
    if args.search_seconds is not None:
        result = (problem.search_and_prove(args.search_seconds, steps_per_row=args.steps_per_row)
                  if args.prove else problem.search(args.search_seconds))
        payload = json.dumps(result, indent=2, allow_nan=False)
        if args.output is None:
            print(payload)
        else:
            args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
