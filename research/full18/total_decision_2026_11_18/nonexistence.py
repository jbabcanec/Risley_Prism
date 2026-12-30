"""Exact rational certificates that a finite conjunction of real polynomial atoms is empty.

The graph supplies variables and atoms (relation, polynomial) as in optical_graph.
verify_no checks proofs independently of no_search_steps and of any external solver.
"""

from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import isqrt


ONE = {(): Q(1)}
TARGET = {(): Q(-1)}
DIRECT = "signed-identity-v1"
NULL = "real-nullstellensatz-v1"


def _add_scaled(dest, source, factor):
    if factor:
        for m, c in source.items():
            value = dest.get(m, 0) + c * factor
            if value:
                dest[m] = value
            else:
                dest.pop(m, None)


def _product(a, b):
    result = {}
    for u, c in a.items():
        for v, d in b.items():
            powers = dict(u)
            for name, k in v:
                powers[name] = powers.get(name, 0) + k
            m = tuple(sorted(powers.items()))
            _add_scaled(result, {m: c*d}, 1)
    return result


def _encode(poly):
    return [[str(c), [[name, k] for name, k in m]] for m, c in sorted(poly.items()) if c]


def _rational(value):
    if type(value) not in (int, str):
        raise ValueError("proof coefficients must be exact integers or rational strings")
    return Q(value)


def _decode(items, names):
    if type(items) is not list:
        raise ValueError("polynomial must be a list of terms")
    result = {}
    for c, factors in items:
        if type(factors) is not list:
            raise ValueError("monomial must be a list of powers")
        m = tuple((name, k) for name, k in factors)
        if any(type(name) is not str or name not in names or type(k) is not int or k <= 0
               for name, k in m):
            raise ValueError("invalid power")
        if tuple(sorted(m)) != m or len(dict(m)) != len(m):
            raise ValueError("powers must have strictly increasing names")
        _add_scaled(result, {m: _rational(c)}, 1)
    return result


def _slacks(graph):
    used = set(graph.variables)
    stem = "@no:"
    while any(name.startswith(stem) for name in used):
        stem += ":"
    return {i: stem+str(i) for i, (op, _) in enumerate(graph.atoms) if op in ("ge", "gt")}


def _equation(graph, slacks, i):
    op, p = graph.atoms[i]
    if op == "eq":
        return p
    s2 = {((slacks[i], 2),): 1}
    if op == "ge":
        f = dict(p)
        _add_scaled(f, s2, -1)
        return f
    if op == "gt":
        f = _product(p, s2)
        _add_scaled(f, ONE, -1)
        return f
    raise ValueError("unknown relation")


def verify_no(graph, proof):
    """Replay against the *supplied* graph; return True only for an exact contradiction.

    DIRECT permits scalar multiples of input atoms and arbitrary weighted squares.
    NULL permits polynomial multiples of the canonical equations with fresh slacks.
    All square weights are positive rationals. No sign determination at numeric samples.
    """
    try:
        kind = proof["kind"]
        if kind not in (DIRECT, NULL) or set(proof) != {"kind", "multipliers", "squares"}:
            return False
        names = set(graph.variables)
        slacks = _slacks(graph) if kind == NULL else {}
        names.update(slacks.values())
        value = {}
        strict = False
        if type(proof["multipliers"]) is not list or type(proof["squares"]) is not list:
            return False
        for i, weight in proof["multipliers"]:
            if type(i) is not int or not 0 <= i < len(graph.atoms):
                return False
            op, p = graph.atoms[i]
            if kind == DIRECT:
                c = _rational(weight)
                if op not in ("eq", "ge", "gt") or (op != "eq" and c < 0):
                    return False
                strict |= op == "gt" and c > 0
                _add_scaled(value, p, c)
            else:
                c = _decode(weight, names)
                _add_scaled(value, _product(c, _equation(graph, slacks, i)), 1)
        for weight, encoded in proof["squares"]:
            c = _rational(weight)
            if c <= 0:
                return False
            p = _decode(encoded, names)
            _add_scaled(value, _product(p, p), c)
        if kind == NULL:
            return value == TARGET
        constant = value.pop((), 0)
        return not value and (constant < 0 or (constant == 0 and strict))
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, OverflowError):
        return False


def _direct_steps(graph):
    # For each univariate or multivariate polynomial shape, retain the tightest
    # constant on each side. Removing positive factors preserves strictness.
    sides = {}
    for i, (op, p) in enumerate(graph.atoms):
        terms = sorted((m, c) for m, c in p.items() if m and c)
        strict = op == "gt"
        for sign in ((1, -1) if op == "eq" else (1,)):
            constant = sign*p.get((), 0)
            if constant < 0 or (constant == 0 and strict):
                if all(sign*c < 0 and all(k % 2 == 0 for _, k in m) for m, c in terms):
                    squares = []
                    for m, c in terms:
                        root = tuple((var, k//2) for var, k in m)
                        squares.append([str(-sign*c), _encode({root: 1})])
                    yield {"kind": DIRECT, "multipliers": [[i, str(sign)]], "squares": squares}
                    return
            if terms:
                lead = Q(terms[0][1])
                shape = tuple((m, Q(c)/lead) for m, c in terms)
                direction = 1 if sign*lead > 0 else -1
                c = Q(constant)/abs(lead)
                coefficient = Q(sign)/abs(lead)
                opposite = sides.get((shape, -direction))
                if opposite is not None:
                    oc, os, oi, om = opposite
                    if c+oc < 0 or (c+oc == 0 and (strict or os)):
                        yield {"kind": DIRECT, "multipliers": [[i, str(coefficient)], [oi, str(om)]],
                               "squares": []}
                        return
                key = shape, direction
                old = sides.get(key)
                if old is None or (c, not strict) < (old[0], not old[1]):
                    sides[key] = c, strict, i, coefficient
        yield None


def _unpair(n):
    diagonal = (isqrt(8*n+1)-1)//2
    offset = n-diagonal*(diagonal+1)//2
    return diagonal-offset, offset


def _digits(n):
    # Bijection N <-> finite lists of naturals. Tail decreases at each step.
    while n:
        head, n = _unpair(n-1)
        yield head


def _monomial(n, variables):
    powers = {}
    for j in _digits(n):
        if j >= len(variables):
            return None
        name = variables[j]
        powers[name] = powers.get(name, 0)+1
    return tuple(sorted(powers.items()))


def _square_base(n, variables):
    poly = {}
    for term in _digits(n):
        signed, index = _unpair(term)
        m = _monomial(index, variables)
        if m is None:
            return {}
        coeff = signed//2+1 if signed % 2 == 0 else -(signed//2+1)
        _add_scaled(poly, {m: coeff}, 1)
    return poly


def _column(index, variables, equations):
    code, kind = divmod(index, 2)
    if kind == 0:
        i, mon = _unpair(code)
        if i < len(equations):
            m = _monomial(mon, variables)
            if m is not None:
                return ("ideal", i, {m: 1}, _product({m: 1}, equations[i]))
    else:
        b = _square_base(code, variables)
        if b:
            return ("square", None, b, _product(b, b))
    return None


def _reduce(value, combination, basis):
    while value:
        pivot = min(value)
        row = basis.get(pivot)
        if row is None:
            break
        factor = -value[pivot]
        _add_scaled(value, row[0], factor)
        _add_scaled(combination, row[1], factor)


def _from_columns(columns):
    # A nonnegative cone needs only independent generators at a feasible target.
    # Ideal columns have unrestricted weights. Track exact coefficients during reduction.
    basis = {}
    for j, (_, _, _, column) in enumerate(columns):
        value, comb = dict(column), {j: Q(1)}
        _reduce(value, comb, basis)
        if not value:
            return None
        pivot = min(value)
        divisor = Q(value[pivot])
        basis[pivot] = ({m: c/divisor for m, c in value.items()},
                        {k: c/divisor for k, c in comb.items()})
    value, comb = dict(TARGET), {}
    _reduce(value, comb, basis)
    if value:
        return None
    multiples, squares = {}, []
    for j, negative_weight in sorted(comb.items()):
        weight = -negative_weight
        kind, i, p, _ = columns[j]
        if kind == "square":
            if weight < 0:
                return None
            if weight:
                squares.append([str(weight), _encode(p)])
        else:
            _add_scaled(multiples.setdefault(i, {}), p, weight)
    return {"kind": NULL, "multipliers": [[i, _encode(p)] for i, p in sorted(multiples.items()) if p],
            "squares": squares}


def _normal_form(poly, basis):
    value, comb, residual = dict(poly), {}, {}
    while value:
        _reduce(value, comb, basis)
        if value:
            pivot = min(value)
            residual[pivot] = value.pop(pivot)
    return residual, comb


def _small_degree_steps(variables, equations):
    # Exact finite-dimensional ideal membership, optionally with one free
    # monomial square. This cheap prepass can find nonclosed boundary refutations.
    if len(variables) > 5 or len(equations) > 8:
        return
    basis, multipliers, roots = {}, [], []
    for degree in range(5):
        for factors in combinations_with_replacement(variables, degree):
            mon = {}
            for name in factors:
                mon[name] = mon.get(name, 0)+1
            p = {tuple(sorted(mon.items())): 1}
            roots.append(p)
            for i, f in enumerate(equations):
                value, comb = _product(p, f), {len(multipliers): Q(1)}
                _reduce(value, comb, basis)
                if value:
                    multipliers.append((i, p))
                    pivot = min(value)
                    divisor = Q(value[pivot])
                    basis[pivot] = ({m: c/divisor for m, c in value.items()},
                                    {k: c/divisor for k, c in comb.items()})
                yield None
        residual, correction = _normal_form(TARGET, basis)
        for root in roots:
            weight = Q(0)
            combination = {j: -v for j, v in correction.items()}
            if residual:
                square, square_comb = _normal_form(_product(root, root), basis)
                pivot = min(residual)
                if pivot not in square:
                    yield None
                    continue
                weight = Q(residual[pivot])/square[pivot]
                if weight <= 0 or square.keys() != residual.keys() or any(
                    residual[m] != weight*c for m, c in square.items()
                ):
                    yield None
                    continue
                _add_scaled(combination, square_comb, weight)
            grouped = {}
            for j, c in combination.items():
                i, p = multipliers[j]
                _add_scaled(grouped.setdefault(i, {}), p, c)
            yield {"kind": NULL, "multipliers": [[i, _encode(p)] for i, p in sorted(grouped.items()) if p],
                   "squares": [[str(weight), _encode(root)]] if weight else []}
            return


def no_search_steps(graph):
    """Yield None for each finite search slice, or a checked proof and then stop.

    No cutoff and no wait for a degree to become refutable. The exhaustive tier
    recursively enumerates finite independent sets of ideal and square columns.
    Intended as a computability reference; bit-mask enumeration grows exponentially.
    """
    for proof in _direct_steps(graph):
        if proof is not None and verify_no(graph, proof):
            yield proof
            return
        yield None
    slacks = _slacks(graph)
    variables = tuple(graph.variables) + tuple(slacks.values())
    equations = []
    for i in range(len(graph.atoms)):
        equations.append(_equation(graph, slacks, i))
        yield None
    for proof in _small_degree_steps(variables, equations):
        if proof is not None and verify_no(graph, proof):
            yield proof
            return
        yield None
    columns = []
    mask = 1
    while True:
        width = mask.bit_length()
        if width > len(columns):
            columns.append(_column(width-1, variables, equations))
        selected = []
        bits = mask
        while bits:
            low = bits & -bits
            column = columns[low.bit_length()-1]
            if column is None:
                break
            selected.append(column)
            bits ^= low
        else:
            proof = _from_columns(selected)
            if proof is not None and verify_no(graph, proof):
                yield proof
                return
        yield None
        mask += 1
