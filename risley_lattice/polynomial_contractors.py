"""Sound rational box propagation for bounded quadratic polynomial graphs.

One global coordinate is used wherever a variable occurs. Every returned box
contains all compatible points of the input box; a nonempty box is unresolved,
never a feasibility or physical-existence certificate. No optical evaluator or
numerical optimizer is called. Strict guards keep their original semantics.
"""
from collections import deque
from dataclasses import dataclass
from fractions import Fraction as F

from .poly_dual import exact_rational
from .validated_arithmetic import DyadicContext


class _ArithmeticLimit(Exception):
    pass


class _Empty(Exception):
    def __init__(self, reason, detail):
        self.reason, self.detail = reason, detail


class _Ops:
    def __init__(self, bits):
        self.bits = bits

    def check(self, interval):
        if self.bits is not None and any(max(x.numerator.bit_length(), x.denominator.bit_length())
                                         > self.bits for x in interval):
            raise _ArithmeticLimit
        return interval

    def add(self, a, b):
        return self.check((a[0]+b[0], a[1]+b[1]))

    def neg(self, a):
        return (-a[1], -a[0])

    def mul(self, a, b):
        values = [x*y for x in a for y in b]
        return self.check((min(values), max(values)))

    def square(self, a):
        return self.check((F(0) if a[0] <= 0 <= a[1] else min(a[0]*a[0], a[1]*a[1]),
                           max(a[0]*a[0], a[1]*a[1])))

    def div(self, a, b):
        if b[0] <= 0 <= b[1]:
            return None
        return self.mul(a, self.check((1/b[1], 1/b[0])))


@dataclass(frozen=True)
class _Constraint:
    label: str
    relation: str
    terms: tuple
    support: tuple


def _intersection(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return None if lo > hi else (lo, hi)


class PolynomialContractorNetwork:
    """Dependency-queued term isolation, shared by every constraint/sample.

    ``constraints`` use the existing graph Constraint/Polynomial interface.
    ``shared_indices`` records physical coordinates; it never duplicates,
    fixes, removes, or gives them per-constraint values.
    """
    def __init__(self, variable_names, constraints, *, shared_indices=()):
        self.variable_names = tuple(variable_names)
        n = len(self.variable_names)
        if not n or any(not isinstance(v, str) for v in self.variable_names) or len(set(self.variable_names)) != n:
            raise ValueError('Distinct variable names required')
        self.shared_indices = tuple(shared_indices)
        if (len(set(self.shared_indices)) != len(self.shared_indices) or
                any(type(v) is not int or not 0 <= v < n for v in self.shared_indices)):
            raise ValueError('Invalid shared coordinates')
        compiled = []
        self.dependencies = [set() for _ in range(n)]
        for i, c in enumerate(constraints):
            if c.relation not in ('eq', 'ge', 'gt', 'ne'):
                raise ValueError('Supported relations are eq, ge, gt, ne')
            coalesced = {}
            for monomial, coefficient in c.polynomial.terms.items():
                if len(monomial) > 2 or any(type(v) is not int or not 0 <= v < n for v in monomial):
                    raise ValueError('Expected bounded quadratic polynomial coordinates')
                m, a = tuple(sorted(monomial)), exact_rational(coefficient)
                coalesced[m] = coalesced.get(m, F(0)) + a
            terms = tuple(sorted((m, a) for m, a in coalesced.items() if a))
            support = tuple(sorted({v for m, a in terms for v in m}))
            compiled.append(_Constraint(str(c.label), c.relation, terms, support))
            for v in support:
                self.dependencies[v].add(i)
        self.constraints = tuple(compiled)

    @classmethod
    def from_graph(cls, graph, extra_constraints=()):
        if len(graph.physical_names) != 18 or graph.physical_names != graph.variable_names[:18]:
            raise ValueError('Expected the full eighteen-coordinate graph interface')
        return cls(graph.variable_names, tuple(graph.equalities)+tuple(graph.inequalities)+tuple(extra_constraints),
                   shared_indices=range(18))

    def _box(self, bounds):
        pairs = [bounds[i] for i in range(len(self.variable_names))] if isinstance(bounds, dict) else list(bounds)
        if len(pairs) != len(self.variable_names):
            raise ValueError('One bound pair per graph coordinate required')
        box = [tuple(exact_rational(x) for x in pair) for pair in pairs]
        if any(len(pair) != 2 or pair[0] > pair[1] for pair in box):
            raise ValueError('Finite ordered bound pairs required')
        return box

    @staticmethod
    def _term(monomial, coefficient, box, ops):
        out = ops.check((coefficient, coefficient))
        if len(monomial) == 2 and monomial[0] == monomial[1]:
            return ops.mul(out, ops.square(box[monomial[0]]))
        for v in monomial:
            out = ops.mul(out, box[v])
        return out

    def _range(self, c, box, ops):
        out = (F(0), F(0))
        for m, a in c.terms:
            out = ops.add(out, self._term(m, a, box, ops))
        return out

    @staticmethod
    def _check_relation(c, enclosure):
        lo, hi = enclosure
        impossible = ((c.relation == 'eq' and not lo <= 0 <= hi) or
                      (c.relation == 'ge' and hi < 0) or
                      (c.relation == 'gt' and hi <= 0) or
                      (c.relation == 'ne' and lo == hi == 0))
        if impossible:
            raise _Empty('polynomial_range', dict(relation=c.relation, enclosure=enclosure))

    def contract(self, bounds, *, max_steps=10000, max_rational_bits=4096,
                 sqrt_bits=64, include_events=False):
        """Contract a whole box; termination never converts unknown to empty.

        ``max_steps`` limits constraint visits. The bit cap limits rational
        endpoints accepted by primitives, not an operating-system time bound.
        Zero-containing product divisors are skipped. Nonzero/strict guards
        are rejected only by exact whole-range sign/zero evidence.
        """
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError('Nonnegative integer step budget required')
        if max_rational_bits is not None and (type(max_rational_bits) is not int or max_rational_bits < 1):
            raise ValueError('Positive integer bit cap or None required')
        if type(sqrt_bits) is not int or sqrt_bits < 32:
            raise ValueError('At least 32 square-root fractional bits required')
        box = self._box(bounds)
        original = tuple(box)
        ops, roots = _Ops(max_rational_bits), DyadicContext(sqrt_bits)
        queue = deque(range(len(self.constraints)))
        queued = set(queue)
        visits, zero_divisions, changes, events = 0, 0, 0, []
        termination, excluded = 'fixed_point', None

        def update(v, candidate, ci, method):
            nonlocal changes
            clipped = _intersection(box[v], ops.check(candidate))
            if clipped is None:
                raise _Empty('empty_coordinate_intersection', dict(variable=v, current=box[v], candidate=candidate))
            if clipped != box[v]:
                if include_events:
                    events.append(dict(constraint=ci, variable=v, before=box[v], after=clipped, method=method))
                box[v] = clipped
                changes += 1
                for dependency in sorted(self.dependencies[v]):
                    if dependency not in queued:
                        queue.append(dependency); queued.add(dependency)

        ci = None
        try:
            for pair in box:
                ops.check(pair)
            while queue:
                if visits >= max_steps:
                    termination = 'step_limit'; break
                ci = queue.popleft(); queued.remove(ci); visits += 1
                c = self.constraints[ci]
                self._check_relation(c, self._range(c, box, ops))
                if c.relation == 'ne':
                    continue
                for j, (monomial, coefficient) in enumerate(c.terms):
                    if not monomial:
                        continue
                    other = (F(0), F(0))
                    for k, (m, a) in enumerate(c.terms):
                        if k != j:
                            other = ops.add(other, self._term(m, a, box, ops))
                    current = self._term(monomial, coefficient, box, ops)
                    # Strict positivity is relaxed only for this pruning step;
                    # its exact strict range test remains active in the queue.
                    target = (-other[1], -other[0]) if c.relation == 'eq' else (-other[1], current[1])
                    target = _intersection(current, target)
                    if target is None:
                        raise _Empty('empty_term_intersection', dict(term=monomial, current=current, other=other))
                    target = ops.div(target, (coefficient, coefficient))
                    assert target is not None  # Exact zero coefficients were discarded.
                    if len(monomial) == 1:
                        update(monomial[0], target, ci, 'linear_term')
                    elif monomial[0] == monomial[1]:
                        v = monomial[0]
                        positive = _intersection(target, (F(0), max(F(0), target[1])))
                        if positive is None:
                            raise _Empty('negative_square', dict(variable=v, target=target))
                        root_interval = roots.interval(*positive).sqrt()
                        lo, hi = root_interval.lower, root_interval.upper
                        pieces = [part for branch in ((-hi, -lo), (lo, hi))
                                  if (part := _intersection(box[v], branch)) is not None]
                        if not pieces:
                            raise _Empty('empty_square_preimage', dict(variable=v, target=target))
                        update(v, (min(p[0] for p in pieces), max(p[1] for p in pieces)), ci, 'square_preimage_hull')
                    else:
                        i, jvar = monomial
                        for v, denominator in ((i, jvar), (jvar, i)):
                            candidate = ops.div(target, box[denominator])
                            if candidate is None:
                                zero_divisions += 1
                            else:
                                update(v, candidate, ci, 'product_division')
                self._check_relation(c, self._range(c, box, ops))
        except _ArithmeticLimit:
            termination = 'rational_bit_limit'
        except _Empty as error:
            termination = 'proved_exclusion'
            excluded = dict(constraint=ci, label=None if ci is None else self.constraints[ci].label,
                            reason=error.reason, detail=error.detail)

        changed = [i for i, pair in enumerate(box) if pair != original[i]]
        # A finite nonempty box is always unresolved, including at a fixed point.
        result = dict(status='excluded' if excluded else 'unresolved', termination=termination,
                      box=None if excluded else tuple(box), compatible_points_preserved=True,
                      physical_existence_claimed=False, constraint_visits=visits,
                      bound_updates=changes, changed_indices=changed,
                      changed_shared_indices=[i for i in changed if i in self.shared_indices],
                      skipped_zero_containing_divisions=zero_divisions,
                      pending_constraint_count=len(queue), exclusion=excluded,
                      retained_coordinate_count=len(box), shared_indices=self.shared_indices)
        if include_events:
            result['events'] = events
        return result

    def cid(self, bounds, coordinate, *, slices=2, max_steps=10000,
            max_total_steps=50000, max_rational_bits=4096, sqrt_bits=64):
        """Constructive disjunction: full network per slice, then survivor hull.

        Closed slices cover their parent including common boundaries. Unknown
        or resource-limited branches are retained. A global step budget that
        runs out preserves each unprocessed slice unchanged.
        """
        if type(coordinate) is not int or coordinate not in self.shared_indices:
            raise ValueError('CID coordinate must be a declared shared coordinate')
        if type(slices) is not int or slices < 1:
            raise ValueError('Positive integer slice count required')
        if type(max_total_steps) is not int or max_total_steps < 0:
            raise ValueError('Nonnegative total constraint-visit budget required')
        box = self._box(bounds)
        lo, hi = box[coordinate]
        cuts = [lo+(hi-lo)*F(i, slices) for i in range(slices+1)]
        survivors, branches, used = [], [], 0
        for i in range(slices):
            child = list(box); child[coordinate] = (cuts[i], cuts[i+1])
            result = self.contract(child, max_steps=min(max_steps, max(0, max_total_steps-used)),
                                   max_rational_bits=max_rational_bits, sqrt_bits=sqrt_bits)
            used += result['constraint_visits']
            branches.append(result)
            if result['status'] != 'excluded':
                survivors.append(result['box'])
        hull = None if not survivors else tuple((min(b[j][0] for b in survivors),
                                                 max(b[j][1] for b in survivors)) for j in range(len(box)))
        limited = any(b['termination'] in ('step_limit', 'rational_bit_limit') for b in branches)
        return dict(status='excluded' if hull is None else 'unresolved', box=hull,
                    termination='proved_exclusion' if hull is None else ('resource_limit' if limited else 'survivor_hull'),
                    compatible_points_preserved=True, physical_existence_claimed=False,
                    coordinate=coordinate, slices=slices, surviving_slices=len(survivors),
                    constraint_visits=used, branches=branches,
                    changed_indices=[] if hull is None else [j for j in range(len(box)) if hull[j] != box[j]],
                    retained_coordinate_count=len(box), shared_indices=self.shared_indices)
