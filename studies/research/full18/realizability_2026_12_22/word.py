"""Place distinct exposures on an ordered partition of the allowed times.

Rows are numbered 0,...,n-1. An Atom("point", {0,2}) permits either listed
row at one instant. An Atom("open", {1,2}) permits any number of distinct
instants in a nonempty open interval. The caller supplies atoms in time order
with disjoint domains and constant membership masks. No clocks or optics are
inferred here.

solve(atoms, n, ordered=True) returns Allocation (one atom index per row) or
a Prefix obstruction (maximal prefix lengths after successive atoms, starting
with zero). With ordered=False any temporal order is allowed and a failure
returns Hall (a deficient row set and all its neighboring point indices).
verify(atoms, n, result, ordered=True) checks this evidence without searching
for a matching. rational_times(atoms, bounds, allocation, ordered=True)
realizes an allocation from rational (left, right) pairs, equal for points.
Use integers or fractions.Fraction for endpoints. Results are in row order,
including when the chronology is free.

Example:
    >>> a = [Atom("point", {0}), Atom("open", {0, 1, 2})]
    >>> w = solve(a, 3)
    >>> assert verify(a, 3, w)
    >>> assert rational_times(a, [(0, 0), (0, 3)], w) == (0, 1, 2)
"""

from collections import deque
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Atom:
    kind: str
    allowed: frozenset[int]

    def __post_init__(self):
        if self.kind not in ("point", "open"):
            raise ValueError("kind must be 'point' or 'open'")
        object.__setattr__(self, "allowed", frozenset(self.allowed))
        if any(type(r) is not int or r < 0 for r in self.allowed):
            raise ValueError("row IDs must be nonnegative integers")


@dataclass(frozen=True)
class Allocation:
    by_row: tuple[int, ...]


@dataclass(frozen=True)
class Prefix:
    lengths: tuple[int, ...]


@dataclass(frozen=True)
class Hall:
    rows: tuple[int, ...]
    neighbors: tuple[int, ...]


def _word(atoms, n):
    word = tuple(atoms)
    if type(n) is not int or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if any(not isinstance(a, Atom) or any(r >= n for r in a.allowed)
           for a in word):
        raise ValueError("expected atoms with row IDs below n")
    return word


def solve(atoms, n, *, ordered=True) -> Allocation | Prefix | Hall:
    """Assign the rows to increasing times, or return checkable evidence."""
    word = _word(atoms, n)
    if not ordered:
        return _unordered(word, n)

    assignment = []
    lengths = [0]
    for j, atom in enumerate(word):
        # Starting from a shorter prefix cannot pass the first missing row
        # of this run. At a singleton it can gain at most one row.
        while len(assignment) in atom.allowed:
            assignment.append(j)
            if atom.kind == "point":
                break
        lengths.append(len(assignment))
    if len(assignment) < n:
        return Prefix(tuple(lengths))
    return Allocation(tuple(assignment))


def _unordered(word, n):
    # Open intervals cannot compete for capacity. Reserve a point only for
    # rows with no open option. The remaining bipartite graph has unit slots.
    assigned = [-1] * n
    points = [[] for _ in range(n)]
    for j, atom in enumerate(word):
        for r in atom.allowed:
            if atom.kind == "point":
                points[r].append(j)
            elif assigned[r] == -1:
                assigned[r] = j

    owner = {}
    for root in range(n):
        if assigned[root] != -1:
            continue
        queue = deque([root])
        reached = {root}
        parent = {}
        free = None
        while queue and free is None:
            r = queue.popleft()
            for j in points[r]:
                if j in parent:
                    continue
                parent[j] = r
                if j not in owner:
                    free = j
                    break
                other = owner[j]
                if other not in reached:
                    reached.add(other)
                    queue.append(other)
        if free is None:
            # All neighbors are occupied by distinct reached rows, except
            # that the root is unmatched. The deficit is exactly one.
            return Hall(tuple(sorted(reached)), tuple(sorted(parent)))
        while free != -1:
            r = parent[free]
            owner[free] = r
            assigned[r], free = free, assigned[r]
    return Allocation(tuple(assigned))


def _indices(xs, upper):
    return (isinstance(xs, tuple) and
            all(type(x) is int and 0 <= x < upper for x in xs))


def verify(atoms, n, result, *, ordered=True) -> bool:
    """Reject invalid evidence. Malformed input words raise ValueError."""
    word = _word(atoms, n)
    if isinstance(result, Allocation):
        ids = result.by_row
        if not _indices(ids, len(word)) or len(ids) != n:
            return False
        used = set()
        for r, j in enumerate(ids):
            if r not in word[j].allowed or (ordered and r and j < ids[r - 1]):
                return False
            if word[j].kind == "point":
                if j in used:
                    return False
                used.add(j)
        return True
    if ordered and isinstance(result, Prefix):
        p = result.lengths
        if (not _indices(p, n + 1) or len(p) != len(word) + 1 or
                p[0] != 0 or p[-1] >= n):
            return False
        for j, atom in enumerate(word):
            lo, hi = p[j], p[j + 1]
            if hi < lo or any(r not in atom.allowed for r in range(lo, hi)):
                return False
            if atom.kind == "point" and hi - lo > 1:
                return False
            if (hi == lo or atom.kind == "open") and hi in atom.allowed:
                return False
        return True
    if not ordered and isinstance(result, Hall):
        if (not _indices(result.rows, n) or
                not _indices(result.neighbors, len(word))):
            return False
        rows = set(result.rows)
        actual = tuple(j for j, a in enumerate(word) if not rows.isdisjoint(a.allowed))
        return (len(rows) == len(result.rows) and len(actual) < len(rows) and
                result.neighbors == actual and
                all(word[j].kind == "point" for j in actual))
    return False


def rational_times(atoms, bounds, allocation, *, ordered=True) -> tuple[Fraction, ...]:
    """Construct distinct rational times by subdividing each occupied interval."""
    word = tuple(atoms)
    bounds = tuple(bounds)
    if len(bounds) != len(word) or not isinstance(allocation, Allocation):
        raise ValueError("expected one bound per atom and an allocation")
    n = len(allocation.by_row)
    if not verify(word, n, allocation, ordered=ordered):
        raise ValueError("invalid allocation")
    groups = [[] for _ in word]
    for r, j in enumerate(allocation.by_row):
        groups[j].append(r)
    times = [Fraction(0)] * n
    for j, (a, (left, right)) in enumerate(zip(word, bounds)):
        if any(type(x) not in (int, Fraction) for x in (left, right)):
            raise ValueError("endpoints must be integers or Fractions")
        left, right = Fraction(left), Fraction(right)
        if left > right or (left == right) != (a.kind == "point"):
            raise ValueError("invalid point or interval")
        if j and (left < prev or (left == prev and a.kind == word[j-1].kind == "point")):
            raise ValueError("atoms must be disjoint and in time order")
        prev = right
        for i, r in enumerate(groups[j], start=1):
            times[r] = left + (right - left) * i / (len(groups[j]) + 1)
    return tuple(times)
