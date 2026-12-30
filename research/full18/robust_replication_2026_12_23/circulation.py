"""Exact test for one proposed edge support in the programmable phase graph.

Each edge is (source_tuple, signed_step_tuple). The endpoint is implicit
modulo 5*M. All listed edges must be used, and the vertices of the support
are precisely their endpoints. Parallel edges retain separate indices.

The unknown duration is E/M integral time units, with E steps. On coordinate
i, each step lasts 1/M and the required mean is h[i] turns per unit time.
This module checks only the graph. It makes no assertion about optics.
"""
from collections import defaultdict
from fractions import Fraction
from math import gcd, lcm


def _graph(M, h, edges):
    if type(M) is not int or M <= 0:
        raise ValueError("M must be a positive integer")
    h = tuple(h)
    if not h or any(type(v) is not int for v in h):
        raise ValueError("h must be a nonempty integer vector")
    graph = []
    for source, step in edges:
        u, d = tuple(source), tuple(step)
        if len(u) != len(h) or len(d) != len(h):
            raise ValueError("edge dimension differs from h")
        if any(type(v) is not int or not 0 <= v < 5*M for v in u):
            raise ValueError("source must be a canonical grid vertex")
        if any(type(v) is not int or abs(v-5*k) > abs(k) for v, k in zip(d, h)):
            raise ValueError("step outside the signed speed interval")
        graph.append((u, tuple((x+y) % (5*M) for x, y in zip(u, d)), d))
    return h, graph


def _connected(graph):
    if not graph:
        return False
    neighbors = defaultdict(set)
    for u, v, _ in graph:
        neighbors[u].add(v)
        neighbors[v].add(u)
    todo = [graph[0][0]]
    seen = set(todo)
    while todo:
        fresh = neighbors[todo.pop()] - seen
        todo.extend(fresh)
        seen.update(fresh)
    return len(seen) == len(neighbors)


def _positive_kernel(rows, n):
    """Solve A*x=0, x>0 by rational phase I simplex with Bland's rule.

    By homogeneity take x=1+y, y>=0. Flip rows to make the right sides
    nonnegative, then add a basic artificial variable per row. Minimize
    their sum. The tableau stores all columns, including the basic ones.
    """
    A, rhs, basic = [], [], []
    for row in rows:
        b = -sum(row.values())
        sign = -1 if b < 0 else 1
        a = {j: Fraction(sign*v) for j, v in row.items() if v}
        if not a:
            continue
        basic.append(n + len(A))
        a[basic[-1]] = Fraction(1)
        A.append(a)
        rhs.append(Fraction(abs(b)))

    while any(j >= n and b for j, b in zip(basic, rhs)):
        # Negative reduced cost means this column can decrease the objective.
        reduced = {n+i: Fraction(1) for i in range(len(A))}
        for j, row in zip(basic, A):
            if j >= n:
                for k, val in row.items():
                    reduced[k] = reduced.get(k, 0) - val
        enter = min((k for k, val in reduced.items() if val < 0), default=None)
        if enter is None:
            return None
        # A decreasing ray cannot be unbounded as the objective is >= 0.
        _, _, r = min((rhs[i]/row[enter], basic[i], i)
                      for i, row in enumerate(A) if row.get(enter, 0) > 0)
        pivot = A[r][enter]
        A[r] = {k: val/pivot for k, val in A[r].items()}
        rhs[r] /= pivot
        basic[r] = enter
        for i, row in enumerate(A):
            if i == r or enter not in row:
                continue
            factor = row[enter]
            rhs[i] -= factor*rhs[r]
            for k, val in A[r].items():
                updated = row.get(k, 0) - factor*val
                if updated:
                    row[k] = updated
                else:
                    row.pop(k, None)

    x = [Fraction(1)]*n
    for j, b in zip(basic, rhs):
        if j < n:
            x[j] += b
    return x


def solve(M, h, edges):
    """Return positive integer multiplicities in input order, or None.

    A malformed grid, mean or label raises ValueError. A valid support
    with no qualifying circuit returns None. No bound on duration is used.
    """
    h, graph = _graph(M, h, edges)
    if not _connected(graph):
        return None
    flow = defaultdict(dict)
    mean = [{} for _ in h]
    for j, (u, v, d) in enumerate(graph):
        if u != v:
            flow[u][j], flow[v][j] = 1, -1
        for a, k, row in zip(d, h, mean):
            if a != 5*k:
                row[j] = a-5*k
    x = _positive_kernel([*flow.values(), *mean], len(graph))
    if x is None:
        return None
    scale = lcm(*(v.denominator for v in x))
    counts = tuple(int(scale*v) for v in x)
    # For nonprimitive h closure alone need not imply integral duration.
    repeat = M // gcd(M, sum(counts))
    return tuple(repeat*c for c in counts)


def _balanced(M, h, graph, counts):
    if len(counts) != len(graph) or any(type(c) is not int or c <= 0 for c in counts):
        return False
    E = sum(counts)
    if E == 0 or E % M or not _connected(graph):
        return False
    flow = defaultdict(int)
    totals = [0]*len(h)
    for (u, v, d), c in zip(graph, counts):
        flow[u] += c
        flow[v] -= c
        for i, step in enumerate(d):
            totals[i] += c*step
    return not any(flow.values()) and totals == [5*E*k for k in h]


def verify_counts(M, h, edges, counts):
    """Check the integer circulation without running the solver."""
    try:
        h, graph = _graph(M, h, edges)
        return _balanced(M, h, graph, tuple(counts))
    except (ValueError, TypeError):
        return False


def walk(M, h, edges, counts):
    """Expand a valid circulation to a tuple of edge indices in O(E) space."""
    h, graph = _graph(M, h, edges)
    left = list(counts)
    if not _balanced(M, h, graph, left):
        raise ValueError("invalid circulation")
    outgoing = defaultdict(list)
    for j, (u, _, _) in enumerate(graph):
        outgoing[u].append(j)
    stack, reverse = [(graph[0][0], None)], []
    while stack:
        u, incoming = stack[-1]
        if outgoing[u]:
            j = outgoing[u][-1]
            left[j] -= 1
            if left[j] == 0:
                outgoing[u].pop()
            stack.append((graph[j][1], j))
        else:
            stack.pop()
            if incoming is not None:
                reverse.append(incoming)
    return tuple(reversed(reverse))


def verify_walk(M, h, edges, order, counts=None):
    """Replay the labelled circuit, checking coverage, mean and duration."""
    try:
        h, graph = _graph(M, h, edges)
        first = current = None
        used, lift = [0]*len(graph), [0]*len(h)
        for j in order:
            if type(j) is not int or not 0 <= j < len(graph):
                return False
            u, v, d = graph[j]
            if first is None:
                first = current = u
            if current != u:
                return False
            current = v
            used[j] += 1
            for i, a in enumerate(d):
                lift[i] += a
        if counts is not None:
            counts = tuple(counts)
            if any(type(c) is not int for c in counts) or tuple(used) != counts:
                return False
        E = sum(used)
        return (E > 0 and E % M == 0 and all(used) and first == current
                and lift == [5*E*k for k in h])
    except (ValueError, TypeError):
        return False
