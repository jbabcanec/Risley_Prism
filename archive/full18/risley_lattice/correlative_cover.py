"""Verified elimination-tree covers for polynomial constraint sparsity.

Pure graph construction: no optimization, optical values, or physical branch
decisions. The resulting bags satisfy running intersection. This does not
make a first-order moment relaxation exact or certify numerical SDP output.
"""
import heapq
from itertools import combinations


def build_cover(variable_count, supports, *, retained_core=(), max_bag_size=None):
    """Minimum-degree elimination, keeping a declared shared core until last."""
    if isinstance(variable_count, bool) or not isinstance(variable_count, int) or variable_count < 1:
        raise ValueError('Positive integer variable count required')
    core = tuple(sorted(set(retained_core)))
    supports = tuple(tuple(sorted(set(s))) for s in supports)
    if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < variable_count
           for s in supports+(core,) for i in s):
        raise ValueError('Support coordinate outside graph')
    adjacency = [set() for _ in range(variable_count)]
    for support in supports+(core,):
        for u, v in combinations(support, 2):
            adjacency[u].add(v); adjacency[v].add(u)
    original_edges = sum(map(len, adjacency))//2
    core_set = set(core)
    remaining = set(range(variable_count))
    heap = [(len(adjacency[v]), v) for v in remaining-core_set]
    heapq.heapify(heap)
    order, bags, fill_edges = [], [], 0
    core_phase = False
    while remaining:
        if not heap:
            if core_phase:
                raise ArithmeticError('Incomplete elimination queue')
            core_phase = True
            heap = [(len(adjacency[v]), v) for v in remaining]
            heapq.heapify(heap)
        degree, v = heapq.heappop(heap)
        if v not in remaining or degree != len(adjacency[v]):
            continue
        neighbors = adjacency[v].copy()
        bag = tuple(sorted(neighbors | {v}))
        if max_bag_size is not None and len(bag) > max_bag_size:
            raise ValueError('Elimination exceeds declared bag-size resource cap')
        bags.append(bag); order.append(v); remaining.remove(v)
        for u, w in combinations(neighbors, 2):
            if w not in adjacency[u]:
                adjacency[u].add(w); adjacency[w].add(u); fill_edges += 1
        for u in neighbors:
            adjacency[u].remove(v)
            if core_phase or u not in core_set:
                heapq.heappush(heap, (len(adjacency[u]), u))
        adjacency[v].clear()
    rank = {v: i for i, v in enumerate(order)}
    parents = []
    for i, bag in enumerate(bags):
        later = [rank[v] for v in bag if rank[v] > i]
        parents.append(min(later) if later else None)
    result = dict(variable_count=variable_count, order=order, bags=bags, parents=parents,
                  retained_core=core, original_edges=original_edges, fill_edges=fill_edges,
                  largest_bag=max(map(len, bags)), bag_count=len(bags))
    audit = verify_cover(variable_count, supports, result)
    if not audit['valid']:
        raise ArithmeticError('Independent decomposition audit failed: '+str(audit))
    result['audit'] = audit
    return result


def verify_cover(variable_count, supports, cover):
    """Check supports and running intersection without regenerating fill edges.

    In a parent forest, bags containing any one variable induce a connected
    subtree exactly when their internal edge count is their vertex count-1.
    This supplies a linear-in-bag-incidences check of running intersection.
    """
    try:
        bags = [set(b) for b in cover['bags']]
        parents = list(cover['parents'])
        if len(bags) != len(parents) or not bags:
            return dict(valid=False, reason='bag/parent count')
        if any(not b or any(isinstance(v, bool) or not isinstance(v, int)
                           or not 0 <= v < variable_count for v in b) for b in bags):
            return dict(valid=False, reason='invalid bag coordinate')
        if any(p is not None and (isinstance(p, bool) or not isinstance(p, int)
                                  or not i < p < len(bags)) for i, p in enumerate(parents)):
            return dict(valid=False, reason='parents must define an ordered forest')
        membership = [[] for _ in range(variable_count)]
        internal_edges = [0]*variable_count
        for i, bag in enumerate(bags):
            for v in bag:
                membership[v].append(i)
            if parents[i] is not None:
                for v in bag & bags[parents[i]]:
                    internal_edges[v] += 1
        if any(not ms or internal_edges[v] != len(ms)-1 for v, ms in enumerate(membership)):
            return dict(valid=False, reason='running intersection or variable coverage')
        for support in supports:
            s = set(support)
            if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < variable_count for v in s):
                return dict(valid=False, reason='invalid support')
            if s:
                pivot = min(s, key=lambda v: len(membership[v]))
                if not any(s <= bags[i] for i in membership[pivot]):
                    return dict(valid=False, reason='uncovered polynomial support')
        core = set(cover.get('retained_core', ()))
        if core and not any(core <= b for b in bags):
            return dict(valid=False, reason='shared core not covered')
        return dict(valid=True, running_intersection=True, all_polynomial_supports_covered=True,
                    all_coordinates_retained=True, checked_variable_count=variable_count,
                    checked_bag_count=len(bags), forest_components=sum(p is None for p in parents))
    except (KeyError, TypeError, IndexError):
        return dict(valid=False, reason='malformed cover')


def compress_cover(variable_count, supports, cover):
    """Contract only tree edges whose one endpoint bag contains the other.

    This preserves supports and running intersection. In a running-
    intersection tree every nonmaximal bag has a containing neighbor on
    the path to a containing bag, so contraction leaves maximal bags.
    """
    from collections import deque
    if not verify_cover(variable_count, supports, cover)['valid']:
        raise ValueError('Verified input cover required')
    bags = [set(b) for b in cover['bags']]
    neighbors = [set() for _ in bags]
    for i, p in enumerate(cover['parents']):
        if p is not None:
            neighbors[i].add(p); neighbors[p].add(i)
    active = set(range(len(bags)))
    queue = deque(range(len(bags)))
    contractions = 0
    while queue:
        i = queue.popleft()
        if i not in active:
            continue
        containers = [j for j in neighbors[i] if bags[i] <= bags[j]]
        if not containers:
            continue
        j = min(containers)
        active.remove(i); neighbors[j].remove(i)
        for k in neighbors[i]-{j}:
            neighbors[k].remove(i); neighbors[k].add(j); neighbors[j].add(k)
            queue.append(k)
        neighbors[i].clear(); queue.append(j); contractions += 1
    # Reindex each tree in postorder so parent indices strictly increase.
    seen, postorder, parent = set(), [], {}
    for root in sorted(active):
        if root in seen:
            continue
        stack = [(root, None, False)]
        while stack:
            i, p, done = stack.pop()
            if done:
                postorder.append(i); continue
            seen.add(i); parent[i] = p
            stack.append((i, p, True))
            for k in sorted(neighbors[i], reverse=True):
                if k != p:
                    stack.append((k, i, False))
    rank = {v: i for i, v in enumerate(postorder)}
    result = dict(variable_count=variable_count,
                  bags=[tuple(sorted(bags[i])) for i in postorder],
                  parents=[None if parent[i] is None else rank[parent[i]] for i in postorder],
                  retained_core=cover.get('retained_core', ()),
                  largest_bag=max(len(bags[i]) for i in active), bag_count=len(active),
                  source_bag_count=len(bags), subset_edge_contractions=contractions)
    result['audit'] = verify_cover(variable_count, supports, result)
    if not result['audit']['valid']:
        raise ArithmeticError('Compressed cover failed independent audit')
    return result
