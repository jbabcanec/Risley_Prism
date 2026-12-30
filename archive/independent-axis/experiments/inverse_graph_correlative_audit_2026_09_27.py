"""Independent saved-cover audit: graph traversal and exact monomial supports.

No observations, optical evaluation, SDP, or recovery experiment is performed.
The target verifier's edge-count test is not used for this independent audit.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.correlative_cover import build_cover, compress_cover, verify_cover
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph


def independent_audit(n, supports, cover, require_maximal=False):
    """Use union-find, variable-induced BFS, and membership intersections."""
    bags = [frozenset(b) for b in cover['bags']]
    parents = cover['parents']
    assert bags and len(bags) == len(parents)
    assert all(b and all(type(v) is int and 0 <= v < n for v in b) for b in bags)
    edges = [set() for _ in bags]
    representatives = list(range(len(bags)))

    def find(i):
        while representatives[i] != i:
            representatives[i] = representatives[representatives[i]]
            i = representatives[i]
        return i

    for i, p in enumerate(parents):
        if p is None:
            continue
        assert type(p) is int and 0 <= p < len(bags) and p != i
        ri, rp = find(i), find(p)
        assert ri != rp, 'Cycle or duplicate edge'
        representatives[ri] = rp
        edges[i].add(p)
        edges[p].add(i)
    membership = [set() for _ in range(n)]
    for i, bag in enumerate(bags):
        for v in bag:
            membership[v].add(i)
    for containing in membership:
        assert containing, 'Missing variable'
        reached = {next(iter(containing))}
        pending = list(reached)
        while pending:
            i = pending.pop()
            for j in edges[i] & containing - reached:
                reached.add(j)
                pending.append(j)
        assert reached == containing, 'Disconnected variable-induced subtree'
    for support in supports:
        if support:
            assert set.intersection(*(membership[v] for v in support)), 'Uncovered support'
    core = cover.get('retained_core', ())
    if core:
        assert set.intersection(*(membership[v] for v in core)), 'Uncovered retained core'
    if require_maximal:
        for i, bag in enumerate(bags):
            containers = set.intersection(*(membership[v] for v in bag))
            assert containers == {i}, 'Nonmaximal or duplicate bag'
    return dict(variables=n, bags=len(bags), supports=len(supports),
                forest_components=len({find(i) for i in range(len(bags))}),
                largest_bag=max(map(len, bags)),
                incidence_count=sum(map(len, bags)),
                supports_covered=True, running_intersection_by_bfs=True,
                maximal_bags_checked=require_maximal)


def main():
    evidence_dir = ROOT/'experiments/results/universal_attack_2026_09_27'
    sources = [ROOT/'risley_lattice/correlative_cover.py',
               ROOT/'risley_lattice/reduced_transfer_graph.py',
               ROOT/'risley_lattice/algebraic_graph.py', Path(__file__)]
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    control_report = json.loads((evidence_dir/'correlative_cover_control.json').read_text())
    controls = []
    # All labelled simple graphs on five variables, with and without a core.
    pairs = tuple(combinations(range(5), 2))
    for mask in range(1 << len(pairs)):
        supports = [p for bit, p in enumerate(pairs) if mask & (1 << bit)]
        for core in ((), (0, 1, 2)):
            cover = build_cover(5, supports, retained_core=core)
            independent_audit(5, supports, cover)
            independent_audit(5, supports, compress_cover(5, supports, cover), True)
    controls.append(dict(name='All 1024 labelled five-variable simple graphs, two core choices',
                         builds=2048, compressed_covers=2048, passed=True))
    # These three edge bags have no running-intersection tree. Try every
    # labelled spanning tree and every root, without imposing ordered parents.
    bad_bags = [(0, 1), (1, 2), (0, 2)]
    rejected = 0
    for tree_edges in combinations(tuple(combinations(range(3), 2)), 2):
        adjacency = [set() for _ in range(3)]
        for i, j in tree_edges:
            adjacency[i].add(j); adjacency[j].add(i)
        for root in range(3):
            parents, todo = [None]*3, [(root, None)]
            while todo:
                i, p = todo.pop()
                parents[i] = p
                todo.extend((j, i) for j in adjacency[i] if j != p)
            bad = dict(bags=bad_bags, parents=parents)
            try:
                independent_audit(3, bad_bags, bad)
            except AssertionError:
                rejected += 1
    assert rejected == 9
    assert not verify_cover(3, bad_bags, dict(bags=bad_bags, parents=[1, 2, None]))['valid']
    controls.append(dict(name='Every rooted tree on triangle edge bags rejected', count=rejected, passed=True))

    results = []
    for reported in control_report['results']:
        samples = reported['samples']
        path = evidence_dir/f'correlative_cover_{samples}.json'
        payload = path.read_bytes()
        saved_hash = hashlib.sha256(payload).hexdigest()
        assert saved_hash == reported['cover_sha256']
        saved = json.loads(payload)
        graph = build_reduced_transfer_graph(samples)
        constraints = graph.equalities + graph.inequalities
        supports = []
        assert len(saved['constraint_supports']) == len(constraints)
        assert saved['variable_names'] == graph.variable_names
        assert graph.physical_names == graph.variable_names[:18]
        for c, record in zip(constraints, saved['constraint_supports']):
            # Derive supports directly from exact nonzero monomials rather
            # than using Polynomial.support, used by the original control.
            assert all(type(a) is Fraction and a != 0 for a in c.polynomial.terms.values())
            support = sorted({v for monomial, coefficient in c.polynomial.terms.items()
                              if coefficient for v in monomial})
            assert record == dict(label=c.label, relation=c.relation, support=support)
            supports.append(support)
        n = len(graph.variable_names)
        cover = saved['cover']
        assert cover['retained_core'] == list(range(18))
        result = independent_audit(n, supports, cover, True)
        assert set(graph.rational_bounds) == set(range(n))
        assert all(type(lo) is Fraction and type(hi) is Fraction and lo < hi
                   for lo, hi in graph.rational_bounds.values())
        assert len(saved['local_balls']) == len(cover['bags'])
        for bag, ball in zip(cover['bags'], saved['local_balls']):
            assert ball == dict(coordinates=bag, squared_radius=len(bag))
        # Each normalized coordinate z=(2x-hi-lo)/(hi-lo) satisfies |z|<=1;
        # thus |bag|-sum(z^2)>=0 is redundant and supported on that bag.
        result.update(samples=samples, exact_bound_normalization_possible=True,
                      local_ball_descriptors_valid=True,
                      largest_order2_moment_size=comb(result['largest_bag']+2, 2),
                      summed_order2_psd_entries=sum(comb(len(b)+2, 2)**2 for b in cover['bags']),
                      cover_sha256=saved_hash)
        for field in ('largest_bag', 'largest_order2_moment_size', 'summed_order2_psd_entries'):
            assert result[field] == reported[field]
        assert result['variables'] == reported['graph_variables']
        assert result['supports'] == reported['polynomial_constraints']
        assert result['bags'] == reported['bag_count']
        results.append(result)
    assert source_hashes == {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    report = dict(status='PASS', independent_method='union-find forest plus induced-subtree BFS',
                  source_sha256=source_hashes, results=results, controls=controls,
                  optical_records_evaluated=0, numerical_forward_calls=0,
                  sparse_SOS_hierarchy_implemented=False, local_balls_are_descriptors_only=True,
                  finite_order_exactness_or_practical_global_inversion_claimed=False)
    output = ROOT/'experiments/results/constructive_turbo_2026_09_27/inverse_graph_correlative_audit.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
