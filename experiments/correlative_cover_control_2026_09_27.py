"""Audit sparse-SOS prerequisites on symbolic optical graphs, no observations."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations
import hashlib
import json
from math import comb
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.correlative_cover import build_cover, verify_cover, compress_cover
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph


def main():
    controls = []

    def check(name, okay):
        controls.append(dict(name=name, passed=bool(okay)))
        if not okay:
            raise AssertionError(name)

    rng = random.Random(2718)
    for n in range(1, 15):
        supports = [tuple(sorted(rng.sample(range(n), rng.randint(1, min(n, 5))))) for _ in range(30)]
        cover = build_cover(n, supports, retained_core=range(min(3, n)))
        check('independent forest connectivity '+str(n), verify_cover(n, supports, cover)['valid'])
        compressed = compress_cover(n, supports, cover)
        check('maximal bags after contraction '+str(n), not any(set(a) <= set(b)
              for i, a in enumerate(compressed['bags']) for j, b in enumerate(compressed['bags']) if i != j))
    bad = dict(bags=[(0, 1), (1, 2), (0, 2)], parents=[1, 2, None])
    check('pairwise triangle bags rejected', not verify_cover(3, [(0, 1), (1, 2), (0, 2)], bad)['valid'])
    good = build_cover(3, [(0, 1), (1, 2)])
    broken = deepcopy(good); broken['parents'] = [None]*3
    check('broken separator links rejected', not verify_cover(3, [(0, 1), (1, 2)], broken)['valid'])
    check('missing support rejected', not verify_cover(3, [(0, 2)], good)['valid'])

    out = ROOT/'experiments/results/universal_attack_2026_09_27'
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for samples in (1, 10, 200):
        started = time.perf_counter()
        graph = build_reduced_transfer_graph(samples)
        constraints = graph.equalities+graph.inequalities
        supports = [c.polynomial.support for c in constraints]
        n = len(graph.variable_names)
        cover = build_cover(n, supports, retained_core=range(18), max_bag_size=120)
        original_count = cover['bag_count']
        fill_edges = cover['fill_edges']
        cover = compress_cover(n, supports, cover)
        check('full18 retained '+str(samples), graph.physical_names == graph.variable_names[:18])
        check('all graph coordinates bounded '+str(samples), set(graph.rational_bounds) == set(range(n)))
        check('all exact bounds ordered '+str(samples), all(lo <= hi for lo, hi in graph.rational_bounds.values()))
        # These are redundant after z_i=(x_i-center_i)/radius_i lies in [-1,1].
        # Sum z_i^2 <= bag cardinality gives one Archimedean ball per bag.
        balls = [dict(coordinates=bag, squared_radius=len(bag)) for bag in cover['bags']]
        check('redundant local balls well formed '+str(samples), all(b['squared_radius'] == len(b['coordinates']) for b in balls))
        largest = cover['largest_bag']
        structural = dict(samples=samples, physical_unknowns=18, graph_variables=n,
                          polynomial_constraints=len(constraints), largest_bag=largest,
                          largest_order1_moment_size=largest+1,
                          largest_order2_moment_size=comb(largest+2, 2),
                          largest_order3_moment_size=comb(largest+3, 3),
                          bag_count=cover['bag_count'], uncompressed_bag_count=original_count,
                          fill_edges=fill_edges,
                          summed_order2_psd_entries=sum(comb(len(b)+2, 2)**2 for b in cover['bags']),
                          seconds=time.perf_counter()-started, audit=cover['audit'],
                          closed_outer_graph_only=True, optical_records_evaluated=0,
                          optimization_calls=0, recovery_claimed=False)
        evidence = out/f'correlative_cover_{samples}.json'
        evidence.write_text(json.dumps(dict(cover=cover, local_balls=balls,
            variable_names=graph.variable_names,
            constraint_supports=[dict(label=c.label, relation=c.relation, support=c.polynomial.support)
                                 for c in constraints]), indent=2)+'\n', encoding='utf-8')
        structural['cover_sha256'] = hashlib.sha256(evidence.read_bytes()).hexdigest()
        results.append(structural)
        print(json.dumps(structural))
    sources = [ROOT/'risley_lattice/correlative_cover.py', ROOT/'risley_lattice/reduced_transfer_graph.py',
               ROOT/'risley_lattice/algebraic_graph.py', Path(__file__)]
    report = dict(status='PASS', results=results, controls=controls,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  hierarchy_implemented=False, low_order_exactness_claimed=False,
                  global_optical_exclusion_obtained=False, optical_records_evaluated=0)
    (out/'correlative_cover_control.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
