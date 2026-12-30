"""Nonoptical rational controls for shared-coordinate contractors and CID."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork as Network
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph


def exact_value(polynomial, values):
    value = F(0)
    for monomial, coefficient in polynomial.terms.items():
        term = coefficient
        for v in monomial:
            term *= values[v]
        value += term
    return value


def satisfies(value, relation):
    return {'eq': value == 0, 'ge': value >= 0, 'gt': value > 0, 'ne': value != 0}[relation]


def contains(box, values):
    return box is not None and all(lo <= x <= hi for (lo, hi), x in zip(box, values))


def main():
    checks = []
    def check(name, condition, **detail):
        if not condition:
            raise AssertionError(name)
        checks.append(dict(name=name, passed=True, **detail))

    # Eighteen shared coordinates, followed by two sample-local coordinates.
    graph = build_reduced_transfer_graph(2)
    names = graph.physical_names + ['sample_0_local', 'sample_1_local']
    h, u, v = P.variable(9), P.variable(18), P.variable(19)
    bounds = [(F(-5), F(5)) for _ in names]
    bounds[9] = (F(1), F(3))
    bounds[18] = bounds[19] = (F(0), F(1))
    together = [Constraint('sample_0:shared_index', h+u-2, 'eq'),
                Constraint('sample_1:shared_index', h+v-3, 'eq')]
    net = Network(names, together, shared_indices=range(18))
    contracted = net.contract(bounds, include_events=True)
    check('Multiple samples contract the same shared coordinate to two',
          contracted['status'] == 'unresolved' and contracted['box'][9] == (2, 2) and
          contracted['box'][18] == (0, 0) and contracted['box'][19] == (1, 1),
          shared_before=bounds[9], shared_after=contracted['box'][9])
    check('All eighteen shared coordinates remain present',
          contracted['shared_indices'] == tuple(range(18)) and len(contracted['box']) == 20)
    for c, expected in zip(together, ((1, 2), (2, 3))):
        alone = Network(names, [c], shared_indices=range(18)).contract(bounds)
        check('Each sample alone leaves a wider shared interval '+c.label, alone['box'][9] == expected)

    conflict = [Constraint('sample_0:shared_index', h+u-2, 'eq'),
                Constraint('sample_1:shared_index', h+v-4, 'eq')]
    incompatible = Network(names, conflict, shared_indices=range(18)).contract(bounds)
    check('Common hardware rejects incompatible sample intervals', incompatible['status'] == 'excluded')
    # Deliberately broken physical sharing admits an exact rational witness.
    separate_names = names + ['wrong_sample_1_hardware_copy']
    hcopy = P.variable(20)
    broken = Network(separate_names, [conflict[0], Constraint('sample_1:unshared_copy', hcopy+v-4, 'eq')],
                     shared_indices=range(18))
    broken_bounds = bounds + [(F(1), F(3))]
    broken_result = broken.contract(broken_bounds)
    witness = [F(0)]*21
    witness[9], witness[18], witness[19], witness[20] = 1, 1, 1, 3
    check('Independent per-sample hardware incorrectly admits a witness',
          broken_result['status'] == 'unresolved' and contains(broken_result['box'], witness) and
          all(exact_value(c.polynomial, witness) == 0 for c in
              [conflict[0], Constraint('copy', hcopy+v-4, 'eq')]))

    x, y = P.variable(0), P.variable(1)
    def small(poly, relation, box, **kwargs):
        return Network(['x', 'y'], [Constraint('control', poly, relation)], shared_indices=(0, 1)).contract(box, **kwargs)

    boundary = small(x*x-1, 'eq', [(0, 2), (0, 0)])
    check('Positive square branch retains its exact boundary root', boundary['box'] == ((F(1), F(1)), (F(0), F(0))))
    two_roots = small(x*x-1, 'eq', [(-2, 2), (0, 0)])
    check('Two square roots retained by their hull', contains(two_roots['box'], (-1, 0)) and
          contains(two_roots['box'], (1, 0)) and two_roots['box'][0] == (-1, 1))
    irrational = small(x*x-2, 'eq', [(0, 2), (0, 0)])
    lo, hi = irrational['box'][0]
    check('Irrational square root enclosed with exact endpoint inequalities', lo*lo <= 2 <= hi*hi and lo >= 0)
    check('Closed inequality retains equality boundary', small(x, 'ge', [(0, 0), (0, 0)])['status'] == 'unresolved')
    check('Strict guard rejects a zero-only box', small(x, 'gt', [(0, 0), (0, 0)])['status'] == 'excluded')
    strict = small(x, 'gt', [(-1, 1), (0, 0)])
    check('Unproved strict boundary is retained in the closed outer box', strict['status'] == 'unresolved' and strict['box'][0] == (0, 1))
    check('Nonzero guard rejects only identically zero range', small(x, 'ne', [(0, 0), (0, 0)])['status'] == 'excluded')
    check('Nonzero guard containing zero remains unresolved', small(x, 'ne', [(-1, 1), (0, 0)])['status'] == 'unresolved')
    zero = small(0*x+0*y, 'eq', [(-1, 1), (-1, 1)])
    check('Exact zero coefficients never cause division', zero['box'] == ((F(-1), F(1)), (F(-1), F(1))))
    product_zero = small(x*y, 'eq', [(-1, 1), (-1, 1)])
    check('Zero-containing divisor is skipped and compatible axes retained',
          product_zero['skipped_zero_containing_divisions'] > 0 and contains(product_zero['box'], (0, 1)) and
          contains(product_zero['box'], (-1, 0)))
    check('Zero product cannot equal one', small(x*y-1, 'eq', [(0, 0), (-1, 1)])['status'] == 'excluded')

    cid_net = Network(['x', 'y'], [Constraint('sample_a', x*y-1, 'eq'),
                                  Constraint('sample_b', x+y, 'eq')], shared_indices=(0, 1))
    wide = [(F(-1), F(1)), (F(-1), F(1))]
    base = cid_net.contract(wide)
    cid = cid_net.cid(wide, 0, slices=2)
    check('Unsplit propagation remains unresolved on a dependency obstruction', base['status'] == 'unresolved')
    check('Two shared-coordinate CID slices prove whole-cell exclusion', cid['status'] == 'excluded' and cid['surviving_slices'] == 0)
    cid_contract_net = Network(['x', 'y'], [Constraint('sample_a', x*y-1, 'eq'),
                                           Constraint('sample_b', x+y, 'ge')], shared_indices=(0, 1))
    cid_contracted = cid_contract_net.cid(wide, 0, slices=4)
    check('CID contracts both shared coordinates through all sample constraints',
          cid_contract_net.contract(wide)['box'] == tuple(wide) and
          cid_contracted['box'] == ((F(1), F(1)), (F(1), F(1))),
          shared_before=wide, shared_after=cid_contracted['box'])
    untouched = cid_net.contract(wide, max_steps=0)
    check('Zero resource budget preserves the input unresolved', untouched['status'] == 'unresolved' and
          untouched['termination'] == 'step_limit' and untouched['box'] == tuple(wide))
    limited = cid_net.cid(wide, 0, slices=4, max_total_steps=1)
    check('CID retains unprocessed or resource-limited slices', limited['status'] == 'unresolved' and
          limited['termination'] == 'resource_limit' and limited['box'] == tuple(wide) and limited['constraint_visits'] <= 1)
    bit_limited = small(x-F(1, 257), 'eq', [(-1, 1), (0, 0)], max_rational_bits=4)
    check('Rational bit limit preserves unresolved cells', bit_limited['status'] == 'unresolved' and
          bit_limited['termination'] == 'rational_bit_limit' and contains(bit_limited['box'], (F(1, 257), 0)))

    # Exhaustive exact witness-preservation controls. This is independent point
    # evaluation of scalar rational polynomials, never the optical forward map.
    monomials = [(), (0,), (1,), (0, 0), (0, 1), (1, 1)]
    grid = [F(i, 2) for i in range(-4, 5)]
    points = list(product(grid, repeat=2))
    runs, compatible_points = 0, 0
    for coefficients in product((-1, 0, 1), repeat=len(monomials)):
        polynomial = P(dict(zip(monomials, coefficients)))
        values = [exact_value(polynomial, point) for point in points]
        for relation in ('eq', 'ge', 'gt', 'ne'):
            result = small(polynomial, relation, [(-2, 2), (-2, 2)], max_steps=16, max_rational_bits=512)
            runs += 1
            if result['box'] is not None:
                assert all(-2 <= lo <= hi <= 2 for lo, hi in result['box'])
            for point, value in zip(points, values):
                if satisfies(value, relation):
                    assert contains(result['box'], point), (coefficients, relation, point, result)
                    compatible_points += 1
    check('Exhaustive scalar quadratic controls preserve every compatible grid point', True,
          polynomials=729, contractor_runs=runs, exact_compatible_points=compatible_points,
          points_per_polynomial=len(points))

    # Queue/CID composition on signed, asymmetric and singleton boxes, using
    # exact compatible grid points as independent retained-witness controls.
    systems = [
        [Constraint('a', x*y-1, 'eq'), Constraint('b', x+y, 'ge')],
        [Constraint('a', x*x+y*y-1, 'eq'), Constraint('b', x-y, 'gt')],
        [Constraint('a', x*y, 'eq'), Constraint('b', x+y, 'ne')],
        [Constraint('a', x*x-y, 'eq'), Constraint('b', y-x, 'ge')],
        [Constraint('a', x+y-1, 'eq'), Constraint('b', x-y, 'eq')],
    ]
    intervals = [(F(-2), F(-1)), (F(-1), F(0)), (F(0), F(0)),
                 (F(0), F(1)), (F(1), F(2)), (F(-2), F(2))]
    composition_runs, composition_witnesses = 0, 0
    for constraints in systems:
        network = Network(['x', 'y'], constraints, shared_indices=(0, 1))
        for box in product(intervals, repeat=2):
            surviving = [point for point in points if contains(box, point) and
                         all(satisfies(exact_value(c.polynomial, point), c.relation) for c in constraints)]
            results = [network.contract(box, max_steps=64),
                       network.cid(box, 0, slices=3, max_steps=64),
                       network.cid(box, 1, slices=3, max_steps=64, max_total_steps=1)]
            for result in results:
                composition_runs += 1
                for point in surviving:
                    assert contains(result['box'], point), (constraints, box, point, result)
                    composition_witnesses += 1
    check('Queued networks and CID preserve exact witnesses on asymmetric and singleton boxes', True,
          contractor_or_cid_runs=composition_runs, retained_witness_checks=composition_witnesses)

    # Build the actual graph adapter but do not evaluate a physical point or a
    # record. Zero work budget isolates graph-interface preservation from optics.
    actual = Network.from_graph(graph)
    adapter = actual.contract(graph.rational_bounds, max_steps=0)
    check('Actual reduced graph adapter retains all eighteen coordinates and every constraint',
          actual.shared_indices == tuple(range(18)) and len(actual.constraints) == len(graph.equalities)+len(graph.inequalities) and
          len(adapter['box']) == len(graph.variable_names) and adapter['status'] == 'unresolved',
          graph_variables=len(graph.variable_names), graph_constraints=len(actual.constraints),
          graph_interval_constraint_visits=adapter['constraint_visits'])

    sources = [ROOT/'risley_lattice/polynomial_contractors.py', ROOT/'risley_lattice/poly_dual.py',
               ROOT/'risley_lattice/validated_arithmetic.py', ROOT/'risley_lattice/algebraic_graph.py',
               ROOT/'risley_lattice/reduced_transfer_graph.py',
               ROOT/'paper/SHARED_POLYNOMIAL_CONTRACTORS_2026_09_27.md', Path(__file__)]
    report = dict(status='PASS', controls=checks, shared_contraction=contracted,
                  shared_exclusion=incompatible, cid_exclusion=cid, cid_contraction=cid_contracted,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  optical_records_evaluated=0, optical_forward_calls=0,
                  physical_recovery_claimed=False, native_priors_narrowed=False)
    path = ROOT/'experiments/results/universal_attack_2026_09_27/polynomial_contractor_control.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', controls=len(checks), scalar_runs=runs,
                         compatible_points_preserved=compatible_points, report=str(path))))


if __name__ == '__main__':
    main()
