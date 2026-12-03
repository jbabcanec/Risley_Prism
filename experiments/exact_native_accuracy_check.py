"""Exact algebraic controls for native tolerances; no optical evaluations."""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from math import comb
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/decision_2026_09_16'


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'risley_lattice'/f'{name}.py')
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module); return module


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    output = FOLDER/'native_accuracy_check.json'
    if output.exists():
        raise FileExistsError('Preserve completed exact controls')
    accuracy = load('exact_native_accuracy'); prior_module = load('exact_prior')
    start = time.monotonic(); checks = []
    for angle in (F(1, 4), F(1, 6), F(1, 10), F(7, 20)):
        root = accuracy.tangent_isolator(angle)
        lower, upper = root['isolating_interval']; q = angle.denominator
        polynomial = tuple(0 if j % 2 == 0 else (-1)**((j-1)//2)*comb(q, j) for j in range(q+1))
        assert prior_module.sturm_root_count(polynomial, lower, upper) == 1
        assert upper-lower < F(3, q)
        if angle == F(1, 4): assert lower < 1 < upper
        if angle == F(1, 6): assert 3*lower*lower < 1 < 3*upper*upper
        checks.append(dict(angle=[angle.numerator, angle.denominator], exact_sturm_roots_in_interval=1,
                           terms=root['taylor_terms'], spacing_condition=True))
    tiny = accuracy.tangent_constant('tiny', F(1, 180000000))
    assert tiny['auxiliary_variables'] <= 4*180000000 .bit_length()
    assert tiny['arithmetic_degree_at_most'] == 2
    assert tiny['descriptor']['exponent'] == 180000000
    assert tiny['descriptor']['isolating_interval'][0] > 0
    prior = prior_module.export_prior()
    left = {row['transformed_name']: 'left_'+row['transformed_name'] for row in prior['coordinates']}
    right = {row['transformed_name']: 'right_'+row['transformed_name'] for row in prior['coordinates']}
    widths = [F(*row['native_interval'][1])-F(*row['native_interval'][0]) for row in prior['coordinates']]
    loose = accuracy.accuracy_relation(prior, [value+1 for value in widths], left, right)
    assert loose['expression'] == 'true' and not loose['declarations']
    closed = accuracy.accuracy_relation(prior, widths, left, right, strict=False)
    strict = accuracy.accuracy_relation(prior, widths, left, right, strict=True)
    assert closed['expression'] == 'true' and strict['expression'] != 'true'
    typical = accuracy.accuracy_relation(prior, [F(1, 1000000)]*18, left, right)
    assert len(typical['coordinates']) == 18
    assert len(typical['constants']) == 3
    for row in typical['coordinates']:
        assert row['comparison'].startswith('(< ')
    rejected = 0
    for thunk in [lambda: accuracy.tangent_isolator(F(0)),
                  lambda: accuracy.tangent_isolator(F(1, 2)),
                  lambda: accuracy.tangent_isolator(0.25),
                  lambda: accuracy.tangent_constant('bad name', F(1, 4)),
                  lambda: accuracy.accuracy_relation(prior, [F(1)]*17, left, right),
                  lambda: accuracy.accuracy_relation(prior, [F(0)]*18, left, right),
                  lambda: accuracy.accuracy_relation(prior, [0.1]*18, left, right)]:
        try: thunk()
        except (ValueError, TypeError): rejected += 1
        else: raise AssertionError('Invalid exact input accepted')
    sources = ['risley_lattice/exact_native_accuracy.py', 'risley_lattice/exact_prior.py',
               'experiments/exact_native_accuracy_check.py']
    report = dict(passed=True, seconds=time.monotonic()-start, root_isolation_checks=checks,
                  tiny_angle_exponent=180000000, tiny_angle_auxiliary_variables=tiny['auxiliary_variables'],
                  all18_coordinate_comparisons=True, strict_vs_closed_full_width_handled=True,
                  rejected_invalid_inputs=rejected,
                  source_hashes={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0,
                  symbolic_optical_records_solved=0,
                  scope='Exact isolating intervals, small independent Sturm counts, and algebraic interface controls; no full inverse decision')
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
