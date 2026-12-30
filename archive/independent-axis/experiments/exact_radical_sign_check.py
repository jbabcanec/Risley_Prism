"""Exact rational controls for the exported radical-sign circuit format.

This script loads only exact_optical_predicate.py by file path. It never calls
optical_relation, imports a forward model, reads archive records, or solves an
inverse problem. All reference values use declared rational square roots.
"""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'risley_lattice' / 'exact_optical_predicate.py'
OUTPUT = ROOT / 'experiments' / 'results' / 'algebraic_2026_09_16' / 'exact_radical_sign_check.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fraction(pair):
    if (not isinstance(pair, list) or len(pair) != 2
            or any(type(v) is not int for v in pair) or pair[1] <= 0):
        raise AssertionError('Malformed exact Fraction coefficient')
    return F(pair[0], pair[1])


def sign(value):
    return int(value > 0) - int(value < 0)


def evaluate(exported, assignment):
    """Independent interpreter of JSON output, using exact Fractions only."""
    arithmetic = {}
    for key, data in sorted(exported['arithmetic'].items(), key=lambda item: int(item[0])):
        index = int(key)
        if data[0] == 'const':
            value = fraction(data[1])
        elif data[0] == 'var':
            value = F(assignment[data[1]])
        elif data[0] == 'sum':
            value = fraction(data[1])
            for child, coefficient in data[2]:
                assert child < index and child in arithmetic
                value += fraction(coefficient) * arithmetic[child]
        elif data[0] == 'product':
            value = fraction(data[1])
            for child, exponent in data[2]:
                assert child < index and child in arithmetic
                assert type(exponent) is int and exponent >= 0
                value *= arithmetic[child] ** exponent
        else:
            raise AssertionError('Output contains a root or unsupported arithmetic operation')
        arithmetic[index] = value
    signs = {}
    for key, data in sorted(exported['signs'].items(), key=lambda item: int(item[0])):
        index = int(key)
        kind = data[0]
        if kind == 'constant':
            value = data[1]
        elif kind == 'polynomial':
            value = sign(arithmetic[data[1]])
        elif kind == 'nonzero':
            assert data[1] < index
            value = int(signs[data[1]] != 0)
        elif kind == 'product':
            value = data[1]
            for child in data[2]:
                assert child < index
                value *= signs[child]
        elif kind == 'quadratic_sign':
            assert all(child < index for child in data[1:])
            a, b, c = (signs[child] for child in data[1:])
            table = {(-1, -1): -1, (-1, 0): -1, (-1, 1): -c,
                     (0, -1): -1, (0, 0): 0, (0, 1): 1,
                     (1, -1): c, (1, 0): 1, (1, 1): 1}
            value = table[a, b]
        else:
            raise AssertionError('Unlowered sign operation')
        assert type(value) is int and value in (-1, 0, 1)
        signs[index] = value
    predicates = {name: (signs[node], signs[node] in allowed)
                  for name, node, allowed in exported['conjunction']}
    return predicates


def compile_family(module, name, build):
    circuit = module.Circuit(max_nodes=500000, seconds=45)
    probes = build(circuit)
    domain = [('domain/' + root_name, radicand, (1,))
              for root_name, _, radicand in circuit.roots]
    guards = domain + [('probe/' + key, expression, (-1, 0, 1))
                       for key, expression in probes.items()]
    exported = module.SignCompiler(circuit).export(guards)
    encoded = json.dumps(exported, default=module.exact_json, sort_keys=True)
    exported = json.loads(encoded)
    assert exported['field_divisions'] == 0
    assert exported['quantified_internal_variables'] == 0
    assert exported['stats']['all_polynomial_leaves_root_free'] is True
    assert all(data[0] in ('const', 'var', 'sum', 'product')
               for data in exported['arithmetic'].values())
    return exported, dict(name=name, stats=exported['stats'],
                         serialized_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                         serialized_bytes=len(encoded.encode()),
                         assignments=0, valid_assignments=0, invalid_assignments=0,
                         exact_sign_comparisons=0, comparisons_gt_ge_eq_lt_le=0,
                         signs_seen={str(s): 0 for s in (-1, 0, 1)})


def check(exported, report, values, expected, valid=True):
    observed = evaluate(exported, values)
    domain = all(ok for name, (_, ok) in observed.items() if name.startswith('domain/'))
    assert domain == valid, (report['name'], values, 'domain', domain, valid)
    report['assignments'] += 1
    report['valid_assignments' if valid else 'invalid_assignments'] += 1
    operators = {'gt': (1,), 'ge': (0, 1), 'eq': (0,), 'lt': (-1,), 'le': (-1, 0)}
    for name, pair in observed.items():
        if not name.startswith('probe/'):
            continue
        key = name.removeprefix('probe/')
        actual = pair[0]
        expected_sign = sign(expected[key]) if valid else None
        if valid:
            assert actual == expected_sign, (report['name'], values, key, actual, expected_sign)
            report['exact_sign_comparisons'] += 1
            report['signs_seen'][str(actual)] += 1
        for allowed in operators.values():
            actual_predicate = domain and actual in allowed
            reference_predicate = valid and expected_sign in allowed
            assert actual_predicate == reference_predicate
            report['comparisons_gt_ge_eq_lt_le'] += 1


def one_root(c):
    a, b, rad = (c.var(name) for name in ('A', 'B', 'R'))
    r = c.root(rad, 'r')
    plus = c.add(a, c.mul(b, r))
    minus = c.sub(a, c.mul(b, r))
    return {'linear': plus, 'conjugate_product': c.mul(plus, minus),
            'even_odd_product': c.mul(c.power(plus, 4), c.power(minus, 3)),
            'fraction_coefficients': c.add(c.mul(c.const(F(-2, 3)), a),
                                           c.mul(c.const(F(5, 7)), b, r)),
            'cancelled_root': c.sub(r, r)}


def perfect_square(c):
    x = c.var('x')
    r = c.root(c.sq(x), 'absolute_x')
    return {'x_minus_abs': c.sub(x, r), 'x_plus_abs': c.add(x, r),
            'radicand_cancellation': c.sub(c.sq(r), c.sq(x))}


def dependent(c):
    t, x, b = (c.var(name) for name in ('T', 'x', 'B'))
    first = c.root(t, 'first')
    second = c.root(c.add(c.one, c.mul(c.const(2), first)), 'second')
    absolute = c.root(c.sq(c.sub(first, x)), 'absolute_difference')
    copy = c.root(t, 'dependent_copy')
    return {'nested_linear': c.add(c.sub(first, c.const(4)), c.mul(b, second)),
            'absolute_difference': c.sub(absolute, c.sub(first, x)),
            'dependent_zero': c.sub(first, copy),
            'dependent_square': c.sq(c.sub(first, copy)),
            'negative_nested': c.neg(c.add(first, second))}


def norm_zero(c):
    r = c.root(c.const(4), 'two')
    positive = c.add(c.const(2), r)
    zero = c.sub(c.const(2), r)
    return {'same_sign_norm_zero': positive, 'opposite_sign_norm_zero': zero,
            'negative_norm_zero': c.neg(positive),
            'zero_times_root': c.mul(zero, r)}


def main():
    start = time.monotonic()
    source_before = digest(SOURCE)
    spec = importlib.util.spec_from_file_location('_exact_radical_module_under_test', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    families = []
    exported, report = compile_family(module, 'one_root_all_coefficient_signs', one_root)
    coefficients = tuple(map(F, (-3, -1, 0, 1, 3))) + (F(-1, 2), F(1, 2))
    for root_value in (F(1, 2), F(1), F(2), F(3)):
        for a in coefficients:
            for b in coefficients:
                p, q = a + b * root_value, a - b * root_value
                check(exported, report, {'A': a, 'B': b, 'R': root_value**2},
                      {'linear': p, 'conjugate_product': p*q,
                       'even_odd_product': p**4*q**3,
                       'fraction_coefficients': -F(2, 3)*a + F(5, 7)*b*root_value,
                       'cancelled_root': F(0)})
    for radicand in (F(0), F(-1), F(-4)):
        for a, b in ((F(0), F(1)), (F(2), F(0)), (F(-2), F(-1))):
            check(exported, report, {'A': a, 'B': b, 'R': radicand}, {}, valid=False)
    families.append(report)

    exported, report = compile_family(module, 'perfect_square_is_absolute_value', perfect_square)
    for x in (F(-3), F(-1, 2), F(1, 2), F(3)):
        check(exported, report, {'x': x},
              {'x_minus_abs': x-abs(x), 'x_plus_abs': x+abs(x),
               'radicand_cancellation': F(0)})
    check(exported, report, {'x': F(0)}, {}, valid=False)
    families.append(report)

    exported, report = compile_family(module, 'dependent_positive_root_tower', dependent)
    for second_value in (F(2), F(3), F(4)):
        first_value = (second_value**2 - 1)/2
        for offset in (F(-2), F(-1, 2), F(1, 2), F(2)):
            x = first_value + offset
            for b in (F(-2), F(0), F(2)):
                difference = first_value-x
                check(exported, report, {'T': first_value**2, 'x': x, 'B': b},
                      {'nested_linear': first_value-4+b*second_value,
                       'absolute_difference': abs(difference)-difference,
                       'dependent_zero': F(0), 'dependent_square': F(0),
                       'negative_nested': -first_value-second_value})
        check(exported, report, {'T': first_value**2, 'x': first_value, 'B': F(0)},
              {}, valid=False)
    for invalid_first in (F(0), F(-1)):
        check(exported, report, {'T': invalid_first, 'x': F(2), 'B': F(0)}, {}, valid=False)
    families.append(report)

    exported, report = compile_family(module, 'zero_conjugate_norm_without_division', norm_zero)
    check(exported, report, {}, {'same_sign_norm_zero': F(4), 'opposite_sign_norm_zero': F(0),
                                'negative_norm_zero': F(-4), 'zero_times_root': F(0)})
    families.append(report)

    source_after = digest(SOURCE)
    assert source_before == source_after, 'Compiler source changed during controls'
    assert time.monotonic()-start < 45, 'Control runtime exceeded declared limit'
    assert all(sum(f['signs_seen'].values()) == f['exact_sign_comparisons'] for f in families)
    result = dict(status='passed', scope='Exact rational algebra controls only; no optical calls or inverse runs',
                  seconds=time.monotonic()-start, compiler_sha256=source_before,
                  checker_sha256=digest(Path(__file__)), source_unchanged=True,
                  coefficient_serialization='Fraction numerator/positive-denominator pairs, JSON roundtrip',
                  domain_contract='Every declared radicand strictly positive; caller-supplied guards preserved',
                  reference_values='Declared exact rational roots and hand rational expressions; no floating evaluation',
                  all_exported_polynomial_nodes_root_free=True, field_divisions=0,
                  families=families,
                  totals={key: sum(f[key] for f in families) for key in
                          ('assignments', 'valid_assignments', 'invalid_assignments',
                           'exact_sign_comparisons', 'comparisons_gt_ge_eq_lt_le')},
                  limitations=['Finite controls do not constitute a formal proof of the compiler.',
                               'The optical recurrence and full predicate were not constructed or tested.'])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'seconds': result['seconds'],
                      'totals': result['totals'], 'report': str(OUTPUT)}))


if __name__ == '__main__':
    main()
