"""Small exact symbolic controls for rotor and denominator substitution.

No optical template is loaded/evaluated, no model is imported, and no archived
case is read. Rotor controls are free-polynomial identities; substitution
controls use synthetic rational polynomial circuits and exact Fractions.
"""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from math import comb
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'risley_lattice/exact_rotor_binding.py'
FOLDER = ROOT/'experiments/results/universal_symbolic_2026_09_16'
START = time.monotonic()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(poly):
    return {key: value for key, value in poly.items() if value}


def add(left, right, scale=F(1)):
    result = dict(left)
    for key, value in right.items():
        result[key] = result.get(key, F(0)) + scale*value
    return clean(result)


def multiply(left, right):
    assert time.monotonic()-START < 35, 'Exact control deadline'
    result = {}
    for a, u in left.items():
        for b, v in right.items():
            key = tuple(x+y for x, y in zip(a, b))
            result[key] = result.get(key, F(0))+u*v
    return clean(result)


def power(poly, exponent):
    result = {(0, 0, 0): F(1)}
    while exponent:
        if exponent & 1:
            result = multiply(result, poly)
        exponent >>= 1
        if exponent:
            poly = multiply(poly, poly)
    return result


def expand_rotor(nodes):
    """Expand only the small synthetic rotor DAG over free variables a,p,h."""
    result = {}
    variables = {'a': (1, 0, 0), 'p': (0, 1, 0), 'h': (0, 0, 1)}
    for index, data in enumerate(nodes):
        if data[0] == 'const':
            value = clean({(0, 0, 0): data[1]})
        elif data[0] == 'var':
            value = {variables[data[1]]: F(1)}
        elif data[0] == 'sum':
            value = clean({(0, 0, 0): data[1]})
            for child, coefficient in data[2]:
                assert child < index
                value = add(value, result[child], coefficient)
        elif data[0] == 'product':
            value = clean({(0, 0, 0): data[1]})
            for child, exponent in data[2]:
                assert child < index
                value = multiply(value, power(result[child], exponent))
        else:
            raise AssertionError('Non-polynomial rotor operation')
        result[index] = value
    return result


def expected_rotor(k):
    """Independent binomial formula, not the implementation's power circuit."""
    real = {(0, 0, j): F((-1)**(j//2)*comb(2*k, j)) for j in range(0, 2*k+1, 2)}
    imag = {(0, 0, j): F((-1)**((j-1)//2)*comb(2*k, j)) for j in range(1, 2*k+1, 2)}
    phase_real = {(0, 0, 0): F(1), (0, 2, 0): F(-1)}
    phase_imag = {(0, 1, 0): F(2)}
    amplitude = {(1, 0, 0): F(1)}
    numerator_u = multiply(amplitude, add(multiply(phase_real, real), multiply(phase_imag, imag), F(-1)))
    numerator_w = multiply(amplitude, add(multiply(phase_real, imag), multiply(phase_imag, real)))
    denominator = multiply({(0, 0, 0): F(1), (0, 2, 0): F(1)},
                           {(0, 0, 2*j): F(comb(k, j)) for j in range(k+1)})
    return numerator_u, numerator_w, denominator


def decode(value):
    return F(*value) if isinstance(value, list) else F(value)


def evaluate(nodes, values):
    evaluated = {}
    ordered = sorted(nodes.items(), key=lambda item: int(item[0])) if isinstance(nodes, dict) else enumerate(nodes)
    for index, data in ordered:
        index = int(index)
        if data[0] == 'const':
            value = decode(data[1])
        elif data[0] == 'var':
            value = values[data[1]]
        elif data[0] == 'sum':
            value = decode(data[1])
            for child, coefficient in data[2]:
                value += decode(coefficient)*evaluated[child]
        elif data[0] == 'product':
            value = decode(data[1])
            for child, exponent in data[2]:
                value *= evaluated[child]**exponent
        else:
            raise AssertionError('Unexpected arithmetic operation')
        evaluated[index] = value
    return evaluated


def rejected(call):
    try:
        call()
    except (ValueError, TypeError):
        return True
    raise AssertionError('Invalid input was accepted')


def main():
    before = digest(SOURCE)
    spec = importlib.util.spec_from_file_location('_rotor_binding_under_test', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rotor_reports = []
    for k in (0, 1, 2, 7):
        c = module.PolynomialDAG(max_nodes=10000, seconds=35)
        a, p, h = (c.var(name) for name in ('a', 'p', 'h'))
        u, w, den = module.rotor(c, a, p, h, k)
        polynomials = expand_rotor(c.nodes)
        reference = expected_rotor(k)
        assert (polynomials[u], polynomials[w], polynomials[den]) == reference
        norm = add(multiply(polynomials[u], polynomials[u]), multiply(polynomials[w], polynomials[w]))
        norm = add(norm, multiply({(2, 0, 0): F(1)}, multiply(polynomials[den], polynomials[den])), F(-1))
        assert norm == {}
        assert all(sum(monomial) <= 2*k+3 for node in (u, w) for monomial in polynomials[node])
        assert all(sum(monomial) <= 2*k+2 for monomial in polynomials[den])
        assert all(value > 0 for value in polynomials[den].values())
        assert all(all(exponent % 2 == 0 for exponent in monomial) for monomial in polynomials[den])
        assert polynomials[den][(0, 0, 0)] == 1
        if k == 0:
            assert all(monomial[2] == 0 for node in (u, w, den) for monomial in polynomials[node])
        rotor_reports.append(dict(k=k, equality_to_independent_binomial_formula=True,
                                  free_polynomial_norm_identity=True,
                                  denominator_positive_even_monomials_with_constant_one=True,
                                  numerator_term_counts=[len(polynomials[u]), len(polynomials[w])],
                                  denominator_terms=len(polynomials[den]), dag_nodes=len(c.nodes)))

    c = module.PolynomialDAG(max_nodes=10000, seconds=35)
    t, s, w, x, z = (c.var(name) for name in ('t', 's', 'w', 'x', 'z'))
    den = (c.add(c.one, c.power(t, 2)), c.add(c.const(2), c.power(s, 2)),
           c.add(c.const(3), c.power(w, 2)))
    bindings = {'U1': (x, (1, 0, 0)), 'W1': (c.const(-3), (2, 0, 0)),
                'U2': (c.add(c.one, x), (0, 1, 2)), 'Z': (z, (0, 0, 0))}
    arithmetic = {
        '0': ['const', [3, 2]], '1': ['var', 'U1'], '2': ['var', 'W1'],
        '3': ['var', 'U2'], '4': ['var', 'Z'],
        '5': ['sum', [-2, 3], [[1, [1, 2]], [2, [-3, 4]], [3, [5, 7]], [4, [-2, 1]]]],
        '6': ['product', [-4, 9], [[5, 2], [1, 3], [3, 1]]],
        '7': ['sum', [0, 1], [[6, [1, 1]], [6, [-1, 1]]]],
        '8': ['sum', [2, 1], [[1, [1, 1]], [2, [-1, 1]]]],
        '9': ['product', [0, 1], [[6, 2]]],
        '10': ['sum', [7, 1], [[7, [5, 2]]]],
        '11': ['product', [-1, 3], [[0, 2], [6, 0]]],
    }
    mapped = module.substitute_polynomials(c, arithmetic, bindings, den)
    assert mapped[5][1] == (2, 1, 2)
    assert mapped[6][1] == (7, 3, 6)
    assert mapped[7] == mapped[9] == (c.zero, (0, 0, 0))
    serialized_nodes = json.loads(json.dumps(c.nodes, default=lambda value: [value.numerator, value.denominator]))
    comparisons = 0
    signs_seen = set()
    for point in ((0, 0, 0, 0, 0), (1, -2, 3, -1, 2), (-1, 2, -3, 2, -1),
                  (F(1, 2), F(-2, 3), F(3, 4), F(-4, 5), F(5, 6)),
                  (-2, -1, 1, 3, 0), (2, 1, -1, -3, 0)):
        target = evaluate(serialized_nodes, dict(zip(('t', 's', 'w', 'x', 'z'), map(F, point))))
        denominators = [target[node] for node in den]
        assert all(value > 0 for value in denominators)
        source_values = {}
        for name, (numerator, exponents) in bindings.items():
            value = target[numerator]
            for base, exponent in zip(denominators, exponents):
                value /= base**exponent
            source_values[name] = value
        expected = evaluate(arithmetic, source_values)
        for index, value in expected.items():
            numerator, exponents = mapped[index]
            common = F(1)
            for base, exponent in zip(denominators, exponents):
                common *= base**exponent
            assert target[numerator] == value*common
            expected_sign = int(value > 0)-int(value < 0)
            assert int(target[numerator] > 0)-int(target[numerator] < 0) == expected_sign
            signs_seen.add(expected_sign)
            comparisons += 1
    assert signs_seen == {-1, 0, 1}

    rejections = 0
    for invalid in (-1, True, F(1, 2), 1.0, '1'):
        rejections += rejected(lambda invalid=invalid: module.rotor(c, x, z, t, invalid))
        rejections += rejected(lambda invalid=invalid: module.complex_power(c, (x, z), invalid))
    for indices in ((), (0, 0), (-1,), (True,), (1.0,), ('1',), ([1],)):
        rejections += rejected(lambda indices=indices: module.bind_records({}, {}, indices))
    prior_path = FOLDER/'transformed_prior.json'
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    names = tuple(row['transformed_name'] for row in prior['coordinates'])
    assert names == module.PHYSICAL_NAMES
    assert [row['index'] for row in prior['coordinates']] == list(range(18))
    assert prior['dt'] == [1, 20] and prior['physical_variables'] == 18
    assert all(row['endpoints_included'] is True for row in prior['coordinates'])
    after = digest(SOURCE)
    assert before == after, 'Binding source changed during controls'
    assert time.monotonic()-START < 35
    report = dict(passed=True, seconds=time.monotonic()-START,
                  source_sha256=before, checker_sha256=digest(Path(__file__)),
                  prior_sha256=digest(prior_path), source_unchanged=True,
                  rotor_free_polynomial_checks=rotor_reports,
                  synthetic_substitution=dict(exact_value_and_sign_checks=comparisons,
                                             signs_seen=sorted(signs_seen),
                                             sum_constant_scaling=True,
                                             mixed_denominator_exponents=True,
                                             product_powers_and_negative_coefficients=True,
                                             exact_zero_canonicalization=True,
                                             fraction_json_roundtrip=True),
                  invalid_input_rejections=rejections,
                  prior_coordinate_order_and_closed_endpoint_metadata_checked=True,
                  optical_template_loaded=False, optical_template_point_evaluations=0,
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0,
                  limitations=['No full optical predicate evaluation or inverse decision.',
                               'Generic substitution controls are finite exact rational checks; rotor controls are free-polynomial identities.',
                               'The independent existing algebraic-prior certificate supplies endpoint values; this check verifies interface metadata only.'])
    path = FOLDER/'exact_rotor_binding_check.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'seconds': report['seconds'], 'rotor_indices': [0, 1, 2, 7],
                      'substitution_comparisons': comparisons, 'invalid_inputs_rejected': rejections,
                      'report': str(path)}))


if __name__ == '__main__':
    main()
