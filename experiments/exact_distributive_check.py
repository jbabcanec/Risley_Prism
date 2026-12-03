"""Small free-polynomial controls; no optics, observations or inverse calls."""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/simplification_2026_09_16'
SOURCES = ('risley_lattice/exact_optical_predicate.py',
           'risley_lattice/exact_distributive.py', 'experiments/exact_distributive_check.py')


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def clean(poly):
    return {key: value for key, value in poly.items() if value}


def plus(a, b, scale=F(1)):
    result = dict(a)
    for key, value in b.items():
        result[key] = result.get(key, F(0))+scale*value
    return clean(result)


def times(a, b):
    result = {}
    for am, av in a.items():
        for bm, bv in b.items():
            key = tuple(x+y for x, y in zip(am, bm))
            result[key] = result.get(key, F(0))+av*bv
    return clean(result)


def power(a, exponent):
    result = {(0, 0, 0, 0): F(1)}
    for _ in range(exponent):
        result = times(result, a)
    return result


def expand(c):
    result = {}
    for node, data in enumerate(c.nodes):
        if data[0] == 'const':
            value = clean({(0, 0, 0, 0): data[1]})
        elif data[0] == 'var':
            monomial = tuple(int(name == data[1]) for name in ('x', 'y', 'z', 'w'))
            assert sum(monomial) == 1
            value = {monomial: F(1)}
        elif data[0] == 'sum':
            value = clean({(0, 0, 0, 0): data[1]})
            for child, coefficient in data[2]:
                value = plus(value, result[child], coefficient)
        elif data[0] == 'product':
            value = clean({(0, 0, 0, 0): data[1]})
            for child, exponent in data[2]:
                value = times(value, power(result[child], exponent))
        else:
            raise AssertionError('Free-polynomial control must contain no root')
        result[node] = value
    return result


def main():
    start = time.monotonic()
    before = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}
    load('exact_optical_predicate', SOURCES[0])
    mod = load('exact_distributive', SOURCES[1])
    c = mod.DistributiveCircuit(max_nodes=10000, seconds=10, max_square_terms=4)
    x, y, z, w = [c.var(name) for name in ('x', 'y', 'z', 'w')]
    inputs = [c.zero, c.one, x, c.neg(x), c.add(x, y), c.sub(x, y),
              c.add(c.const(F(2, 3)), c.mul(c.const(F(-5, 7)), x), y),
              c.add(c.const(2), x, y, z), c.add(c.const(2), x, y, z, w),
              c.add(c.mul(x, y), c.mul(c.const(-3), z), c.sq(w)),
              c.add(c.sq(c.add(x, y)), c.mul(c.const(-2), x, y))]
    outputs = [c.sq(node) for node in inputs]
    polynomials = expand(c)
    for left, right in zip(inputs, outputs):
        assert polynomials[right] == times(polynomials[left], polynomials[left])
        assert c.sq(left) == right, 'Square hash-cache changed the node'
    assert c.nodes[outputs[8]][0] == 'product', 'Five-term square must stay factored'
    # These cancellations expose the exact binary square identities.
    cancellation = c.sub(c.sq(c.add(x, y)), c.add(c.sq(x), c.mul(c.const(2), x, y), c.sq(y)))
    assert cancellation == c.zero
    assert c.distributive_stats['expanded_squares'] > 0
    assert c.distributive_stats['large_squares_kept_factored'] > 0
    rejects = 0
    for value in (-1, 1.5, True, None):
        try:
            mod.DistributiveCircuit(max_square_terms=value)
        except ValueError:
            rejects += 1
        else:
            raise AssertionError('Invalid square bound accepted')
    # Root reductions are tested by identity in R: (x+r)^2=x^2+2xr+R.
    rad = c.var('R'); r = c.root(rad, 'r')
    expanded = c.sq(c.add(x, r))
    target = c.add(c.sq(x), c.mul(c.const(2), x, r), rad)
    assert expanded == target
    assert c.sub(c.sq(c.add(x, r)), c.sq(c.sub(x, r))) == c.mul(c.const(4), x, r)
    assert before == {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}
    assert not any(name in sys.modules for name in ('numpy', 'scipy', 'risley_lattice.model'))
    report = dict(passed=True, free_polynomial_square_identities=len(inputs),
                  exact_cancellation_identities=3, invalid_input_rejections=rejects,
                  stats=dict(c.distributive_stats), source_hashes=before,
                  seconds=time.monotonic()-start, optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0)
    FOLDER.mkdir(parents=True, exist_ok=True)
    output = FOLDER/'distributive_check.json'
    if output.exists():
        raise FileExistsError('Preserve previous symbolic control')
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
