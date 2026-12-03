"""Bounded exact rational controls of structural sign simplification.

Only synthetic arithmetic circuits are constructed. No optical relation is
called, no forward model is imported, and no archived observation is read.
The independent JSON interpreter is the earlier exact-control interpreter.
"""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/universal_symbolic_2026_09_16'
PATHS = ('risley_lattice/exact_optical_predicate.py',
         'risley_lattice/exact_sign_simplify.py',
         'experiments/exact_radical_sign_check.py',
         'experiments/exact_sign_simplify_check.py')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def hashes():
    return {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in PATHS}


def main():
    started = time.monotonic()
    before = hashes()
    base = load('exact_optical_predicate', PATHS[0])
    improved = load('exact_sign_simplify', PATHS[1])
    reference = load('_sign_simplify_independent_interpreter', PATHS[2])
    totals = dict(valid_assignments=0, invalid_assignments=0,
                  exact_sign_comparisons=0, guarded_comparisons=0)
    families = []

    def compile_family(name, build):
        c = base.Circuit(max_nodes=20000, seconds=25)
        probes = build(c)
        compiler = improved.SimplifyingSignCompiler(c)
        guards = [('domain/'+label, radicand, (1,)) for label, _, radicand in c.roots]
        guards += [('probe/'+label, expression, (-1, 0, 1))
                   for label, expression in probes.items()]
        exported = compiler.export(guards)
        encoded = json.dumps(exported, default=base.exact_json, sort_keys=True)
        decoded = json.loads(encoded)
        assert exported['field_divisions'] == 0
        assert exported['stats']['all_polynomial_leaves_root_free']
        assert all(data[0] in ('const', 'var', 'sum', 'product')
                   for data in decoded['arithmetic'].values())
        report = dict(name=name, stats=exported['stats'],
                      assignments=0, valid_assignments=0, invalid_assignments=0,
                      exact_sign_comparisons=0, comparisons_gt_ge_eq_lt_le=0,
                      signs_seen={str(s): 0 for s in (-1, 0, 1)},
                      serialized_sha256=hashlib.sha256(encoded.encode()).hexdigest())
        families.append(report)
        return c, compiler, probes, decoded, report

    def check(exported, report, values, expected, valid=True):
        assert time.monotonic()-started < 30, 'Exact control deadline'
        reference.check(exported, report, values, expected, valid)

    def polynomial(c):
        x, y = c.var('x'), c.var('y')
        minus, plus = c.sub(x, y), c.add(x, y)
        positive = c.add(c.const(F(2, 3)), c.sq(minus), c.mul(c.const(7), c.sq(plus)))
        weak = c.add(c.sq(x), c.sq(y))
        factored = c.add(c.mul(c.const(3), c.sq(x), y), c.mul(c.const(-2), x, c.sq(y)))
        return dict(positive=positive, negative=c.neg(positive), weak_sos=weak,
                    signed_product=c.mul(c.const(F(-5, 7)), c.power(minus, 6), c.power(plus, 3), positive),
                    common_polynomial=factored, zero=c.sub(factored, factored))

    c, compiler, probes, exported, report = compile_family('polynomial_products_and_squares', polynomial)
    assert compiler.value(compiler.sign(probes['positive'])) == 1
    assert compiler.value(compiler.sign(probes['negative'])) == -1
    assert compiler.value(compiler.sign(probes['weak_sos'])) is None
    assert compiler.simplification_stats['root_free_products'] > 0
    assert compiler.simplification_stats['sum_common_factors'] > 0
    # The unsimplified product is not a high-degree polynomial sign atom.
    assert all(data != ['polynomial', probes['signed_product']] for data in exported['signs'].values())
    values = tuple(map(F, (-3, -1, 0, 1, 3)))+(F(-1, 2), F(1, 2))
    for x in values:
        for y in values:
            pos = F(2, 3)+(x-y)**2+7*(x+y)**2
            check(exported, report, dict(x=x, y=y),
                  dict(positive=pos, negative=-pos, weak_sos=x*x+y*y,
                       signed_product=-F(5, 7)*(x-y)**6*(x+y)**3*pos,
                       common_polynomial=3*x*x*y-2*x*y*y, zero=F(0)))

    def radical(c):
        x, a, b, rad = (c.var(name) for name in ('x', 'a', 'b', 'R'))
        r = c.root(rad, 'r')
        signed = c.add(c.mul(x, a), c.mul(x, b, r))
        hidden = c.sub(c.sq(c.add(x, c.mul(x, r))), c.sq(x))
        cancellation = c.add(c.mul(x, c.const(-2)), c.mul(x, r))
        pos = c.add(c.one, c.sq(c.sub(r, x)), c.sq(a))
        nonzero_norm = c.add(c.mul(c.const(2), x), c.mul(x, r))
        return dict(shared_factor=signed, hidden_shared_factor=hidden,
                    cancellation=cancellation, positive=pos,
                    nonzero_zero_norm=nonzero_norm,
                    shared_factor_square=c.sq(signed),
                    coefficient_zero=c.mul(x, c.sub(r, r)))

    c, compiler, probes, exported, report = compile_family('radical_shared_factors_and_norm_zero', radical)
    assert compiler.simplification_stats['quadratic_common_factors'] > 0
    for r in (F(1, 2), F(1), F(2), F(3)):
        for x in (F(-2), F(0), F(2)):
            for a in (F(-2), F(0), F(2)):
                for b in (F(-1), F(0), F(1)):
                    check(exported, report, dict(x=x, a=a, b=b, R=r*r),
                          dict(shared_factor=x*(a+b*r), hidden_shared_factor=x*x*(r*r+2*r),
                               cancellation=x*(r-2), positive=1+(r-x)**2+a*a,
                               nonzero_zero_norm=x*(2+r), shared_factor_square=x*x*(a+b*r)**2,
                               coefficient_zero=F(0)))
    for rad in (F(0), F(-1), F(-4)):
        check(exported, report, dict(x=F(0), a=F(0), b=F(0), R=rad), {}, False)

    def dependent(c):
        x, rad = c.var('x'), c.var('R')
        r = c.root(rad, 'first')
        s = c.root(c.add(c.one, c.mul(c.const(2), r)), 'dependent')
        g = c.sub(r, x)
        return dict(shared_lower_root=c.add(c.mul(g, c.sub(s, c.const(3))), c.mul(g, r)),
                    sos=c.add(c.one, c.sq(c.sub(s, r)), c.sq(g)),
                    zero_times_root=c.mul(c.sub(r, r), s),
                    signed_square=c.neg(c.mul(c.sq(g), c.add(s, r))))

    c, compiler, probes, exported, report = compile_family('dependent_positive_root_tower', dependent)
    for r, s in ((F(3, 2), F(2)), (F(4), F(3)), (F(15, 2), F(4))):
        assert s*s == 1+2*r
        for x in (F(-3), F(0), r, r+1):
            g = r-x
            check(exported, report, dict(x=x, R=r*r),
                  dict(shared_lower_root=g*(s-3+r), sos=1+(s-r)**2+g*g,
                       zero_times_root=F(0), signed_square=-g*g*(s+r)))
    for rad in (F(0), F(-1)):
        check(exported, report, dict(x=F(0), R=rad), {}, False)

    for family in families:
        for key in ('valid_assignments', 'invalid_assignments', 'exact_sign_comparisons'):
            totals[key] += family[key]
        totals['guarded_comparisons'] += family['comparisons_gt_ge_eq_lt_le']
    assert hashes() == before, 'Source changed during exact control'
    assert not any(name in sys.modules for name in ('numpy', 'scipy', 'risley_lattice.model',
                                                    'risley_lattice.fmodel', 'risley_lattice.solve'))
    report = dict(passed=True, seconds=time.monotonic()-started, source_hashes=before,
                  totals=totals, families=families, all_source_hashes_unchanged=True,
                  optical_relation_calls=0, optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0,
                  proof_scope='Exact synthetic controls and structural proof; not a proof-assistant certificate.')
    output = FOLDER/'exact_sign_simplify_check.json'
    if output.exists():
        raise FileExistsError('Preserve previous symbolic result')
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
