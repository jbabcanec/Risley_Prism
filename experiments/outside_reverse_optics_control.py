"""Exact free-polynomial controls for the reverse angular optics note.

Standard library only. This does not import or evaluate an optical model,
read observations, or execute an inverse decision. It checks algebraic
identities and rational constants, not the complete analytic theorem.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


N_VARS = 6
ZERO = (0,) * N_VARS


def const(value):
    return {ZERO: F(value)} if value else {}


def var(index):
    key = list(ZERO)
    key[index] = 1
    return {tuple(key): F(1)}


def add(*items):
    result = {}
    for polynomial in items:
        for key, value in polynomial.items():
            result[key] = result.get(key, F(0)) + value
    return {key: value for key, value in result.items() if value}


def scale(polynomial, scalar):
    return {key: F(scalar) * value for key, value in polynomial.items()
            if scalar * value}


def mul(left, right):
    result = {}
    for key_l, value_l in left.items():
        for key_r, value_r in right.items():
            key = tuple(a + b for a, b in zip(key_l, key_r))
            result[key] = result.get(key, F(0)) + value_l * value_r
    return {key: value for key, value in result.items() if value}


def sub(left, right):
    return add(left, scale(right, -1))


def sq(polynomial):
    return mul(polynomial, polynomial)


def controls():
    c, s, h, d, n, chi = [var(i) for i in range(N_VARS)]
    x = sub(mul(c, h), mul(s, d))
    glass = add(mul(s, h), mul(c, d))
    checks = {}
    checks['rotation_norm'] = sub(
        add(sq(x), sq(glass)), mul(add(sq(c), sq(s)), add(sq(h), sq(d))))
    checks['tangent'] = sub(
        add(mul(c, x), mul(s, glass)), mul(add(sq(c), sq(s)), h))
    checks['reverse_normal'] = sub(
        sub(mul(c, glass), mul(s, x)), mul(add(sq(c), sq(s)), d))
    checks['psi_derivative_after_clear_d'] = sub(
        mul(add(mul(c, d), mul(s, h)), chi), mul(glass, chi))
    phi_left = add(
        scale(mul(mul(s, h), d), -1), mul(mul(c, chi), d),
        scale(mul(c, sq(d)), -1), mul(mul(s, h), chi))
    checks['phi_derivative_after_clear_d'] = sub(
        phi_left, mul(glass, sub(chi, d)))
    # Numerators after a common denominator d**3 and d**2=n**2-h**2.
    d_squared = sub(sq(n), sq(h))
    checks['hessian_nn'] = add(sub(d_squared, sq(n)), sq(h))
    checks['hessian_hh'] = add(scale(d_squared, -1), scale(sq(h), -1), sq(n))
    checks['hessian_nh'] = sub(mul(n, h), mul(h, n))
    checks['nonexpansive_numerator'] = sub(
        sub(add(sq(n), sq(chi), const(-1)), mul(sq(n), sq(chi))),
        mul(sub(sq(n), const(1)), sub(const(1), sq(chi))))
    for name, residual in checks.items():
        if residual:
            raise AssertionError(f'{name}: nonzero polynomial residual {residual}')

    rational = {
        'positive_glass_component':
            F(16, 17) * F(4, 5) - F(1, 3) == F(107, 255) > 0,
        'reverse_root_margin': F(69, 100) > F(4, 5)**2,
        'hessian_bound':
            (F(181, 100)**2 + 1) / F(4, 5)**3
            == F(42761, 5120) < F(1671, 200),
        'index_derivative_bound': F(13, 8)**2 > F(169, 69),
    }
    if not all(rational.values()):
        raise AssertionError(f'Rational comparison failure: {rational}')
    return {
        'polynomial_checks': {name: 'zero residual' for name in checks},
        'rational_checks': rational,
    }


def main():
    repo = Path(__file__).resolve().parents[1]
    result = controls()
    sources = [
        'experiments/outside_reverse_optics_control.py',
        'paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md',
        'paper/PRISM_ELIMINATION.md',
        'paper/RAY_TRANSFER_ELIMINATION.md',
        'paper/GLOBAL_OPTICAL_MARGINS.md',
    ]
    result.update({
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'PASS',
        'arithmetic': 'fractions.Fraction sparse free polynomials',
        'polynomial_check_count': len(result['polynomial_checks']),
        'rational_check_count': len(result['rational_checks']),
        'optical_evaluations': 0,
        'inverse_decisions': 0,
        'archive_records_read': 0,
        'scope': 'Algebra identities and rational constants only. Analytic '
                 'inequalities, convex-hull theorem and original-model '
                 'equivalence are not established by these controls alone.',
        'source_sha256': {
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
            for name in sources
        },
    })
    output = repo / 'experiments/results/outside_2026_09_17/reverse_optics_control.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    # A replay should not silently replace the originally source-bound record.
    if output.exists():
        previous = json.loads(output.read_text(encoding='utf-8'))
        if previous.get('source_sha256') != result['source_sha256']:
            raise RuntimeError('Existing report binds different sources; use a '
                               'deliberately versioned evidence record.')
        print(json.dumps({'status': 'PASS', 'existing_report': str(output),
                          'source_bindings_unchanged': True}))
        return
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'report': str(output),
                      'polynomial_checks': 9, 'rational_checks': 4,
                      'optical_evaluations': 0}))


if __name__ == '__main__':
    main()
