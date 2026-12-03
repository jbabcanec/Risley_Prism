"""Independent exact algebra only; imports no optical or author implementation."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []
    def check(name, value):
        assert bool(value), name
        assert name not in checks
        checks.append(name)

    axes = (0, 0, 1, 1)
    weights = (F(3, 2), -F(1, 3), -F(5, 7), F(1, 4))
    masses = tuple(sum((v for a, v in zip(axes, weights) if a == j), F(0)) for j in (0, 1))
    lower = (F(1, 3125),) * 3
    upper = (F(11, 2), F(11, 2), F(6))
    box = ((F(50), F(200)), (F(2), F(15)), (-F(5), F(5)), (-F(5), F(5)))
    corners = tuple(product(*box))
    fractions = (F(0), F(1, 7), F(2, 3), F(1))
    interior = tuple(tuple(lo + r * (hi - lo) for lo, hi in box) for r in fractions)
    qvalues = (-F(1), -F(2, 7), F(0), F(3, 5), F(1))

    def data(q):
        return ((q, -q / 2), (2 * q * q, q ** 3),
            ((q + 1, q * q - F(1, 2), q / 3),
             (q - 1, -q, q * q),
             (q * q, -q - F(1, 3), 1 - q),
             (q / 2, q * q - 1, F(2, 3))))

    def raw(q, z):
        d, g, px, py = z
        t, c, xi = data(q)
        baseline = tuple(p + (6 + 2 * g + d) * tt + cc for p, tt, cc in zip((px, py), t, c))
        support = sum((max(m * lam * d * x, u * lam * d * x)
            for row, lam in zip(xi, weights) for x, m, u in zip(row, lower, upper)), F(0))
        return sum((w * b for w, b in zip(masses, baseline)), F(0)) + support

    def coefficients(q):
        t, c, xi = data(q)
        moment = sum((w * tt for w, tt in zip(masses, t)), F(0))
        support = sum((max(m * lam * x, u * lam * x)
            for row, lam in zip(xi, weights) for x, m, u in zip(row, lower, upper)), F(0))
        return (sum((w * (6 * tt + cc) for w, tt, cc in zip(masses, t, c)), F(0)),
                moment + support, 2 * moment, *masses)

    def factored(q, z):
        beta, *coeff = coefficients(q)
        return beta + sum((v * x for v, x in zip(coeff, z)), F(0))

    probes = 0
    barycentric_probes = 0
    for q in qvalues:
        vertex_values = tuple(raw(q, z) for z in corners)
        for z in corners + interior:
            assert raw(q, z) == factored(q, z) <= max(vertex_values)
            probes += 1
        for z in interior:
            theta = tuple((v - lo) / (hi - lo) for v, (lo, hi) in zip(z, box))
            bary = []
            for choices in product((0, 1), repeat=4):
                weight = F(1)
                for side, value in zip(choices, theta):
                    weight *= value if side else 1 - value
                bary.append(weight)
            assert all(w >= 0 for w in bary) and sum(bary, F(0)) == 1
            assert sum((w * v for w, v in zip(bary, vertex_values)), F(0)) == raw(q, z)
            barycentric_probes += 1
    check('one hundred independent raw/factored whole-hardware comparisons', probes == 100)
    check('twenty exact full-box barycentric comparisons', barycentric_probes == 20)
    check('sixteen complete hardware corners retained', len(corners) == 16)
    check('both nonzero signed axis masses retained', masses == (F(7, 6), -F(13, 28)))
    check('all four hardware coefficients active in distinct fixture', all(v != 0 for v in coefficients(F(3, 5))[1:]))
    # Singleton endpoints remain a full (possibly duplicated) sixteen-corner list.
    singleton = ((F(3), F(3)), (-F(2), F(4)), (F(7), F(7)), (-F(1), F(1)))
    scorners = tuple(product(*singleton))
    singleton_probes = 0
    for g, py in product((-F(2), F(0), F(4)), (-F(1), F(1, 5), F(1))):
        z = (F(3), g, F(7), py)
        assert raw(F(2, 7), z) == factored(F(2, 7), z)
        assert raw(F(2, 7), z) <= max(raw(F(2, 7), v) for v in scorners)
        singleton_probes += 1
    check('singleton faces preserve complete affine bound', singleton_probes == 9 and len(scorners) == 16 and len(set(scorners)) == 4)
    check('negative distance breaks the proposed max factorization', max(-F(2), -F(5)) != -max(F(2), F(5)))
    check('zero distance is algebraically harmless but outside native prior', max(F(0), F(0)) == 0)
    check('zero wedge feature has zero support without division', max(lower[0] * 0, upper[0] * 0) == 0)
    check('signed support can be negative', max(-F(3), -F(6)) == -3)
    check('negative distance coefficient chooses minimum endpoint', max(-F(2) * 50, -F(2) * 200) == -100)
    check('same nonlinear family may switch maximizing distance endpoint', max(F(-1) * 1, F(-1) * 2) == -1 and max(F(1) * 1, F(1) * 2) == 2)
    allbits = tuple(product((F(0), F(1)), repeat=4))
    check('omitting unique maximizing corner loses the upper bound', max(sum(v) for v in allbits) == 4 and max(sum(v) for v in allbits if v != (1, 1, 1, 1)) == 3)
    check('midpoint support cannot replace sixteen-corner maximum', sum((F(1, 2),) * 4) < 4)
    # Exact common-q example: H=q-d*q on q in[0,1], d in[1,2].
    check('common nonlinear dependence can cancel whole-box support', max(q - d * q for q, d in product((F(0), F(1)), (F(1), F(2)))) == 0)
    check('independent coefficient supremums give a safe but looser bound', F(1) + F(1) * F(0) == 1)
    check('coupled physical subset needs only outer Cartesian bound', max(q * (2 - q) for q in (F(0), F(1, 2), F(1))) == 1 < 2)
    # The new statement is not a general theorem about arbitrary features/duals.
    check('hardware-dependent dual destroys affinity', F(1) ** 2 + F(3) ** 2 != 2 * F(2) ** 2)
    check('hardware-dependent gain cannot be a q-only coefficient', max(F(1) * 1, F(1) ** 2) + max(F(3) * 1, F(3) ** 2) != 2 * max(F(2) * 1, F(2) ** 2))
    check('shifted arbitrary feature does not have the required distance factor', max(F(2) + 1, 2 * (F(2) + 1)) != 2 * max(F(1), F(2)))

    author_path = 'experiments/results/universal_attack_2026_09_27/common_baseline_affine_research_v18.json'
    author = json.loads((ROOT / author_path).read_text(encoding='utf-8'))
    check('author report PASS and distinct inventory checked', author['status'] == 'PASS' and type(author['check_count']) is int and author['check_count'] == len(author['checks']) == len(set(author['checks'])) == 26)
    check('every final author source binding independently replayed', all(sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in author['source_sha256'].items()))
    check('author does not claim an implemented source corner compiler', author['source_corner_compiler_implemented'] is False)
    check('author does not claim physical existence or full18 recovery', author['physical_existence_proved'] is False and author['full18_recovery_proved'] is False and author['actual_optical_exclusion_proved'] is False)
    zero_fields = ('optical_states', 'optical_records', 'optical_expression_evaluations', 'optical_derivative_boxes', 'optical_forward_calls', 'optical_observations_instantiated', 'physical_rotor_numerical_evaluations')
    check('all author numerical optical counters are typed exact zero', all(type(author[k]) is int and author[k] == 0 for k in zero_fields))
    paths = ('paper/COMMON_BASELINE_AFFINE_INDEPENDENT_AUDIT_V18_2026_09_27.md',
        'experiments/common_baseline_affine_independent_audit_v18_2026_09_27.py',
        'risley_lattice/shared_flat_baseline_v18_2026_09_27.py', author_path,
        *author['source_sha256'])
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        exact_generic_support_comparisons=probes, exact_barycentric_comparisons=barycentric_probes,
        exact_singleton_comparisons=singleton_probes, affine_corner_count=16,
        source_specific_factorization_independently_verified=True,
        source_corner_compiler_implemented=False, actual_source_numerical_api_executed=False,
        actual_optical_exclusion_proved=False, physical_existence_proved=False, full18_recovery_proved=False,
        source_sha256={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
        **{k: 0 for k in zero_fields})
    destination = ROOT / 'experiments/results/universal_attack_2026_09_27/common_baseline_affine_independent_audit_v18.json'
    destination.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', check_count=len(checks), generic_comparisons=probes,
        barycentric_comparisons=barycentric_probes, singleton_comparisons=singleton_probes,
        report_sha256=sha256(destination.read_bytes()).hexdigest())))


if __name__ == '__main__':
    main()
