"""Independent exact polytope/support audit; all fixtures are nonoptical.

There are no observations or targets, including synthetic zero observations.
"""
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import hashlib
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'risley_lattice/finite_lag_response_cones_2026_09_27.py'
spec = importlib.util.spec_from_file_location('audited_finite_lag_cones', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def solve4(rows, rhs):
    """Separate exact Gaussian elimination, with no call into audited code."""
    aug = [[F(x) for x in row]+[F(b)] for row, b in zip(rows, rhs)]
    for col in range(4):
        pivot = next((r for r in range(col, 4) if aug[r][col]), None)
        if pivot is None:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        aug[col] = [x/divisor for x in aug[col]]
        for r in range(4):
            if r != col:
                multiplier = aug[r][col]
                aug[r] = [x-multiplier*y for x, y in zip(aug[r], aug[col])]
    return tuple(aug[i][4] for i in range(4))


def independent_vertices(ratio, factor, direct):
    """Enumerate all 4D active sets of H,b1,b2,b3 in the original H-polytope."""
    rows = [(-1, 0, 0, 0), (1, 0, 0, 0)]
    rhs = [-F(factor[0]), F(factor[1])]
    for j, ((lo, hi), (lower, upper)) in enumerate(zip(ratio, direct)):
        unit = [F(0)]*4
        unit[j+1] = 1
        rows.append(tuple(unit)); rhs.append(F(upper))
        rows.append(tuple(-x for x in unit)); rhs.append(-F(lower))
        lower_row = [-x for x in unit]
        lower_row[0] = F(lo)
        rows.append(tuple(lower_row)); rhs.append(F(0))
        upper_row = list(unit)
        upper_row[0] = -F(hi)
        rows.append(tuple(upper_row)); rhs.append(F(0))
    vertices = set()
    for active in combinations(range(len(rows)), 4):
        vertex = solve4([rows[i] for i in active], [rhs[i] for i in active])
        if vertex is not None and all(sum(a*x for a, x in zip(row, vertex)) <= bound
                                      for row, bound in zip(rows, rhs)):
            vertices.add(vertex)
    return tuple(sorted(vertices))


def independent_support(increments, ratio, factor, distance, direct):
    vertices = independent_vertices(ratio, factor, direct)
    if not vertices:
        return None, vertices
    values = [F(d)*sum(b*x for b, x in zip(vertex[1:], delta))
              for vertex in vertices for delta in product(*increments) for d in distance]
    return (min(values), max(values)), vertices


def main():
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def rejected(name, callback):
        try:
            callback()
        except (ValueError, TypeError, ArithmeticError):
            check(name, True)
        else:
            check(name, False)

    fixtures = [
        dict(increments=((-2, -1), (F(1, 3), 2), (-1, 3)),
             ratio=((1, 3), (2, 4), (1, 2)), factor=(F(1, 2), 4), distance=(2, 7),
             direct=((2, 5), (3, 8), (1, 4))),
        dict(increments=((1, 2), (-3, -2), (-1, 1)),
             ratio=((1, 2), (2, 3), (0, 0)), factor=(1, 10), distance=(1, 3),
             direct=((4, 5), (8, 10), (0, 0))),
        dict(increments=((-1, 0), (1, 2), (-2, 3)),
             ratio=((2, 3), (1, 1), (0, 0)), factor=(1, 2), distance=(2, 5),
             direct=((0, 1), (0, 10), (0, 0))),
        dict(increments=((-5, 6), (-7, 8), (-9, 10)),
             ratio=((0, 0), (0, 0), (0, 0)), factor=(1, 4), distance=(1, 9),
             direct=((0, 0), (0, 0), (0, 0))),
        dict(increments=((1, 3), (0, 2), (2, 5)),
             ratio=((1, 1), (0, 2), (2, 4)), factor=(2, 2), distance=(1, 2),
             direct=((2, 2), (0, 3), (5, 7))),
        dict(increments=((-4, -2), (-2, -1), (-1, 0)),
             ratio=((F(1, 2), 2), (1, 3), (0, 2)), factor=(F(1, 3), 5), distance=(F(2, 3), 7),
             direct=((1, 4), (2, 8), (0, 5))),
    ]
    certificates, vertex_counts = [], []
    for i, fixture in enumerate(fixtures):
        args = (fixture['increments'], fixture['ratio'], fixture['factor'], fixture['distance'])
        cert = module.response_cone_enclosure(*args, direct_bounds=fixture['direct'])
        exact, vertices = independent_support(*args, fixture['direct'])
        certificates.append(cert); vertex_counts.append(len(vertices))
        check(f'generic fixture {i} exact active-set support comparison', cert['enclosure'] == exact)
        check(f'generic fixture {i} independent feasibility comparison', (cert['status'] == 'ready') == bool(vertices))
        check(f'generic fixture {i} caller-bound replay', module.verify_response_cone(*args, cert, direct_bounds=fixture['direct']))
        check(f'generic fixture {i} does not claim optical source binding', cert['source_binding_verified'] is False)
        if exact is not None:
            for which, endpoint in [('lower_witness', exact[0]), ('upper_witness', exact[1])]:
                witness = cert[which]
                check(f'generic fixture {i} {which} attains exact endpoint', witness['value'] == endpoint)
                check(f'generic fixture {i} {which} satisfies all actual column bounds',
                      all(lo <= b <= hi and lower*witness['factor'] <= b <= upper*witness['factor']
                          for b, (lo, hi), (lower, upper) in zip(witness['columns'], fixture['direct'], fixture['ratio'])))
    check('feasibility narrows common factor before any support computation', certificates[1]['factor_interval'] == (F(8, 3), F(5)))
    check('interior crossover is required for lower support', certificates[0]['lower_witness']['factor'] == 2 and 2 not in certificates[0]['factor_interval'])
    check('interior crossover is required for upper support', certificates[0]['upper_witness']['factor'] == 2 and 2 not in certificates[0]['factor_interval'])
    check('zero ratio columns retain exact zero boundary', certificates[3]['enclosure'] == (0, 0))
    check('positive range uses opposite distance ends', certificates[4]['lower_witness']['distance'] == 1 and certificates[4]['upper_witness']['distance'] == 2)
    check('negative range reverses distance endpoint choices', certificates[5]['lower_witness']['distance'] == 7 and certificates[5]['upper_witness']['distance'] == F(2, 3))

    # Default direct bounds are an outer hull of the ratio/factor product.
    fixture = fixtures[0]
    args = (fixture['increments'], fixture['ratio'], fixture['factor'], fixture['distance'])
    default = module.response_cone_enclosure(*args)
    outer = tuple((F(lo)*fixture['factor'][0], F(hi)*fixture['factor'][1]) for lo, hi in fixture['ratio'])
    exact, _ = independent_support(*args, outer)
    check('omitted direct bounds agree with exact product-hull support', default['enclosure'] == exact)

    # Corruption/rebinding tests remain in exact generic contexts.
    base = certificates[0]
    verify = lambda value: module.verify_response_cone(*args, value, direct_bounds=fixture['direct'])
    edits = {
        'forged narrower enclosure': lambda x: x.update(enclosure=(x['enclosure'][0]+1, x['enclosure'][1]-1)),
        'forged ready status': lambda x: x.update(status='inconsistent_hypotheses'),
        'forged factor interval': lambda x: x.update(factor_interval=(1, 1)),
        'forged context digest': lambda x: x.update(context_sha256='0'*64),
        'forged optical source claim': lambda x: x.update(source_binding_verified=True),
        'boolean integer alias': lambda x: x.update(source_binding_verified=0),
        'modified witness value': lambda x: x['lower_witness'].update(value=0),
        'fraction integer type alias': lambda x: x['lower_witness'].update(distance=int(x['lower_witness']['distance'])),
        'non-string metadata key': lambda x: x.update({False: 'alias'}),
    }
    for label, edit in edits.items():
        forged = deepcopy(base); edit(forged)
        check(f'replay rejects {label}', not verify(forged))
    for malformed in (None, False, 0, [], {'schema': module.SCHEMA}, {'x': 1.0}):
        check(f'malformed certificate rejected {repr(malformed)}', not verify(malformed))
    check('caller-owned increment rebinding rejected', not module.verify_response_cone(((0, 0),)*3, *args[1:], base, direct_bounds=fixture['direct']))
    check('caller-owned ratio rebinding rejected', not module.verify_response_cone(args[0], ((0, 0),)*3, *args[2:], base, direct_bounds=fixture['direct']))
    check('caller-owned factor rebinding rejected', not module.verify_response_cone(*args[:2], (1, 2), args[3], base, direct_bounds=fixture['direct']))
    check('caller-owned distance rebinding rejected', not module.verify_response_cone(*args[:3], (1, 1), base, direct_bounds=fixture['direct']))
    check('caller-owned direct bound rebinding rejected', not module.verify_response_cone(*args, base, direct_bounds=((0, 1),)*3))
    rejected('float input refused', lambda: module.response_cone_enclosure(((0.0, 1),)*3, *args[1:]))
    rejected('boolean input refused', lambda: module.response_cone_enclosure(((False, 1),)*3, *args[1:]))
    rejected('negative response interval refused', lambda: module.response_cone_enclosure(args[0], ((-1, 1),)*3, *args[2:]))
    rejected('nonpositive common factor refused', lambda: module.response_cone_enclosure(*args[:2], (0, 1), args[3]))
    rejected('nonpositive distance refused', lambda: module.response_cone_enclosure(*args[:3], (-1, 2)))

    # Independent enumeration of c, all amplitude/mismatch endpoints,
    # H-polytope vertices, and distance endpoints. This does not reuse the
    # module's increment-box reduction.
    amplitudes = ((-2, -1), (1, 3), (-1, 2))
    common = (F(-3, 2), F(2, 3))
    mismatch = ((F(-1, 7), F(1, 5)), (0, F(1, 4)), (F(-1, 6), 0))
    direct, ratio, factor, distance = fixture['direct'], fixture['ratio'], fixture['factor'], fixture['distance']
    sync = module.shared_rotor_enclosure(amplitudes, common, mismatch, ratio, factor, distance, direct_bounds=direct)
    vertices = independent_vertices(ratio, factor, direct)
    values = [F(dd)*sum(bb*(F(aa)*cc+ee) for bb, aa, ee in zip(vertex[1:], amplitude, error))
              for vertex in vertices for amplitude in product(*amplitudes) for cc in common
              for error in product(*mismatch) for dd in distance]
    check('shared signed rotor exact full endpoint enumeration', sync['enclosure'] == (min(values), max(values)))
    check('shared signed rotor caller-bound replay', module.verify_shared_rotor(amplitudes, common, mismatch, ratio, factor, distance, sync, direct_bounds=direct))
    # Interior c cannot exceed endpoint support for the SAME remaining variables.
    cc = (common[0]+common[1])/2
    middle_values = [F(dd)*sum(bb*(F(aa)*cc+ee) for bb, aa, ee in zip(vertex[1:], amplitude, error))
                     for vertex in vertices for amplitude in product(*amplitudes)
                     for error in product(*mismatch) for dd in distance]
    check('interior synchronized factor lies inside endpoint support', min(values) <= min(middle_values) <= max(middle_values) <= max(values))
    returned = module.shared_rotor_enclosure(amplitudes, (0, 0), ((0, 0),)*3, ratio, factor, distance, direct_bounds=direct)
    check('exact common return retains zero secant', returned['enclosure'] == (0, 0) and len(returned['endpoint_certificates']) == 1)
    forged = deepcopy(sync); forged['endpoint_certificates'][0]['source_binding_verified'] = 0
    check('nested boolean alias in synchronized replay rejected', not module.verify_shared_rotor(amplitudes, common, mismatch, ratio, factor, distance, forged, direct_bounds=direct))
    check('shared common-factor caller rebinding rejected', not module.verify_shared_rotor(amplitudes, (0, 0), mismatch, ratio, factor, distance, sync, direct_bounds=direct))
    check('shared amplitudes caller rebinding rejected', not module.verify_shared_rotor(((0, 0),)*3, common, mismatch, ratio, factor, distance, sync, direct_bounds=direct))
    check('shared mismatch caller rebinding rejected', not module.verify_shared_rotor(amplitudes, common, ((0, 0),)*3, ratio, factor, distance, sync, direct_bounds=direct))

    paths = [
        'risley_lattice/finite_lag_response_cones_2026_09_27.py',
        'paper/FINITE_LAG_RESPONSE_CONES_2026_09_27.md',
        'experiments/finite_lag_response_cones_2026_09_27.py',
        'paper/FINITE_LAG_RESPONSE_CONES_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/finite_lag_response_cones_independent_audit_2026_09_27.py',
    ]
    report = {
        'status': 'PASS', 'checks': len(checks), 'check_names': checks,
        'scope': 'Generic exact polytopes and signed shared-factor supports; no optical states or observations.',
        'optical_states': 0, 'optical_records': 0, 'optical_expression_evaluations': 0,
        'optical_derivative_boxes': 0, 'optical_forward_calls': 0,
        'independent_vertex_counts': vertex_counts,
        'shared_fixture_vertex_count': len(vertices),
        'optical_source_binding_proved': False,
        'sources': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
    }
    destination = ROOT/'experiments/results/universal_attack_2026_09_27/finite_lag_response_cones_independent_audit.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'report': str(destination)}))


if __name__ == '__main__':
    main()
