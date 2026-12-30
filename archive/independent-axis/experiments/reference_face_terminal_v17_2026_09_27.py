"""Exact free reference-face controls. No optical targets or evaluations."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import reference_face_terminal_v17_2026_09_27 as k


def model(terms=(), remainder=(0, 0)):
    return dict(polynomial=tuple(terms), remainder=remainder)


def constant(c):
    return model((((), F(c)),))


def evaluate(poly, q):
    # Independent exact point calculation, not the kernel's range routine.
    return sum((c*product_values(q[i] for i in monomial) for monomial, c in poly), F(0))


def product_values(values):
    out = F(1)
    for v in values:out *= v
    return out


def main():
    checks = []
    def check(name, condition):
        assert bool(condition), name
        checks.append(name)
    def refuses(action):
        try:action();return False
        except (ValueError, TypeError):return True
    declarations = {name: True for name in k.REQUIRED}
    qbox = ((F(-1), F(1)),)*14
    zbox = ((50, 200), (2, 15), (-5, 5), (-5, 5))
    reference = (constant(0), model((((0,), F(1, 100)),)),
                 model((((0, 0), F(1)),)), constant(1), constant(F(1, 5)))
    def row(index, sign, delta=None, ref=reference, axis='x', value=2, band=('constant', 25)):
        return dict(axis=axis, sample=index, value=F(value), reference=ref,
            delta=constant(F(sign, 10)) if delta is None else delta,
            sign=sign, band=band, declarations=dict(declarations))
    rows = (row(0, 1), row(199, -1));eta = {'x': F(1, 20), 'y': F(1, 7)}
    call = lambda rr=rows, ww=(1, 1), ee=eta, nn=200, zz=zbox, **kw: k.reference_face_certificate(
        qbox, zz, rr, ww, ee, nn, context={'fixture': 'free-fourteen-plus-four'}, **kw)
    cert = call()
    check('shared affine whole-cell fixture excluded', cert['excluded'])
    check('exact new lower', cert['weighted_lower'] == F(20, 11))
    check('original 200-sample noise budget', cert['separate_axis_noise_squared']['x'] == 1)
    check('both rows band and branch ready', all(r['minorant_ready'] for r in cert['row_checks']))
    check('all16 affine corners', len(cert['corners']) == 16)
    check('fourteen nonlinear coordinates retained', cert['nonlinear_coordinate_count'] == 14)
    check('all four reference hardware coefficients present', all(any(v['polynomial'] for v in r['reference'][1:]) for r in cert['context']['rows']))
    check('all nonlinear terms cancel before enclosing', all(not any(m for m, c in v['polynomial']) for v in cert['corners']))
    check('separate row minimization cannot exclude', all(call(ww=w)['weighted_lower'] <= 0 for w in ((1, 0), (0, 1))))
    baseline = tuple(dict(r, delta=constant(0)) for r in rows)
    check('reference-only sum gives no gain', call(rr=baseline)['weighted_lower'] == 0)
    check('fresh replay', k.verify_reference_face_certificate(qbox, zbox, rows, (1, 1), eta, 200, cert,
        context={'fixture': 'free-fourteen-plus-four'}))
    check('no source or unconditional claim', all(cert[name] is False for name in (
        'source_binding_verified', 'enclosure_provenance_verified', 'physical_guard_provenance_verified',
        'unconditional_residual_minorant_proved', 'physical_realizability_proved', 'full18_recovery_proved')))
    check('threshold-only scope explicit', cert['threshold_only'] is True)
    # Independent exact comparisons for a nonlinear free response family.
    probes = 0;in_band_probes = 0
    for q0, d, g, px, py in product((F(-1), F(-2, 7), F(0), F(3, 5), F(1)),
            (F(50), F(71), F(200)), (F(2), F(8), F(15)), (F(-5), F(1), F(5)), (F(-5), F(2), F(5))):
        f0 = px+py/5+g*q0*q0+d*q0/100
        minorants = []
        for sign in (1, -1):
            delta = F(sign, 10);value = f0+F(3, 11)*d*delta
            bound = sign*(f0-2)+(F(3, 11)*d-F(50, 11))*sign*delta
            if abs(value) <= 25:
                assert bound <= sign*(value-2);in_band_probes += 1
            minorants.append(bound)
        assert sum(minorants) == (3*d-50)/55 >= cert['weighted_lower'];probes += 1
    check('independent free nonlinear response and corner lower comparisons', probes > 0 and in_band_probes > 0)
    # Polynomial interval powers and signed coefficient remainders.
    probes2 = 0
    uncertain = deepcopy(rows)
    uncertain[0]['reference'][1]['remainder'] = (F(-1, 1000), F(1, 2000))
    uncertain[1]['delta']['remainder'] = (F(-1, 200), F(1, 250))
    uc = call(rr=uncertain)
    check('approximation errors charged once', uc['weighted_lower'] < cert['weighted_lower'])
    for corner, record in zip(product(*zbox), uc['corners']):
        for q0, e0, e1 in product((F(-1), F(-1, 3), F(1, 4), F(1)),
            uncertain[0]['reference'][1]['remainder'], uncertain[1]['delta']['remainder']):
            f0 = corner[2]+corner[3]/F(5)+corner[1]*q0*q0+corner[0]*q0/100
            mu = (3*corner[0]-50)/F(11)
            value = f0+corner[0]*e0-2+mu/F(10)-(f0-2)-mu*(-F(1, 10)+e1)
            assert record['interval'][0] <= value <= record['interval'][1];probes2 += 1
    check('independent signed remainder corner probes', probes2 == 256)
    check('even power enclosure does not invent negative squares', k._range((((0, 0), F(1)),), ((F(-2), F(3)),)) == (0, 9))
    # Exact separate-axis budget, not an unjustified pooled budget.
    one_each = (row(0, 1, axis='x'), row(0, -1, axis='y'))
    axes = call(rr=one_each, ee={'x': F(1, 2), 'y': F(1, 2)}, nn=1)
    check('same sample separate axes allowed', axes['excluded'])
    check('both axis support terms retained', axes['separate_axis_noise_squared'] == {'x': F(1, 4), 'y': F(1, 4)})
    check('radical boundary survives', not k._strict_radical_sum(F(3), F(1), F(4)))
    check('radical strict gate', k._strict_radical_sum(F(31, 10), F(1), F(4)))
    check('first squaring sign protected', not k._strict_radical_sum(F(-4), F(1), F(4)))
    check('second squaring sign protected', not k._strict_radical_sum(F(1), F(1), F(4)))
    check('independent budgets not replaced by square-sum', not k._strict_radical_sum(F(3, 2), F(1), F(1)))
    boundary_eta = {'x': F(1, 11), 'y': F(0)}
    bc = call(ee=boundary_eta)
    check('shared RMS equality survives', bc['weighted_lower']**2 == bc['separate_axis_noise_squared']['x'] and not bc['excluded'])
    # Missing hypotheses, uncertain signs, zero branches and singleton coordinates.
    for name in k.REQUIRED:
        bad = deepcopy(rows);bad[0]['declarations'].pop(name)
        result = call(rr=bad)
        check('missing '+name+' unresolved', not result['excluded'] and not result['all_weighted_rows_ready'])
    bad = deepcopy(rows);bad[0]['delta'] = model((((0,), F(1, 10)),))
    check('unknown sign branch unresolved', not call(rr=bad)['all_weighted_rows_ready'])
    check('zero increment both signs survive', all(not call(rr=(row(0, sign, delta=constant(0),
        ref=(constant(2),)+(constant(0),)*4),), ww=(1,))['excluded'] for sign in (-1, 1)))
    singles = tuple((F(lo), F(lo)) for lo, hi in zbox)
    check('singleton affine hardware retained', len(call(zz=singles)['corners']) == 16)
    # Ratio bands including the root's independent forthcoming flat-reference premise.
    ratio = tuple(dict(r, band=('ratio', F(13, 8))) for r in rows)
    rc = call(rr=ratio, terminal_cap='terminal15')
    check('automatic-flat derivative arithmetic', rc['row_checks'][0]['derivative_floor'] == F(1173, 88000)*50)
    check('ratio reference band independently enclosed', all(r['reference_in_band_by_enclosure'] for r in rc['row_checks']))
    loose = deepcopy(ratio)
    for r in loose:
        r['reference'][0]['remainder'] = (-1000, 1000)
        r['declarations']['reference_band_on_compatible_subset'] = True
    lc = call(rr=loose, terminal_cap='terminal15')
    check('compatible-subset band declaration accepted only conditionally', lc['all_weighted_rows_ready'] and lc['source_binding_verified'] is False)
    for r in loose:r['declarations'].pop('reference_band_on_compatible_subset')
    check('missing reference band cannot create minorant', not call(rr=loose, terminal_cap='terminal15')['all_weighted_rows_ready'])
    check('nonpositive derivative band unresolved', not call(rr=tuple(dict(r, band=('ratio', 2)) for r in rows))['excluded'])
    check('target allowance outside band unresolved', not call(ee={'x': 2, 'y': 0})['excluded'])
    # Reference outside band, with no blanket global monotonicity claim.
    def const_ref(value):return (constant(value),)+(constant(0),)*4
    high = row(0, 1, ref=const_ref(30))
    hc = call(rr=(high,), ww=(0,))
    check('outside high reference gives guard-only exclusion', hc['reason'] == 'outside_band_order')
    check('outside reference need not be in derivative band', not hc['row_checks'][0]['reference_in_band_by_enclosure'])
    inward = deepcopy(high);inward['delta'] = constant(F(-1, 10));inward['sign'] = -1
    check('outside inward move remains unresolved', not call(rr=(inward,), ww=(0,))['excluded'])
    low = row(0, -1, ref=const_ref(-30))
    check('reflected outside guard', call(rr=(low,), ww=(0,))['excluded'])
    point = row(0, 1, delta=constant(0), ref=const_ref(3))
    pe = {'x': F(1, 2), 'y': 0}
    check('boundary reference with zero increment retained', not call(rr=(point,), ww=(0,), ee=pe, nn=4)['excluded'])
    point['delta'] = constant(F(1, 10))
    check('boundary reference strict outward increment excluded', call(rr=(point,), ww=(0,), ee=pe, nn=4)['excluded'])
    point['delta'] = model((), (0, F(1, 10)))
    check('boundary zero-included increment retained', not call(rr=(point,), ww=(0,), ee=pe, nn=4)['excluded'])
    # Free C1 counterexample: F(s)=s on [-1,1], F(s)=2-1/s beyond1.
    check('in-band derivative cannot give unconditional residual bound', F(2)-1/F(3) < F(3))
    # Free C1 piece: F(1+t)=1+t-t²/4 for 0<=t<=3. It stays above1
    # after crossing, while derivative becomes negative at t>2.
    check('outside band nonmonotonicity compatible with order gate',
          all(1+t-t*t/4 >= 1 for t in (F(0), F(1), F(2), F(5, 2), F(3))) and 1-F(5, 2)/2 < 0)
    # Context, arithmetic and malformed witness controls.
    for field in ('max_rows', 'max_total_terms', 'max_degree'):
        result = call(**{field: 0})
        check(field+' cap preserves cell', result['status'] == 'unresolved' and result['corners'] is None)
    check('duplicate residual rejected', refuses(lambda: call(rr=(rows[0], rows[0]))))
    check('negative weight rejected', refuses(lambda: call(ww=(1, -1))))
    check('float threshold rejected', refuses(lambda: call(ee={'x': .1, 'y': 0})))
    check('Boolean sign rejected', refuses(lambda: call(rr=(dict(rows[0], sign=True), rows[1]))))
    check('Boolean sample index rejected', refuses(lambda: call(rr=(dict(rows[0], sample=False), rows[1]))))
    malformed = deepcopy(rows);malformed[0]['declarations']['reference_admissible'] = 1
    check('integer declaration rejected', refuses(lambda: call(rr=malformed)))
    check('incomplete affine box rejected', refuses(lambda: call(zz=zbox[:3])))
    check('zero distance rejected', refuses(lambda: call(zz=((0, 200),)+zbox[1:])))
    check('sample outside original clock rejected', refuses(lambda: call(nn=100)))
    tampered = deepcopy(cert);tampered['weighted_lower'] += 1
    check('corrupt lower rejected', not k.verify_reference_face_certificate(qbox, zbox, rows, (1, 1), eta, 200, tampered,
        context={'fixture': 'free-fourteen-plus-four'}))
    tampered = deepcopy(cert);tampered['all_four_affine_coordinates_shared'] = 1
    check('Boolean integer certificate alias rejected', not k.verify_reference_face_certificate(qbox, zbox, rows, (1, 1), eta, 200, tampered,
        context={'fixture': 'free-fourteen-plus-four'}))
    check('foreign caller context rejected', not k.verify_reference_face_certificate(qbox, zbox, rows, (1, 1), eta, 200, cert, context={'fixture': 'foreign'}))
    check('changed row order rejected', not k.verify_reference_face_certificate(qbox, zbox, rows[::-1], (1, 1), eta, 200, cert,
        context={'fixture': 'free-fourteen-plus-four'}))
    check('changed nonlinear box rejected', not k.verify_reference_face_certificate(((0, 1),)+qbox[1:], zbox, rows, (1, 1), eta, 200, cert,
        context={'fixture': 'free-fourteen-plus-four'}))
    check('changed RMS budget rejected', not k.verify_reference_face_certificate(qbox, zbox, rows, (1, 1), {'x': 0, 'y': 0}, 200, cert,
        context={'fixture': 'free-fourteen-plus-four'}))
    source_paths = (
        'risley_lattice/reference_face_terminal_v17_2026_09_27.py',
        'paper/REFERENCE_FACE_TERMINAL_V17_2026_09_27.md',
        'experiments/reference_face_terminal_v17_2026_09_27.py',
        'risley_lattice/partial_generator_catalog_v14_2026_09_27.py',
        'paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md',
        'paper/JOINT_CORNER_WEIGHTS_V15_2026_09_27.md',
        'paper/MONOTONE_SAMPLE_TRANSPORT_V16_2026_09_27.md')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        source_sha256={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths},
        generic_response_probes=probes, in_band_comparisons=in_band_probes,
        signed_remainder_corner_probes=probes2,
        decisive_generic_lower='20/11', decisive_generic_noise_upper='1',
        original_sample_count=200, nonlinear_coordinates_retained=14,
        affine_coordinates_retained=4, affine_corner_count=16,
        threshold_only=True, unconditional_residual_bound_proved=False,
        source_provenance_verified=False, source_adapter_implemented=False,
        original_cover_integrated=False, full18_recovery_proved=False,
        optical_states=0, optical_records=0, optical_expression_evaluations=0,
        optical_derivative_boxes=0, optical_forward_calls=0,
        rotor_expression_evaluations=0, observations_instantiated=0)
    path = ROOT/'experiments/results/universal_attack_2026_09_27/reference_face_terminal_v17.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('status', 'check_count', 'generic_response_probes', 'signed_remainder_corner_probes')}))


if __name__ == '__main__':main()
