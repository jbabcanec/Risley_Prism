"""Exact expanded constant-family controls; no optimizer or optical case jobs."""
import argparse
from decimal import Decimal
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from risley_lattice import constant_scan_bound as bound
from risley_lattice import exact_prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('constant_scan_controls_v2.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve earlier evidence: '+str(args.output))
    started, checks, proofs = time.monotonic(), [], []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def reject(name, call):
        try:
            call()
        except (ValueError, TypeError):
            checks.append(name)
        else:
            raise AssertionError('Accepted '+name)

    def run(name, record, eta, expected, **kwargs):
        proof = bound.constant_scan_bound(record, eta, **kwargs)
        check(name, proof['status'] == expected)
        check(name+' original all18 scope', proof['original_prior'] and proof['unknown_coordinates'] == 18
              and proof['endpoints_are_witnesses_not_prior_restrictions'])
        check(name+' no numerical/search calls', proof['numerical_optimizer_calls'] == proof['smt_calls']
              == proof['optical_forward_calls'] == 0 and proof['no_case_search'])
        proofs.append(dict(name=name, result=proof))
        return proof

    proof = run('new reachable nonzero beam constant', [[100,-100],[100,-100]], 0, 'NOT_RECOVERABLE')
    hlo, hhi = map(lambda p: Q(*p), proof['range_certificate']['H_interval_exact'])
    check('range expands beyond original source square', Q(118) < hlo < hhi < Q(119))
    check('binary64 glass bound preserved', Q(*proof['range_certificate']['n_min_exact']) == Q.from_float(1.3)
          and Q(*proof['range_certificate']['n_min_exact']) != Q(13,10))
    check('sharp zero threshold resolved', proof['eta_min_interval_exact'] == [[0,1],[0,1]])
    check('both source endpoints nonzero', [Q(*p['value']) for p in proof['endpoint_parameters_exact'][0][16:]] == [5,-5])
    check('native speed separation exactly seven', proof['native_separation_exact'] == [7,1])
    check('native minimax floor exactly 3.5', proof['native_minimax_floor_exact'] == [7,2])

    # Exact polynomial isolators are checked independently of the compiler's
    # Boolean fields. The unsquared branch guard makes this root reversible.
    for axis in (14,15):
        slope = proof['endpoint_parameters_exact'][0][axis]['slope']
        poly = [Q(*p) for p in slope['positive_root_polynomial_ascending_exact']]
        lo, hi = [Q(*p) for p in slope['positive_root_isolating_interval_exact']]
        c = Q(*slope['C_exact'])
        check('witness root isolation '+str(axis), exact_prior.sturm_root_count(poly,lo,hi) == 1)
        check('witness squaring guard '+str(axis), 0 < lo < hi == c/236)
        check('witness strict opposite endpoint signs '+str(axis), exact_prior._evaluate(poly,lo) > 0
              and exact_prior._evaluate(poly,hi) < 0)
        check('witness cap via monotone range '+str(axis), c <= hlo-5)

    nonbinary = [[Q(299,3), Decimal('-33.3')],[Q(301,3), Decimal('-33.3')]]
    p = run('nonbinary exact closed threshold', nonbinary, Q(1,3), 'NOT_RECOVERABLE')
    check('nonbinary observations preserved', p['input_binding']['observations_exact'][0] == [[299,3],[-333,10]])
    check('nonbinary threshold exact', p['eta_min_exact'] == [1,3])
    run('strictly below constant-family threshold', nonbinary, Q(1,3)-Q(1,10**30), 'OUTSIDE_CERTIFIED_REGIME')
    run('at both separation equalities not impossible', [[100,100]], 0, 'OUTSIDE_CERTIFIED_REGIME', tolerance=Q(18))
    run('just below phase separation equality impossible', [[100,100]], 0, 'NOT_RECOVERABLE', tolerance=Q(18)-Q(1,10**30))
    tolerances = [Q(1,1000)]*18
    tolerances[0], tolerances[6] = Q(7,2), Q(18)
    run('anisotropic exact equalities remain allowed', [[100,100]], 0, 'OUTSIDE_CERTIFIED_REGIME', tolerance=tolerances)
    tolerances[6] -= Q(1,10**30)
    p = run('anisotropic phase floor decides', [[100,100]], 0, 'NOT_RECOVERABLE', tolerance=tolerances)
    check('phase is the qualifying coordinate', p['separating_coordinates'] == ['ay1'] and p['native_minimax_floor_exact'] == [18,1])
    check('all native tolerance inputs bound exactly', p['input_binding']['tolerance_exact'] == [bound._pair(q) for q in tolerances])
    check('phase witness separation is full prior width', p['native_coordinate_separations_exact'][6] == [36,1])
    p = run('zero-slope rational source', [[Q(1,3),Q(-5)]], 0, 'NOT_RECOVERABLE')
    check('rational source exact', p['endpoint_parameters_exact'][0][16]['value'] == [1,3])
    check('source branch zero native beam', all(p['endpoint_parameters_exact'][0][j]['value'] == [0,1] for j in (14,15)))

    p = bound.certify_constant_scan_regime([[200,-200]])
    eta_lo, eta_hi = [Q(*q) for q in p['eta_min_interval_exact']]
    check('range clipping gives actual threshold enclosure', eta_lo == 200-hhi and eta_hi == 200-hlo)
    check('irrational threshold not called exactly resolved', not p['threshold_exactly_resolved'])
    run('outer constant threshold closed', [[200,-200]], eta_hi, 'NOT_RECOVERABLE')
    run('lower enclosure rules out this family only', [[200,-200]], eta_lo-Q(1,10**40), 'OUTSIDE_CERTIFIED_REGIME')
    run('interval uncertainty remains undecided', [[200,-200]], (eta_lo+eta_hi)/2, 'OUTSIDE_CERTIFIED_REGIME')
    run('attainable conservative endpoint', [[hlo,-hlo]], 0, 'NOT_RECOVERABLE')
    p = run('spread dominant endpoint', [[-200,0],[200,0]], 200, 'NOT_RECOVERABLE')
    check('spread exact despite irrational H', p['eta_min_interval_exact'] == [[200,1],[200,1]])

    large = 2**53+1
    p = bound.certify_constant_scan_regime([[large,0.0]])
    check('mixed Python integer preserved before float conversion', p['input_binding']['observations_exact'][0][0] == [large,1])
    check('mixed integer threshold exact', Q(*p['eta_min_exact']) == large-hlo)
    extended = np.longdouble(1)+np.finfo(np.longdouble).eps
    p = bound.certify_constant_scan_regime([[extended,0]])
    check('extended floating input exact ratio preserved', Q(*p['input_binding']['observations_exact'][0][0]) == Q(*extended.as_integer_ratio()))
    huge = 10**400
    p = run('extreme rational record uses exact comparisons', [[huge,-huge]], huge, 'NOT_RECOVERABLE')
    check('overflowing display is omitted', p['eta_min_display'] is None)
    check('extreme exact residual retained', Q(*p['eta_min_exact']) == huge-hlo)

    # Integer root arithmetic: verify containment directly by squaring, including
    # exact roots and positive values below one. No libm oracle is involved.
    for q in (Q(0),Q(1),Q(2),Q(1,3),Q(1,10**40),Q(10**50,7)):
        lo,hi = bound._sqrt_bounds(q,96)
        check('exact square-root enclosure '+str(q), lo*lo <= q <= hi*hi and hi-lo <= Q(1,2**96))
    _, n, l16, u16, _ = bound._range_certificate(16)
    _, _, l96, u96, _ = bound._range_certificate(96)
    check('range precision refinement containment', l16 <= l96 <= u96 <= u16)
    check('96-bit range width bounded', u96-l96 <= Q(4,2**96))
    # Exact flat-slab Snell identities, tested at representative rational slopes
    # across the entire allowed range; guards also follow algebraically for all b.
    for b in (Q(0),Q(1,10),Q(-1,3),Q(46,100)):
        r2 = n*n+(n*n-1)*b*b
        air_sin2 = b*b/(1+b*b)
        glass_sin2 = b*b/(r2+b*b)
        check('flat slab restores exact air sine '+str(b), n*n*glass_sin2 == air_sin2)
        check('flat physical guards '+str(b), r2 >= n*n > 1 and 1-air_sin2 > 0 and 1-glass_sin2 > 0)
    check('source air gap transport coefficient', 6+2*15+200 == 236)
    check('three internal thickness coefficient', 3*3 == 9)

    for value in (True, float('nan'), float('inf'), complex(1,2), '1'):
        reject('invalid observation '+repr(value), lambda value=value: bound.constant_scan_bound([[value,0]],0))
    for value in ([], [1,2], [[1]], [[1,2,3]], [[1,2],[3]]):
        reject('invalid shape '+repr(value), lambda value=value: bound.constant_scan_bound(value,0))
    for value in (-1,True,float('inf')):
        reject('invalid noise '+repr(value), lambda value=value: bound.constant_scan_bound([[0,0]],value))
    for value in (0,-1,True):
        reject('invalid tolerance '+repr(value), lambda value=value: bound.constant_scan_bound([[0,0]],0,value))
    for value in ([1]*17,[1]*19,[[1]*18],[1]*17+[False]):
        reject('invalid vector tolerance '+repr(value), lambda value=value: bound.constant_scan_bound([[0,0]],0,value))
    for value in (15,1025,True,32.5):
        reject('invalid arithmetic precision '+repr(value), lambda value=value: bound.constant_scan_bound([[0,0]],0,precision_bits=value))
    report = dict(status='PASS', checks=checks, check_count=len(checks), results=proofs,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(bound.__file__),Path(exact_prior.__file__),Path(__file__).resolve())},
        optical_solver_calls=0, numerical_optimization_calls=0, smt_calls=0,
        seconds=time.monotonic()-started)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2)
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=report['seconds'],output=str(args.output))))


if __name__ == '__main__':
    main()
