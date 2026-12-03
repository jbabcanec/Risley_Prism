"""Unrelated exact algebra controls only; no optical values or APIs."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import affine_rms_profile_v23_2026_09_27 as k


def main():
    checks = []
    def check(name, condition):
        assert bool(condition), name
        checks.append(name)
    def refuses(call):
        try:
            call(); return False
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
            return True
    identity = tuple(tuple(int(i == j) for j in range(4)) for i in range(4))
    box = ((-2, 2),)*4
    p = k.affine_rms_problem(identity+identity, (-1,)*4+(1,)*4, box,
        (0,)*4+(1,)*4, sample_count=4, axis_rms=(F(1,2), F(1,2)))
    for a in (0, 1):
        weights = tuple(F(int(a == j)) for j in (0, 1))
        c = k.solve_affine_rms(p, axis_weights=weights)['certificate']
        check('axis '+str(a)+' alone has exact zero minimum', c['minimum'] == 0 and not c['affine_relaxation_excluded'])
        check('axis '+str(a)+' optimum does not falsely prove joint compatibility', not c['affine_witness_compatible'])
    weights = (F(1,2), F(1,2))
    solution = k.solve_affine_rms(p, axis_weights=weights)
    c = solution['certificate']
    check('shared four-coordinate exact RMS profile equals4', c['minimum'] == 4 and c['affine_point'] == (0,)*4)
    check('joint profile excludes despite both individual axis fits', c['affine_relaxation_excluded'])
    check('same original axis budget gives weighted allowance1', c['weighted_noise_budget'] == 1)
    check('independent necessary per-row noise rectangles still survive', all(abs(y) <= 1 for y in p['rhs']))
    check('fresh actual-row KKT replay passes', k.verify_affine_rms(p, c, axis_weights=weights))
    search = k.search_axis_weights(p)
    check('automatic shared axis selection finds strict incompatibility', search['status'] == 'affine_relaxation_excluded' and search['certificate']['axis_weights'] == weights)
    check('zero proposal budget remains unresolved', k.search_axis_weights(p, max_profiles=0)['status'] == 'unresolved')
    check('two endpoint axis weights do not falsely imply feasibility', k.search_axis_weights(p, max_denominator=1)['status'] == 'unresolved')

    boundary = k.affine_rms_problem(identity+identity, p['rhs'], box, p['axes'], sample_count=4, axis_rms=(1, 1))
    bc = k.solve_affine_rms(boundary, axis_weights=weights)['certificate']
    check('attained RMS boundary survives', not bc['affine_relaxation_excluded'] and bc['affine_witness_compatible'])
    check('noise cannot drift on proof replay', not k.verify_affine_rms(boundary, c, axis_weights=weights))
    sparse = k.affine_rms_problem(((0,0,0,0),), (1,), box, (0,), sample_count=4, axis_rms=(F(1,2),0))
    sc = k.solve_affine_rms(sparse, axis_weights=(1,0))['certificate']
    check('sparse rows retain originalN noise and equality', sc['minimum'] == sc['weighted_noise_budget'] == 1 and not sc['affine_relaxation_excluded'])
    tiny = k.affine_rms_problem(((0,0,0,0),), (1,), box, (0,), sample_count=1, axis_rms=(F(1,2),0))
    check('different declared original sample count changes valid budget', k.solve_affine_rms(tiny, axis_weights=(1,0))['affine_relaxation_excluded'])

    # Independent diagonal clipping oracle covers interior, boundary and zero columns.
    probes = 0
    for targets in product((F(-3), F(-1,3), F(1,2), F(4)), repeat=4):
        pp = k.affine_rms_problem(identity, targets, ((-1,1),)*4, (0,0,1,1),
            sample_count=2, axis_rms=(0,0))
        cc = k.solve_affine_rms(pp)['certificate']
        expected = tuple(max(F(-1), min(F(1), t)) for t in targets)
        value = sum((x-t)**2 for x,t in zip(expected,targets))
        assert cc['normalized_point'] == expected and cc['minimum'] == value
        assert k.verify_affine_rms(pp, cc)
        probes += 1
    check('256 exact independent diagonal box minima agree', probes == 256)

    # A dense positive-definite problem constructed from a prescribed noncentral optimum.
    A = ((1,2,0,1),(0,1,1,-1),(1,0,2,0),(2,1,1,1),(1,-1,0,2))
    x = (F(1), F(-1), F(1,3), F(-2,5))
    # First4 rows invertible; choose exact residual to give gradient(-2,4,0,0).
    import sympy as sp
    AT = sp.Matrix(A[:4]).T
    residual4 = tuple(F(v) for v in AT.inv()*sp.Matrix((-1,2,0,0)))
    rhs = tuple(sum(F(a)*v for a,v in zip(row,x))-r for row,r in zip(A,residual4+(F(0),)))
    dense = k.affine_rms_problem(A, rhs, ((-1,1),)*4, (0,1,0,1,0),sample_count=3,axis_rms=(0,0))
    dc = k.certify_affine_rms(dense, (1,1), x)
    check('dense off-diagonal KKT has exact nonzero endpoint multipliers', dc['upper_multipliers'] == (2,0,0,0) and dc['lower_multipliers'] == (0,4,0,0))
    check('independent dense construction matches face oracle', k.solve_affine_rms(dense)['certificate'] == dc)
    check('false free stationarity is refused', refuses(lambda:k.certify_affine_rms(dense,(1,1),(1,-1,0,0))))
    check('wrong active gradient sign is refused', refuses(lambda:k.certify_affine_rms(dense,(1,1),(-1,1,F(1,3),F(-2,5)))))

    # Rank-one minimizer lies on a whole affine set. No pseudoinverse is used.
    rankone = k.affine_rms_problem(((1,1,1,1),(2,2,2,2)), (1,3), ((-1,1),)*4,
                                 (0,1), sample_count=1, axis_rms=(0,0))
    rc = k.solve_affine_rms(rankone)['certificate']
    check('rank-one changing-rank profile exact1/5', rc['minimum'] == F(1,5) and sum(rc['affine_point']) == F(7,5))
    check('rank-one optimum reaches independent free face', sum(abs(v)<1 for v in rc['normalized_point']) == 1)
    zero = k.affine_rms_problem(((0,0,0,0),), (0,), ((-1,1),)*4, (0,),sample_count=1,axis_rms=(0,0))
    zc = k.solve_affine_rms(zero)['certificate']
    check('rank-zero and zero noise retain exact compatible fiber', zc['minimum'] == 0 and zc['affine_witness_compatible'])
    singleton = k.affine_rms_problem(identity, (3,4,5,6), ((3,3),(4,4),(5,5),(6,6)), (0,0,1,1),sample_count=2,axis_rms=(0,0))
    tc = k.solve_affine_rms(singleton)['certificate']
    check('all four singleton affine coordinates remain retained', tc['affine_point'] == (3,4,5,6) and tc['minimum'] == 0)
    check('absent weighted axis does not imply actual compatibility', not k.solve_affine_rms(tiny,axis_weights=(0,1))['certificate']['affine_witness_compatible'])

    # Ridge dual is the exact source-compiler formula; compare by independent Sympy.
    ridge_probes = 0
    for pp in (p,dense,rankone,zero,singleton):
        for delta in (F(1,3), F(1,100), F(1,10000)):
            cc = k.solve_affine_rms(pp,axis_weights=weights,ridge=delta)['certificate']
            dd = k.quadratic_data(pp,weights,delta)
            H = sp.Matrix(dd['regularized_gram']); v = sp.Matrix(cc['shifted_linear'])
            raw = F(dd['constant']-sum(cc['upper_multipliers'])-sum(cc['lower_multipliers'])-4*delta-(v.T*H.inv()*v)[0])
            exact = k.solve_affine_rms(pp,axis_weights=weights)['certificate']['minimum']
            assert raw == cc['raw_profile_lower_bound'] and raw <= exact <= cc['profile_upper_bound']
            assert exact-raw <= 4*delta
            block = H.row_join(v).col_join(v.T.row_join(sp.Matrix([[dd['constant']-sum(cc['upper_multipliers'])-sum(cc['lower_multipliers'])-4*delta-dd['weighted_noise_budget']]])))
            assert F(block.det()/H.det()) == raw-dd['weighted_noise_budget']
            assert k.verify_affine_rms(pp,cc,axis_weights=weights,ridge=delta)
            ridge_probes += 1
    check('15 independent inverse and five-by-five determinant identities agree', ridge_probes == 15)
    ridgezero = k.solve_affine_rms(zero,ridge=F(1,7))['certificate']
    check('negative raw ridge lower clips only after penalty removal', ridgezero['raw_profile_lower_bound'] == -F(4,7) and ridgezero['profile_lower_bound'] == 0)
    check('ridge cannot drift on replay', not k.verify_affine_rms(zero,ridgezero))
    check('axis weights cannot drift on replay', not k.verify_affine_rms(p,c,axis_weights=(1,1)))

    check('zero face cap keeps whole problem unresolved', k.solve_affine_rms(p,max_faces=0)['certificate'] is None)
    check('partial rank-deficient search has no lower verdict', k.solve_affine_rms(rankone,max_faces=1)['profile_lower_bound'] is None)
    check('exact early KKT is valid before exhaustive enumeration', solution['faces_visited'] == 1)
    check('rational arithmetic cap remains unresolved', k.solve_affine_rms(dense,max_rational_bits=1)['status'] == 'unresolved')
    check('invalid face cap is refused', refuses(lambda:k.solve_affine_rms(p,max_faces=82)))
    check('negative ridge is refused', refuses(lambda:k.solve_affine_rms(p,ridge=-1)))
    check('zero/negative weights are refused', refuses(lambda:k.solve_affine_rms(p,axis_weights=(0,0))) and refuses(lambda:k.solve_affine_rms(p,axis_weights=(-1,2))))
    check('floating inputs are refused', refuses(lambda:k.affine_rms_problem(((1.,0,0,0),),(0,),box,(0,),sample_count=1,axis_rms=(0,0))))
    check('boolean axis cannot masquerade as integer', refuses(lambda:k.affine_rms_problem(((1,0,0,0),),(0,),box,(True,),sample_count=1,axis_rms=(0,0))))
    check('negative allowance is refused', refuses(lambda:k.affine_rms_problem(((1,0,0,0),),(0,),box,(0,),sample_count=1,axis_rms=(-1,0))))
    check('duplicate actual row association is refused', refuses(lambda:k.affine_rms_problem(identity+identity,p['rhs'],box,p['axes'],sample_count=4,axis_rms=(0,0),row_ids=('a',)*8)))
    check('more selected rows than original count is refused', refuses(lambda:k.affine_rms_problem(identity+identity,p['rhs'],box,p['axes'],sample_count=3,axis_rms=(0,0))))
    check('out-of-cube KKT witness is refused', refuses(lambda:k.certify_affine_rms(p,weights,(2,0,0,0))))
    corrupt = deepcopy(c); corrupt['profile_lower_bound'] += 1
    check('claimed stronger bound fails fresh replay', not k.verify_affine_rms(p,corrupt,axis_weights=weights))
    corrupt = deepcopy(c); corrupt['source_binding_verified'] = True
    check('source claim cannot be promoted through generic replay', not k.verify_affine_rms(p,corrupt,axis_weights=weights))
    corrupt = deepcopy(c); corrupt['physical_existence_proved'] = 0
    check('typed boolean alias fails canonical replay', not k.verify_affine_rms(p,corrupt,axis_weights=weights))
    corrupt = deepcopy(p); corrupt['rhs'] = tuple(v+1 for v in p['rhs'])
    check('actual row mutation invalidates context', refuses(lambda:k.solve_affine_rms(corrupt)))
    corrupt = deepcopy(p); corrupt['source_binding_verified'] = True
    check('generic problem provenance is freshly enforced', refuses(lambda:k.solve_affine_rms(corrupt)))
    check('all full box coordinates and rows stay in certificates', c['problem']['affine_box'] == p['affine_box'] and c['problem']['row_ids'] == p['row_ids'])
    check('no physical existence or actual optical exclusion claimed', not c['physical_existence_proved'] and not c['actual_optical_exclusion_proved'] and not c['source_binding_verified'])

    paths = ('risley_lattice/affine_rms_profile_v23_2026_09_27.py',
             'paper/AFFINE_RMS_PROFILE_V23_2026_09_27.md',
             'experiments/affine_rms_profile_v23_2026_09_27.py',
             'paper/AFFINE_FIBER_PROFILE_2026_09_27.md',
             'paper/AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md',
             'risley_lattice/partial_generator_catalog_v14_2026_09_27.py')
    report = dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={s:sha256((ROOT/s).read_bytes()).hexdigest() for s in paths},
        independent_diagonal_minima=probes, independent_ridge_determinant_comparisons=ridge_probes,
        rank_assumption_required=False, exact_fixed_affine_profile_proved=True,
        original_separate_axis_rms_budget=True, rational_axis_weight_completeness_proved=True,
        regularized_box_loss_upper='4*delta', fixed_coefficient_generic_only=True,
        source_binding_verified=False, actual_optical_exclusion_proved=False,
        full18_recovery_proved=False, physical_existence_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0)
    destination = ROOT/'experiments/results/universal_attack_2026_09_27/affine_rms_profile_v23.json'
    destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],check_count=report['check_count'],report=str(destination))))


if __name__ == '__main__':
    main()
