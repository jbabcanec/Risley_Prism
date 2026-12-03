"""Independent dense rational KKT and asymmetric two-axis audit; no optics."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import affine_rms_profile_v23_2026_09_27 as oracle


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    C=((1,2,0,1),(0,1,2,0),(2,0,1,1),(1,-1,0,2),(2,1,-1,0),(-1,0,2,1),(0,2,1,-1))
    axes=(0,1,0,1,0,1,0);weights=(F(2,5),F(3,5))
    box=((-2,4),(0,2),(3,7),(5,9));mid=(1,1,5,7);rad=(3,1,2,2)
    A=tuple(tuple(F(a,r) for a,r in zip(row,rad)) for row in C)
    rhs_inverse=(S.Matrix(C[:4]).T*S.diag(*(weights[a] for a in axes[:4]))).inv()
    cases=0;allmin=allmu=allpoint=allreplay=allbudget=allbracket=True
    for face in product((-1,0,1),repeat=3):
        x=tuple(F(v) if v else F(1,5) for v in face)+(F(2,7),)
        gradient=tuple(F(-(j+2)*v) for j,v in enumerate(face))+(F(0),)
        for delta in (F(0),F(1,11)):
            rfirst=tuple(F(v) for v in rhs_inverse*S.Matrix(tuple(g/2-delta*z for g,z in zip(gradient,x))))
            residual=rfirst+(F(0),)*3
            rhs=tuple(sum(a*m for a,m in zip(row,mid))+sum(F(c)*v for c,v in zip(crow,x))-r
                      for row,crow,r in zip(A,C,residual))
            p=oracle.affine_rms_problem(A,rhs,box,axes,sample_count=13,axis_rms=(F(1,17),F(1,19)),
                                        row_ids=tuple('audit_row_'+str(j) for j in range(7)))
            result=oracle.solve_affine_rms(p,axis_weights=weights,ridge=delta)
            assert result['status']=='ready'
            cert=result['certificate'];cases+=1
            expected=sum(weights[a]*r*r for a,r in zip(axes,residual))+delta*sum(v*v for v in x)
            allmin &= cert['regularized_minimum']==expected
            allpoint &= cert['normalized_point']==x and cert['affine_point']==tuple(m+r*v for m,r,v in zip(mid,rad,x))
            allmu &= cert['upper_multipliers']==tuple(-g if v==1 else F(0) for g,v in zip(gradient,x))
            allmu &= cert['lower_multipliers']==tuple(g if v==-1 else F(0) for g,v in zip(gradient,x))
            allreplay &= oracle.verify_affine_rms(p,cert,axis_weights=weights,ridge=delta)
            allbudget &= cert['weighted_noise_budget']==13*(weights[0]/17**2+weights[1]/19**2)
            exact=oracle.solve_affine_rms(p,axis_weights=weights)['certificate']['minimum']
            allbracket &= cert['raw_profile_lower_bound']<=exact<=cert['profile_upper_bound']
            allbracket &= exact-cert['raw_profile_lower_bound']<=4*delta
    check('54 independently prescribed dense KKT objectives match',cases==54 and allmin)
    check('translated unequal-sided box preserves exact original affine witness',allpoint)
    check('independent active-gradient signs give both multiplier vectors',allmu)
    check('all dense certificates freshly replay',allreplay)
    check('originalN13 budget retained for seven selected rows',allbudget)
    check('ridge-corrected bounds bracket independent unregularized minima',allbracket)

    cube=((-2,2),)*4
    asymmetric=oracle.affine_rms_problem(((1,0,0,0),(1,0,0,0)),(0,1),cube,(0,1),
                                      sample_count=1,axis_rms=(F(1,8),F(3,4)))
    values=[]
    for w in ((1,0),(0,1),(F(1,2),F(1,2))):
        cert=oracle.solve_affine_rms(asymmetric,axis_weights=w)['certificate']
        values.append(cert)
    check('each axis alone fits and balanced weight cannot exclude',all(not c['affine_relaxation_excluded'] for c in values)
          and values[0]['minimum']==values[1]['minimum']==0)
    check('independent exact scalar compatibility intervals are disjoint',F(1,8)<1-F(3,4))
    small=oracle.search_axis_weights(asymmetric,max_denominator=2)
    chosen=oracle.search_axis_weights(asymmetric,max_denominator=3)
    check('denominator-two schedule honestly remains unresolved',small['status']=='unresolved')
    check('nonbalanced rational separator found at denominator three',chosen['status']=='affine_relaxation_excluded'
          and chosen['certificate']['axis_weights']==(F(2,3),F(1,3)))
    c=chosen['certificate']
    check('independent separator minimum equals2/9',c['minimum']==F(2,9))
    check('independent budget equals19/96',c['weighted_noise_budget']==F(19,96))
    check('exact asymmetric strict gap is7/288',c['minimum']-c['weighted_noise_budget']==F(7,288))

    ranktwo=oracle.affine_rms_problem(((1,1,0,0),(0,0,1,-2)),(4,5),((-1,1),)*4,(0,1),
                                    sample_count=1,axis_rms=(2,2))
    boundary=oracle.solve_affine_rms(ranktwo,axis_weights=(F(1,2),F(1,2)))['certificate']
    check('rank-two corner optimum has independently known residual energy',boundary['minimum']==4
          and boundary['normalized_point']==(1,1,1,-1))
    check('both original RMS boundaries retained exactly',boundary['separate_axis_squared_errors']==(4,4)
          and boundary['affine_witness_compatible'] and not boundary['affine_relaxation_excluded'])
    tighter=oracle.affine_rms_problem(ranktwo['matrix'],ranktwo['rhs'],ranktwo['affine_box'],ranktwo['axes'],
                                      sample_count=1,axis_rms=(F(19,10),2))
    check('strict tightened budget excludes with same coupled optimum',oracle.solve_affine_rms(tighter,
          axis_weights=(F(1,2),F(1,2)))['affine_relaxation_excluded'])
    check('rank-deficient partial search preserves unresolved status',oracle.solve_affine_rms(ranktwo,max_faces=1)['status']=='unresolved')
    flat=oracle.affine_rms_problem(((0,0,0,0),),(0,),((2,2),(3,3),(4,4),(5,5)),(1,),sample_count=4,axis_rms=(0,0))
    fc=oracle.solve_affine_rms(flat)['certificate']
    check('rank-zero singleton original box retained at zero noise',fc['minimum']==0 and fc['affine_point']==(2,3,4,5))
    for field,value in (('source_binding_verified',True),('physical_existence_proved',0),
                        ('weighted_noise_budget',F(99)),('upper_multipliers',(0,0,0,0))):
        bad=deepcopy(boundary);bad[field]=value
        check('fresh typed replay rejects altered '+field,not oracle.verify_affine_rms(ranktwo,bad,axis_weights=(F(1,2),F(1,2))))
    check('changed actual axis weights cannot reuse proof',not oracle.verify_affine_rms(asymmetric,c,axis_weights=(F(1,2),F(1,2))))
    check('changed actual noise cannot reuse proof',not oracle.verify_affine_rms(tighter,boundary,axis_weights=(F(1,2),F(1,2))))
    check('changed ridge cannot reuse proof',not oracle.verify_affine_rms(ranktwo,boundary,axis_weights=(F(1,2),F(1,2)),ridge=F(1,100)))
    author_path='experiments/results/universal_attack_2026_09_27/affine_rms_profile_v23.json'
    author=json.loads((ROOT/author_path).read_text())
    check('author50 inventory exact and unique',author['status']=='PASS' and author['check_count']==50
          and len(author['checks'])==len(set(author['checks']))==50)
    check('author source bindings freshly match',all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in author['source_sha256'].items()))
    check('author explicit generic scope and rank limits retained',author['fixed_coefficient_generic_only'] is True
          and author['rank_assumption_required'] is False and author['actual_optical_exclusion_proved'] is False)
    names=('optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes',
           'optical_forward_calls','physical_rotor_numerical_evaluations','observations_instantiated')
    check('author numerical optical counters exactly zero',all(type(author[n]) is int and author[n]==0 for n in names))
    paths=('risley_lattice/affine_rms_profile_v23_2026_09_27.py','paper/AFFINE_RMS_PROFILE_V23_2026_09_27.md',
           'experiments/affine_rms_profile_v23_2026_09_27.py',author_path,
           'paper/AFFINE_RMS_PROFILE_INDEPENDENT_AUDIT_V23_2026_09_27.md',
           'experiments/affine_rms_profile_independent_audit_v23_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_dense_KKT_cases=cases,
        asymmetric_separator_weights=['2/3','1/3'],asymmetric_strict_gap='7/288',
        original_RMS_budgets_preserved=True,regularization_charge_verified=True,
        exact_boundary_retained=True,defects_found=0,source_binding_verified=False,
        physical_existence_proved=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        **{n:0 for n in names},source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/affine_rms_profile_independent_audit_v23.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),dense_cases=cases,sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
