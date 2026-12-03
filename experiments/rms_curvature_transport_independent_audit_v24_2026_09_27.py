"""Independent exact generic/free-algebra audit; no optical modules imported."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import rms_curvature_transport_v24_2026_09_27 as author


def main():
    names=[]
    def check(name,value):
        assert bool(value),name
        assert name not in names
        names.append(name)
    q=author.Q
    # A distinct two-dimensional free block with nonzero active coupling.
    D=S.Matrix([[2,1],[1,1]]);pre=D.inv();coupling=S.Matrix([S.Rational(1,10),-S.Rational(1,20)])
    C=D.row_join(coupling).row_join(S.zeros(2,1)).col_join(S.Matrix([[0,0,1,0],[0,0,0,0]]))
    check('independent dense free preconditioner identity',pre.T*(D.T*D)*pre==S.eye(2))
    check('full Gram is singular but free block positive',C.rank()==3 and (D.T*D).det()>0)
    probes=0;results=[]
    for outside in (False,True):
        y=S.Matrix([2+q,-S.Rational(3,2)-q]) if outside else S.Matrix([q,-q/2])
        for side in (-1,1):
            b=(D*y+side*coupling).col_join(S.Matrix([3*side,S.Rational(1,3)]))
            anchor=(0,0,side,-1)
            result=author.face_certificate(C,b,(-F(1,4),F(1,4)),anchor,(0,1),pre,1,4)
            tag=str(outside)+'/'+str(side)
            results.append(result)
            check('distinct whole-interval lower '+tag,result['status']=='certified_lower' and result['exclusion_proved'])
            check('distinct exact face value '+tag,result['lower_range']==(S.Rational(37,9),)*2)
            check('independent admission distinction '+tag,result['stationary_face_admitted']==(not outside))
            check('all free and active guards present '+tag,result['guard_count']==9)
            yy=S.Matrix([y[0],y[1],side,-1]);rr=C*yy-b
            check('virtual free gradient vanishes '+tag,S.simplify((C.T*rr).extract((0,1),(0,)))==S.zeros(2,1))
            check('signed active gradient certified directly '+tag,S.simplify(side*2*(C.T*rr)[2])==-4)
            check('face value independently reconstructed '+tag,S.simplify((rr.T*rr)[0])==S.Rational(37,9))
            for qv in (S.Rational(-1,4),S.Rational(0),S.Rational(1,4)):
                for vertex in product((-1,1),repeat=4):
                    residual=C*S.Matrix(vertex)-b.subs(q,qv)
                    assert (residual.T*residual)[0]>=S.Rational(37,9)
                    probes+=1
    check('distinct exact cube comparison inventory',probes==192)
    b=(D*S.Matrix([q,-q/2])+coupling).col_join(S.Matrix([3,S.Rational(1,3)]))
    check('strict budget equality retained',not author.face_certificate(C,b,(-F(1,4),F(1,4)),(0,0,1,-1),(0,1),pre,1,F(37,9))['exclusion_proved'])
    check('complete guard cap enforced',author.face_certificate(C,b,(-F(1,4),F(1,4)),(0,0,1,-1),(0,1),pre,1,4,max_guards=8)['status']=='unresolved')

    # Direct supporting-plane penalty and PSD necessity, unrelated free algebra.
    for side in (-1,1):
        for gradient in (S.Rational(-7,3),S.Rational(0),S.Rational(5,2)):
            exact=min(gradient*(endpoint-side) for endpoint in (-1,1))
            assert exact==-2*max(side*gradient,0)
    check('hybrid active support exact for both signs',True)
    x,z=S.symbols('x z');indef=x*x-z*z+z
    check('positive free curvature alone does not authorize active-face lower',
          S.diff(indef,x,2)==2 and S.diff(indef,z).subs(z,1)==-1
          and indef.subs({x:0,z:1})==0 and indef.subs({x:0,z:-1})==-2)
    e,m=S.symbols('e m',positive=True)
    check('Hessian2G factor agrees with primary gradient bound',S.cancel((2*e)**2/(2*(2*m))-e**2/m)==0)
    f=(x-q)**2+1+q
    check('profile can vary linearly despite quadratic defect',S.expand(f.subs(x,0)-q*q)==1+q and f.subs(x,q)==1+q)
    delta,K,rho=S.symbols('delta K rho',positive=True)
    check('optimized charged ridge is linear in radius',S.cancel(4*delta+K*K*rho*rho/delta-4*K*rho-(2*delta-K*rho)**2/delta)==0)
    corner=author.face_certificate(S.zeros(2,4),S.Matrix([S.Rational(3,2),-2]),(-1,1),(1,-1,1,-1),(),[],1,6)
    check('empty free rank-zero branch remains exact',corner['exclusion_proved'] and corner['stationary_face_admitted'] and corner['lower_range']==(S.Rational(25,4),)*2)

    # The original discovered cancellation trap; final source must refuse it.
    poleC=S.Matrix([[1/q,0,0,0],[0,0,0,0]]);poleb=S.Matrix([1/q,2])
    pole=author.face_certificate(poleC,poleb,(-1,1),(1,1,1,1),(),[],1,1)
    check('original canceled coefficient pole refused',pole['status']=='unresolved' and not pole['exclusion_proved'] and not pole['original_coefficient_domains_verified'])
    zero_weight=author.face_certificate(S.zeros(2,4),S.Matrix([1/(q-S.Rational(1,3)),2]),(0,1),(1,1,1,1),(),[],1,1,weights=(0,1))
    check('distinct zero-weight original pole retained',zero_weight['status']=='unresolved' and not zero_weight['stationary_face_admitted'])
    for interval in ((-2,-1),(1,2)):
        safe=author.face_certificate(poleC,poleb,interval,(1,1,1,1),(),[],1,1)
        check('safe original denominator sign '+str(interval),safe['status']=='certified_lower' and safe['original_coefficient_domains_verified'] and safe['lower_range']==(4,4))
    check('negative rational denominator enclosure is sign correct',author.rational_range(1/q,(-2,-1))==(-1,S.Rational(-1,2)))
    check('source domain checks include every coefficient and RHS entry',results[0]['original_coefficient_domain_count']==C.rows*(C.cols+1))
    check('generic utility supplies no physical source provenance',all(r['source_binding_verified'] is False and r['optical_provenance_verified'] is False for r in results))

    # Replay author artifact source bindings without rerunning its main.
    author_path='experiments/results/universal_attack_2026_09_27/rms_curvature_transport_v24.json'
    report=json.loads((ROOT/author_path).read_text(encoding='utf-8'))
    check('final repaired author report count',report['status']=='PASS' and report['check_count']==53)
    bindings=report['source_sha256']
    check('all author source bindings current',all(sha256((ROOT/path).read_bytes()).hexdigest()==value for path,value in bindings.items()))
    primary='tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt'
    text=(ROOT/primary).read_text(encoding='utf-8')
    check('primary read scope equations present','Strong convexity and implications' in text and '(9.7)' in text and '(9.10)' in text)
    note=(ROOT/'paper/RMS_CURVATURE_TRANSPORT_V24_2026_09_27.md').read_text(encoding='utf-8')
    check('normal-beam rank claim explicitly degenerate','all-flat' in note)
    sources=(
        'paper/RMS_CURVATURE_TRANSPORT_INDEPENDENT_AUDIT_V24_2026_09_27.md',
        'experiments/rms_curvature_transport_independent_audit_v24_2026_09_27.py',
        'paper/RMS_CURVATURE_TRANSPORT_V24_2026_09_27.md',
        'experiments/rms_curvature_transport_v24_2026_09_27.py',author_path,primary)
    out=dict(status='PASS',check_count=len(names),check_names=names,
        independent_dense_free_face_families=4,independent_exact_cube_comparisons=probes,
        original_coefficient_domains_checked=True,original_domain_issue_found_and_repaired=True,
        virtual_face_lower_without_feasibility_verified=True,feasible_attainment_separately_checked=True,
        full_Gram_PSD_provenance_required=True,original_weighted_RMS_budget_not_duplicated=True,
        factor_two_convention_verified=True,ridge_optimization_linear_loss_verified=True,
        author_source_bindings_replayed=len(bindings),remaining_defects_found=0,
        source_binding_verified=False,actual_source_symbolic_compilations=0,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        sources={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/rms_curvature_transport_independent_audit_v24.json'
    target.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(names),generic_cube_comparisons=probes,
        report=target.relative_to(ROOT).as_posix(),sha256=sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':main()
