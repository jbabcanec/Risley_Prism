"""Independent generic matrix/algebra audit; no optical DAG is evaluated."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
import sympy as s

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import source_covariance_certificate_2026_09_27 as cov


def fixture(*,invalid_domain=False):
    b=ar.ExpressionBuilder();x=b.input('x');y=b.input('y')
    root=(4+x.square()).sqrt();gain=root+y.square()
    outputs={'unused_seam':b.maximum(x,-x)}
    if invalid_domain:outputs['unused_reciprocal']=1/x
    R=s.Rational;shift=s.Matrix([R(1,5),-R(1,7),R(1,9)])
    response=s.Matrix([[2,R(1,4),0],[-R(1,4),3,R(1,5)],[0,-R(1,5),4]])
    sample_weights=tuple(F(v) for v in (R(1,4),R(1,4),R(1,6),R(1,6),R(1,12),R(1,12)))
    samples=[]
    for k,(axis,sign) in enumerate((a,t) for a in range(3) for t in (-1,1)):
        u=shift+sign*s.eye(3)[:,axis];r=response*u
        un=tuple('u'+str(k)+':'+str(j) for j in range(3))
        rn=tuple('r'+str(k)+':'+str(j) for j in range(3));sn='S'+str(k)
        outputs.update({name:F(value) for name,value in zip(un,u)})
        outputs.update({name:F(value) for name,value in zip(rn,r)})
        outputs[sn]=gain;samples.append((un,sn,rn))
    P=((1,F(1,4),0),(0,1,F(1,3)),(0,0,1))
    return b.freeze(outputs),tuple(samples),sample_weights,P,root.index,y.index,shift,response


def constant_fixture(diagonal):
    b=ar.ExpressionBuilder();out={};samples=[]
    for k,(axis,sign) in enumerate((a,t) for a in range(3) for t in (-1,1)):
        un=tuple('u'+str(k)+':'+str(j) for j in range(3))
        rn=tuple('r'+str(k)+':'+str(j) for j in range(3));sn='S'+str(k)
        out.update({name:sign*int(j==axis) for j,name in enumerate(un)})
        out.update({name:F(diagonal[j])*sign*int(j==axis) for j,name in enumerate(rn)})
        out[sn]=3;samples.append((un,sn,rn))
    return b.freeze(out),tuple(samples)


def main():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    dag,samples,weights,P,root_atom,y_atom,shift,response=fixture()
    box={'x':(-F(1,8),F(1,8)),'y':(-F(1,16),F(1,16))}
    kwargs=dict(margin=1,lipschitz_bound=4,congruence=P,sample_weights=weights)
    program=cov.compile_covariance_program(dag,samples,**kwargs)
    proof=cov.certify_covariance(dag,box,samples,compiled=program,**kwargs)
    check('distinct nonpolynomial weighted fixture certifies both bounds',proof['conditional_projected_contraction_proved'])
    check('actual selected program freshly replays',cov.verify_covariance_program(dag,samples,program,**kwargs))
    check('actual cell and scalar enclosures freshly replay',cov.verify_covariance(dag,box,samples,proof,**kwargs))
    check('all varying inputs retained in the Taylor remainder',proof['taylor']['coordinates']==('x','y'))
    check('unused absolute seam does not invalidate smooth selected outputs',proof['status']=='ready')
    check('the entire source prefix is preserved',program['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('Euclidean margin gives rational step1/16',proof['contraction']['rational_step']==F(1,16))
    check('Euclidean squared contraction factor15/16',proof['contraction']['squared_factor_upper']==F(15,16))
    check('source semantics and domain coverage are still unproved',
          not proof['source_derivative_identity_verified'] and not proof['optical_source_binding_verified']
          and not proof['global_domain_coverage_verified'] and not proof['actual_inverse_proved'])
    wide=cov.certify_covariance(dag,{'x':(-F(1,2),F(1,2)),'y':(-F(1,4),F(1,4))},samples,**kwargs)
    check('wide-box dependency retains an unresolved result despite true positivity',
          wide['status']=='ready' and not wide['whole_cell_matrix_lower_bound_proved'] and wide['contraction'] is None)

    # Independent closed-form moments for uneven paired weights and shifted rows.
    z,y=s.symbols('root_atom y',real=True);G=z+y*y
    D=s.diag(s.Rational(1,2),s.Rational(1,3),s.Rational(1,6));PP=s.Matrix(P)
    atoms={root_atom:z,y_atom:y}
    def decode(name):
        terms=program['polynomials'][name]
        return s.expand(sum(s.Rational(c.numerator,c.denominator)*s.prod(atoms[j] for j in mon)
                            for mon,c in terms))
    check('nonpolynomial common atom and polynomial input remain distinct',root_atom!=y_atom)
    check('collected positive mean is the shared radical plus y squared',s.expand(decode('mu')-G)==0)
    for lam in (0,1):
        base=(D+(1-lam)*shift*shift.T)*response.T
        expected_B=G*G*base
        expected_C=PP.T*((expected_B+expected_B.T)/2-G*s.eye(3))*PP
        for size in (1,2,3):
            check('independent cleared minor '+str(lam)+'/'+str(size),
                s.expand(decode('minor:'+str(lam)+':'+str(size))-expected_C[:size,:size].det())==0)
        check('independent nonsymmetric Frobenius surplus '+str(lam),
              s.expand(decode('norm_surplus:'+str(lam))-(16*G*G-sum(e*e for e in expected_B)))==0)
        symmetric=(base+base.T)/2
        check('independent lower proof for all shared gains G>=2 '+str(lam),
              all((2*symmetric-s.eye(3))[:n,:n].det()>0 for n in (1,2,3)))
        check('independent upper proof for all shared gains G<=17/8 '+str(lam),
              s.Rational(17,8)**2*sum(e*e for e in base)<16)
    check('clipping endpoints genuinely differ in this fixture',
          program['polynomials']['minor:0:3']!=program['polynomials']['minor:1:3'])
    for lam in (s.Rational(1,5),s.Rational(3,4)):
        B0=G*G*(D+shift*shift.T)*response.T;B1=G*G*D*response.T
        B=G*G*(D+(1-lam)*shift*shift.T)*response.T
        check('all intermediate clipping matrices are exact endpoint combinations '+str(lam),
              s.simplify(B-((1-lam)*B0+lam*B1))==s.zeros(3))

    # A scaling that would falsely pass if mI were subtracted after congruence.
    bad_dag,bad_samples=constant_fixture((F(1,100),1,2))
    stretched=((10,0,0),(0,1,0),(0,0,1))
    bad=cov.certify_covariance(bad_dag,{},bad_samples,margin=F(1,10),lipschitz_bound=4,congruence=stretched)
    check('margin before congruence rejects falsely magnified weak direction',not bad['whole_cell_matrix_lower_bound_proved'])
    check('adversarial first principal minor remains negative',bad['intervals'][cov.PREFIX+'minor:0:1'][1]<0)
    check('upper operator bound alone cannot authorize contraction',bad['whole_cell_operator_upper_bound_proved'] and bad['contraction'] is None)
    equal_dag,equal_samples=constant_fixture((1,2,2))
    exact=cov.certify_covariance(equal_dag,{},equal_samples,margin=F(1,2),lipschitz_bound=3)
    check('exact zero Frobenius surplus is valid for an upper bound',
          exact['intervals'][cov.PREFIX+'norm_surplus:0']==(0,0) and exact['whole_cell_operator_upper_bound_proved'])
    check('nonunit mean is correctly divided in contraction constants',exact['contraction']['squared_factor_upper']==F(35,36))

    # Context, domain and resource refusals remain conservative.
    malformed_dag,malformed_samples,*_=fixture(invalid_domain=True)
    broken=cov.certify_covariance(malformed_dag,box,malformed_samples,**kwargs)
    check('unused original reciprocal singularity defeats all matrix claims',broken['status']=='unresolved' and not broken['whole_cell_matrix_lower_bound_proved'])
    for field,value in (('max_operations',0),('max_jet_entries',0),('max_nodes',0)):
        capped=cov.certify_covariance(dag,box,samples,**kwargs,**{field:value})
        check('resource refusal '+field,not capped['whole_cell_matrix_lower_bound_proved'] and capped['contraction'] is None)
    check('changed sample order rejects replay',not cov.verify_covariance(dag,box,tuple(reversed(samples)),proof,**kwargs))
    check('changed sample weights reject replay',not cov.verify_covariance(dag,box,samples,proof,**dict(kwargs,sample_weights=None)))
    check('changed congruence rejects replay',not cov.verify_covariance(dag,box,samples,proof,**dict(kwargs,congruence=cov.IDENTITY)))
    check('changed cell rejects replay',not cov.verify_covariance(dag,dict(box,y=0),samples,proof,**kwargs))
    check('expected precision is caller-bound',not cov.verify_covariance(dag,box,samples,proof,bits=64,**kwargs))
    for name,mutate in (
        ('minor',lambda p:p['intervals'].__setitem__(cov.PREFIX+'minor:0:1',(100,101))),
        ('contraction',lambda p:p['contraction'].__setitem__('squared_factor_upper',F(0))),
        ('source semantics',lambda p:p.__setitem__('source_derivative_identity_verified',True)),
        ('Boolean alias',lambda p:p['compiled']['context'].__setitem__('margin',True))):
        changed=deepcopy(proof);mutate(changed)
        check('corrupt '+name+' rejected',not cov.verify_covariance(dag,box,samples,changed,**kwargs))

    paths=('risley_lattice/source_covariance_certificate_2026_09_27.py',
        'paper/SOURCE_COVARIANCE_CERTIFICATE_2026_09_27.md',
        'experiments/source_covariance_certificate_control_2026_09_27.py',
        'paper/SOURCE_COVARIANCE_CERTIFICATE_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/source_covariance_certificate_independent_audit_2026_09_27.py',
        'risley_lattice/smooth_dag_taylor_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        independent_fixture='six shifted paired rows; unequal positive weights; shared radical plus y squared; nonsymmetric response',
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_covariance_proved=False,full18_recovery_proved=False,
        scope='Generic matrix certificate soundness only; intended Jacobian identity remains an adapter obligation.')
    output=ROOT/'experiments/results/universal_attack_2026_09_27/source_covariance_certificate_independent_audit.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','check_count':len(checks)}))


if __name__=='__main__':main()
