"""Generic exact covariance controls: no optical imports or evaluations."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import source_covariance_certificate_2026_09_27 as cov


def fixture(*,response='identity',unused_bad=False,rank_deficient=False,source_constants=None):
    builder=ar.ExpressionBuilder();x=builder.input('x');outputs={};samples=[]
    weights=[];us=[]
    if unused_bad: outputs['unused_bad']=1/x
    for k,e in enumerate(product((-1,1),repeat=3)):
        u=(1,e[1],e[2]) if rank_deficient else e
        S=1+x*e[0]*e[1] if source_constants is None else builder.constant(source_constants[k])
        r=u if response=='identity' else (tuple((1+x.square())*v for v in u) if response=='correlated'
            else (u[0]+10*u[1],u[1]-10*u[0],u[2]))
        un=tuple(f'u:{k}:{j}' for j in range(3));rn=tuple(f'r:{k}:{j}' for j in range(3));sn=f'S:{k}'
        outputs.update(dict(zip(un,u)));outputs.update(dict(zip(rn,r)));outputs[sn]=S
        samples.append((un,sn,rn));weights.append(S);us.append(u)
    mu=sum(weights)/8;a0=sum(S*u[0] for S,u in zip(weights,us))/8
    outputs['raw_mu']=mu;outputs['raw_a0']=a0
    outputs['raw_shifted_diagonal']=mu.square()-a0.square()-F(1,8)*mu
    return builder.freeze(outputs),tuple(samples)


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    def rejected(name,call):
        try:call()
        except (ValueError,TypeError,KeyError):check(name,True)
        else:check(name,False)
    dag,samples=fixture();box={'x':(-F(3,4),F(3,4))}
    kwargs=dict(margin=F(1,8),lipschitz_bound=3)
    program=cov.compile_covariance_program(dag,samples,**kwargs)
    proof=cov.certify_covariance(dag,box,samples,compiled=program,**kwargs)
    check('varying shared weights certify both clipped-source endpoints',proof['whole_cell_matrix_lower_bound_proved'])
    check('collected norm certifies a global upper bound',proof['whole_cell_operator_upper_bound_proved'])
    check('conditional projected contraction has an exact rational step',proof['contraction']['rational_step']==F(1,72))
    check('contraction factor uses m and separately proved L',proof['contraction']['squared_factor_upper']==F(575,576))
    check('strict source and mean slopes retained',all(proof['intervals'][n][0]>0 for n in program['weight_output_names']+(cov.PREFIX+'mu',)))
    check('both endpoints and all leading minors are tested',len(program['minor_output_names'])==6 and proof['clipping_endpoints']==(0,1))
    check('entire source prefix preserved',program['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('entire source outputs preserved',program['dag'].outputs[:len(dag.outputs)]==dag.outputs)
    check('compiled program replays actual source',cov.verify_covariance_program(dag,samples,program,**kwargs))
    check('numerical proof replays actual source and box',cov.verify_covariance(dag,box,samples,proof,**kwargs))
    raw=ar.evaluate_dag(dag,box)
    naive_lower=raw['output_intervals']['raw_shifted_diagonal'][0]
    check('uncollected separate moment products fail even a diagonal test',naive_lower<0)
    check('collected shared first moment cancels exactly',program['polynomials']['a:0']==())
    check('collected mean is exactly one',program['polynomials']['mu']==(((),F(1)),))
    # Independent symbolic engine reconstructs the exact matrix and scalar tests.
    x=sp.Symbol('x');mu=0;a=sp.zeros(3,1);b=sp.zeros(3,1);M=sp.zeros(3)
    for e in product((-1,1),repeat=3):
        u=sp.Matrix(e);S=1+x*e[0]*e[1]
        mu+=S/8;a+=S*u/8;b+=S*u/8;M+=S*u*u.T/8
    check('independent exact moment matrix',sp.simplify(M-sp.Matrix([[1,x,0],[x,1,0],[0,0,1]]))==sp.zeros(3))
    atoms={i:x for i,n in enumerate(dag.nodes) if n.op=='input'}
    def decode(items):
        return sp.expand(sum(sp.Rational(c.numerator,c.denominator)*sp.prod(atoms[i] for i in mon)
                             for mon,c in items))
    for lam in (0,1):
        B=sp.simplify(mu*M-lam*a*b.T);H=(B+B.T)/2-sp.Rational(1,8)*mu*sp.eye(3)
        for size in (1,2,3):
            check(f'independent symbolic principal minor {lam}/{size}',
                sp.expand(decode(program['polynomials'][f'minor:{lam}:{size}'])-H[:size,:size].det())==0)
        check(f'independent symbolic norm surplus {lam}',
              sp.expand(decode(program['polynomials'][f'norm_surplus:{lam}'])-(9*mu**2-sum(v*v for v in B)))==0)
    correlated,cs=fixture(response='correlated')
    cp=cov.certify_covariance(correlated,{'x':(-F(1,2),F(1,2))},cs,margin=F(1,8),lipschitz_bound=3)
    check('joint shared S and varying response ratios certify',cp['conditional_projected_contraction_proved'])
    congruence=((2,1,0),(0,F(1,2),0),(0,0,3))
    conditioned=cov.certify_covariance(dag,box,samples,congruence=congruence,**kwargs)
    check('fixed nonorthogonal congruence preserves original margin',conditioned['whole_cell_matrix_lower_bound_proved'])
    check('fixed congruence enters replay context',not cov.verify_covariance(dag,box,samples,conditioned,**kwargs))
    # A large skew response leaves the symmetric lower bound alone but needs L.
    skew,ss=fixture(response='skew')
    smallL=cov.certify_covariance(skew,{'x':0},ss,margin=F(1,2),lipschitz_bound=2)
    check('large skew response still has positive symmetric part',smallL['whole_cell_matrix_lower_bound_proved'])
    check('lower bound does not silently imply Lipschitz bound',not smallL['whole_cell_operator_upper_bound_proved'] and smallL['contraction'] is None)
    largeL=cov.certify_covariance(skew,{'x':0},ss,margin=F(1,2),lipschitz_bound=15)
    check('independently sufficient large L enables contraction',largeL['conditional_projected_contraction_proved'])
    lower_only=cov.certify_covariance(dag,box,samples,margin=F(1,8))
    check('optional absent L gives only lower matrix bound',lower_only['whole_cell_matrix_lower_bound_proved'] and not lower_only['conditional_projected_contraction_proved'])
    rank,rs=fixture(rank_deficient=True)
    rankproof=cov.certify_covariance(rank,{'x':0},rs,margin=F(1,8))
    check('saturated endpoint alone does not certify centered rank loss',rankproof['intervals'][cov.PREFIX+'minor:0:1'][0]>0 and not rankproof['whole_cell_matrix_lower_bound_proved'])
    boundary=cov.certify_covariance(dag,box,samples,margin=F(1,4))
    check('equality at minimum eigenvalue cannot pass strict minors',not boundary['whole_cell_matrix_lower_bound_proved'])
    nonpositive=cov.certify_covariance(dag,{'x':(-1,1)},samples,margin=F(1,100))
    check('zero source slope boundary remains unresolved',not nonpositive['whole_cell_matrix_lower_bound_proved'])
    for label,constants in (('zero mean',(0,)*8),('negative mean',(-1,)*8)):
        weightdag,ws=fixture(source_constants=constants)
        wp=cov.certify_covariance(weightdag,{'x':0},ws,margin=F(1,8),lipschitz_bound=3)
        check(label+' refuses both divided matrix claims',not wp['whole_cell_matrix_lower_bound_proved']
              and not wp['whole_cell_operator_upper_bound_proved'] and wp['contraction'] is None)
    weightdag,ws=fixture(source_constants=(-1,)+(1,)*7)
    wp=cov.certify_covariance(weightdag,{'x':0},ws,margin=F(1,100))
    check('positive mean alone does not authorize a negative sample slope',
          wp['intervals'][cov.PREFIX+'mu'][0]>0 and not wp['whole_cell_matrix_lower_bound_proved'])
    invalid,ins=fixture(unused_bad=True)
    domain=cov.certify_covariance(invalid,box,ins,margin=F(1,8))
    check('unused canceled reciprocal domain remains mandatory',domain['status']=='unresolved' and not domain['whole_cell_matrix_lower_bound_proved'])
    for label,settings in (('node',dict(max_nodes=0)),('term',dict(max_terms=0)),
                           ('polynomial operation',dict(max_polynomial_operations=0))):
        capped=cov.compile_covariance_program(dag,samples,margin=F(1,8),**settings)
        check(label+' cap returns no usable program',capped['status']=='unresolved' and capped['dag'] is None)
    for label,settings in (('value operation',dict(max_operations=0)),('jet',dict(max_jet_entries=0))):
        capped=cov.certify_covariance(dag,box,samples,margin=F(1,8),**settings)
        check(label+' cap never certifies',capped['status']=='unresolved' and not capped['whole_cell_matrix_lower_bound_proved'])
    fallback=cov.compile_covariance_program(dag,samples,margin=F(1,8),max_source_terms=1)
    check('source expansion fallback is explicit and exact',fallback['status']=='ready' and bool(fallback['source_atom_fallbacks']))
    for label,changes in (('margin',dict(margin=F(1,9),lipschitz_bound=3)),('upper bound',dict(margin=F(1,8),lipschitz_bound=4))):
        check('caller '+label+' change rejects replay',not cov.verify_covariance(dag,box,samples,proof,**changes))
    check('caller cell change rejects replay',not cov.verify_covariance(dag,{'x':(-F(1,2),F(1,2))},samples,proof,**kwargs))
    reordered=(samples[1],samples[0])+samples[2:]
    check('caller row association change rejects replay',not cov.verify_covariance(dag,box,reordered,proof,**kwargs))
    for label,mutate in (
        ('Boolean integer alias',lambda p:p.__setitem__('physical_existence_proved',0)),
        ('forged matrix flag',lambda p:p.__setitem__('global_domain_coverage_verified',True)),
        ('forged lower interval',lambda p:p['intervals'].__setitem__(cov.PREFIX+'mu',(F(2),F(2)))),
        ('forged polynomial metadata',lambda p:p['compiled']['polynomials'].__setitem__('mu',())),
        ('forged contraction',lambda p:p['contraction'].__setitem__('squared_factor_upper',F(0)))):
        changed=deepcopy(proof);mutate(changed)
        check(label+' rejected by source-bound replay',not cov.verify_covariance(dag,box,samples,changed,**kwargs))
    rejected('zero margin rejected',lambda:cov.compile_covariance_program(dag,samples,margin=0))
    rejected('singular congruence rejected',lambda:cov.compile_covariance_program(dag,samples,margin=1,congruence=((1,0,0),(0,0,0),(0,0,1))))
    rejected('averaging weights must sum to one',lambda:cov.compile_covariance_program(dag,samples,margin=1,sample_weights=(1,)*8))
    rejected('zero averaging weight rejected',lambda:cov.compile_covariance_program(dag,samples,margin=1,sample_weights=(0,)+(F(1,7),)*7))
    rejected('unknown source output rejected',lambda:cov.compile_covariance_program(dag,((('foreign',)*3,'foreign',('foreign',)*3),),margin=1))
    check('no physical or inverse claims from generic certificate',not proof['physical_existence_proved'] and not proof['actual_inverse_proved'] and not proof['source_derivative_identity_verified'])
    paths=('risley_lattice/source_covariance_certificate_2026_09_27.py',
        'experiments/source_covariance_certificate_control_2026_09_27.py',
        'paper/SOURCE_COVARIANCE_CERTIFICATE_2026_09_27.md',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/smooth_dag_taylor_2026_09_27.py',
        'paper/SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        uncollected_diagonal_lower=str(naive_lower),proved_margin='1/8',proved_L='3',
        conditional_squared_contraction_factor='575/576',
        correlated_varying_weights_and_ratios_proved=cp['conditional_projected_contraction_proved'],
        optical_records_instantiated=0,optical_states_evaluated=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_contractor_visits=0,actual_optical_inverse_proved=False)
    path=ROOT/'experiments/results/universal_attack_2026_09_27/source_covariance_certificate_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),naive_lower=str(naive_lower),report=str(path))))


if __name__=='__main__':main()
