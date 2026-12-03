"""Independent analytic controls for exact generic Taylor certificates.

All expressions are abstract polynomials, radicals and reciprocal functions.
No optical source, state, record, forward model or contractor is evaluated.
"""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import smooth_dag_taylor_2026_09_27 as jets
from risley_lattice import cofactor_expression_2026_09_27 as cofactor


def main():
    checks=[];oracle_probes=0
    def check(name,condition):
        assert condition,name
        checks.append(name)
    def contains(pair,value):return pair[0]<=value<=pair[1]
    b=ar.ExpressionBuilder();x=b.input('x')
    reciprocal=b.freeze({'f':1/(2+x)+1/(2-x)})
    box={'x':(-F(1,4),F(1,4))}
    proof=jets.enclose_taylor(reciprocal,box,output_names=('f',))
    check('generic reciprocal Taylor replay',jets.verify_taylor(reciprocal,box,proof,output_names=('f',)))
    out=proof['output_enclosures']['f']
    check('natural lower misses exact minimum',out['natural_interval'][0]<=F(8,9)<1)
    check('Taylor lower recovers exact analytic minimum',out['center_taylor_interval'][0]==1)
    check('center derivative cancellation retained',out['center_gradient']['x']==(0,0))
    check('quadratic remainder has correct convex sign',out['quadratic_remainder_interval'][0]==0)
    check('Taylor encloses entire exact range [1,64/63]',out['intersection_interval'][0]<=1 and out['intersection_interval'][1]>=F(64,63))
    check('strict exclusion threshold newly crossed',out['natural_interval'][0]<F(19,20)<out['intersection_interval'][0])
    # An independent identity gives the exact function and its range.
    for k in range(-4,5):
        p=F(k,16);value=4/(4-p*p)
        check('exact reciprocal value in Taylor range '+str(k),contains(out['intersection_interval'],value))
        for cut in out['corner_cuts']:
            lower=cut['lower_constant']+cut['lower_coefficients']['x']*p
            upper=cut['upper_constant']+cut['upper_coefficients']['x']*p
            assert lower<=value<=upper
            oracle_probes+=1

    # Expanded quadratic has natural range [-2,6], but exact range [1,2].
    b=ar.ExpressionBuilder();x=b.input('x');dag=b.freeze({'quadratic':x.square()-2*x+2})
    quadratic=jets.enclose_taylor(dag,{'x':(0,2)},output_names=('quadratic',))
    check('expanded quadratic exact Taylor range',quadratic['output_enclosures']['quadratic']['intersection_interval']==(1,2))
    check('expanded quadratic natural overestimation present',quadratic['output_enclosures']['quadratic']['natural_interval']==(-2,6))

    # Symbolic differentiation is an independent oracle for mixed Hessian terms.
    b=ar.ExpressionBuilder();x=b.input('x');y=b.input('y')
    dag=b.freeze({'p':x.square()+x*y+3*y.square()-2*x+y})
    inputs={'x':(-1,2),'y':(-2,1)}
    directions=({'x':1,'y':2},{'x':(-1,2),'y':(-2,3)})
    polynomial_dag=dag;polynomial_inputs=inputs
    polynomial=jets.evaluate_smooth_dag(dag,inputs,output_names=('p',),directions=directions)
    check('mixed polynomial derivative replay',jets.verify_smooth_dag(dag,inputs,polynomial,output_names=('p',),directions=directions))
    sx,sy=sp.symbols('x y');expr=sx*sx+sx*sy+3*sy*sy-2*sx+sy
    gradient=[sp.diff(expr,z) for z in (sx,sy)];hessian=sp.hessian(expr,(sx,sy))
    for px,py in ((F(-1),F(-2)),(F(2),F(1)),(F(0),F(0)),(F(1,3),F(-2,3))):
        substituted={sx:sp.Rational(px.numerator,px.denominator),sy:sp.Rational(py.numerator,py.denominator)}
        exact_grad=[F(v.subs(substituted)) for v in gradient]
        for name,value in zip(('x','y'),exact_grad):
            assert contains(polynomial['output_jets']['p']['gradient'][name],value);oracle_probes+=1
        for dx,dy in ((1,2),(-1,-2),(2,3),(0,1)):
            exact_first=dx*exact_grad[0]+dy*exact_grad[1]
            exact_second=F((sp.Matrix([dx,dy]).T*hessian*sp.Matrix([dx,dy]))[0])
            which=0 if (dx,dy)==(1,2) else 1
            directional=polynomial['output_jets']['p']['directional'][which]
            assert contains(directional['first'],exact_first) and contains(directional['second'],exact_second)
            assert contains(directional['half_second'],exact_second/2);oracle_probes+=3
    check('independent mixed Hessian and factorial probes',oracle_probes>=74)

    # A Pythagorean radical point gives independent exact gradient/Hessian data.
    b=ar.ExpressionBuilder();x=b.input('x');y=b.input('y')
    radical=b.freeze({'r':(16+x.square()+y.square()).sqrt()})
    point={'x':F(3),'y':F(0)}
    rp=jets.evaluate_smooth_dag(radical,point,output_names=('r',),directions=({'x':1,'y':2},))
    r=rp['output_jets']['r']
    check('exact radical point value',r['value']==(5,5))
    check('radical analytic gradient',contains(r['gradient']['x'],F(3,5)) and r['gradient']['y']==(0,0))
    check('radical analytic mixed directional curvature',contains(r['directional'][0]['second'],F(116,125)))
    check('second and half-second meanings distinct',contains(r['directional'][0]['half_second'],F(58,125)))

    # Arbitrary center and omitted singleton input are bound, not assumed.
    b=ar.ExpressionBuilder();x=b.input('x');p=b.input('p')
    dag=b.freeze({'f':x.square()+p})
    custom=jets.enclose_taylor(dag,{'x':(-1,2),'p':(3,3)},output_names=('f',),coordinates=('x',),center={'x':0,'p':3})
    check('non-midpoint center encloses analytic [3,7]',custom['output_enclosures']['f']['intersection_interval']==(3,7))
    check('singleton data remains source-bound',not jets.verify_taylor(dag,{'x':(-1,2),'p':(4,4)},custom,output_names=('f',),coordinates=('x',),center={'x':0,'p':4}))
    for label,call in (
        ('omitted varying coordinate',lambda:jets.enclose_taylor(dag,{'x':(-1,2),'p':(3,4)},output_names=('f',),coordinates=('x',))),
        ('outside center',lambda:jets.enclose_taylor(dag,{'x':(-1,2),'p':3},output_names=('f',),center={'x':3,'p':3})),
        ('nonpoint center',lambda:jets.enclose_taylor(dag,{'x':(-1,2),'p':3},output_names=('f',),center={'x':(0,1),'p':3})),
        ('duplicate coordinates',lambda:jets.evaluate_smooth_dag(dag,{'x':0,'p':3},output_names=('f',),coordinates=('x','x'))),
        ('unknown direction',lambda:jets.evaluate_smooth_dag(dag,{'x':0,'p':3},output_names=('f',),directions=({'foreign':1},)))):
        try:call()
        except (ValueError,TypeError):check('reject '+label,True)
        else:check('reject '+label,False)

    # Nonsmooth active branches refuse; irrelevant seams preserve smooth outputs.
    b=ar.ExpressionBuilder();x=b.input('x');zero=b.constant(0)
    seam=b.freeze({'smooth':x.square()+1,'abs':b.maximum(x,-x),'identical':b.minimum(x,x),
                   'separated':b.maximum(x,2)})
    smooth=jets.enclose_taylor(seam,{'x':(-1,1)},output_names=('smooth',))
    check('unused absolute seam does not poison selected smooth jets',smooth['status']=='ready')
    absolute=jets.evaluate_smooth_dag(seam,{'x':(-1,1)},output_names=('abs',))
    check('active absolute seam refuses all output jets',absolute['status']=='unresolved' and absolute['output_jets'] is None)
    identity=jets.evaluate_smooth_dag(seam,{'x':(-1,1)},output_names=('identical','separated'),directions=({'x':1},))
    check('identical min operands retain derivative one',identity['output_jets']['identical']['gradient']['x']==(1,1))
    check('strictly separated max branch has zero derivative',identity['output_jets']['separated']['gradient']['x']==(0,0))
    touch=jets.evaluate_smooth_dag(seam,{'x':(0,0)},output_names=('abs',))
    check('equal values at a seam do not imply differentiability',touch['status']=='unresolved')
    b=ar.ExpressionBuilder();x=b.input('x');dag=b.freeze({'sq':x.square(),'root':x.square().sqrt()})
    check('active zero-root derivative refuses despite defined values',jets.evaluate_smooth_dag(dag,{'x':(-1,1)},output_names=('root',))['status']=='unresolved')
    check('unused defined zero-root still allows selected square derivative',jets.evaluate_smooth_dag(dag,{'x':(-1,1)},output_names=('sq',))['status']=='ready')
    for op in ('reciprocal','sqrt'):
        b=ar.ExpressionBuilder();x=b.input('x')
        invalid=x.reciprocal() if op=='reciprocal' else b.constant(-1).sqrt()
        dag=b.freeze({'smooth':x.square()+1,'dead_invalid':invalid})
        failed=jets.evaluate_smooth_dag(dag,{'x':(-1,1)},output_names=('smooth',))
        check('full source retains canceled or unused domain '+op,failed['status']=='unresolved' and not failed['full_source_value_domain_checked'])

    # Whole-source correlated cofactor cancellation precedes the derivative pass.
    b=ar.ExpressionBuilder();x=b.input('x');u=(2+x).sqrt()
    f=1/(2+x)+1/(2-x)-F(15,16);mu=(F(125),F(17,2),F(0),F(0));outputs={};rows=[]
    for i in range(5):
        outputs['b'+str(i)]=-(mu[i]+u) if i<4 else -(u*sum(mu)+4*u.square()+f)
        cols=[]
        for j in range(4):
            name='A'+str(i)+'_'+str(j);outputs[name]=b.constant(int(i==j)) if i<4 else u;cols.append(name)
        rows.append(('b'+str(i),tuple(cols)))
    original=b.freeze(outputs);Z=((50,200),(2,15),(-5,5),(-5,5))
    program=cofactor.compile_cofactor_program(original,rows,(0,)*5,(0,0,0,0,F(1,64)),Z,(0,1,2,3,4))
    check('correlated cofactor source replays',cofactor.verify_cofactor_program(original,rows,(0,)*5,(0,0,0,0,F(1,64)),Z,(0,1,2,3,4),program))
    selected=(cofactor.OUTPUT_NAMES['center'],)+cofactor.OUTPUT_NAMES['cofactors']
    cp=jets.enclose_taylor(program['dag'],box,output_names=selected,coordinates=('x',))
    check('collected C and cofactors admit smooth jets without differentiating E',cp['status']=='ready')
    c=cp['output_enclosures'][cofactor.OUTPUT_NAMES['center']]
    check('natural collected C still fails positivity',c['natural_interval'][0]<0)
    check('Taylor proves collected C lower 1/16',c['intersection_interval'][0]==F(1,16))
    check('rank-free cofactor surplus exceeds 3/64',c['intersection_interval'][0]-F(1,64)==F(3,64))
    check('whole source nodes retained through cofactor and Taylor',len(cp['whole_jet']['value_certificate']['node_intervals'])==len(program['dag'].nodes))

    # Proof/source/context corruption never contributes a usable bound.
    for label,mutation in (
        ('Taylor range',lambda p:p['output_enclosures']['f'].__setitem__('intersection_interval',(2,3))),
        ('gradient',lambda p:p['center_jet']['output_jets']['f']['gradient'].__setitem__('x',(1,1))),
        ('half-factor',lambda p:p['whole_jet']['output_jets']['f']['directional'][0].__setitem__('half_second',(0,0))),
        ('corner cut',lambda p:p['output_enclosures']['f']['corner_cuts'][0].__setitem__('lower_constant',F(100)))):
        changed=deepcopy(proof);mutation(changed)
        check('reject corrupted '+label,not jets.verify_taylor(reciprocal,box,changed,output_names=('f',)))
    check('reject changed output selection',not jets.verify_taylor(reciprocal,box,proof,output_names=('abs',)))
    check('reject changed center',not jets.verify_taylor(reciprocal,box,proof,output_names=('f',),center={'x':F(1,8)}))
    check('reject changed box',not jets.verify_taylor(reciprocal,{'x':(-F(1,8),F(1,8))},proof,output_names=('f',)))
    check('reject changed direction seeds',not jets.verify_smooth_dag(polynomial_dag,polynomial_inputs,polynomial,output_names=('p',),directions=({'x':0,'y':2},directions[1])))
    changed=deepcopy(proof);changed['center_jet']['output_jets']['f']['gradient']['x']=(False,False)
    check('reject numerically equal Boolean derivative corruption',not jets.verify_taylor(reciprocal,box,changed,output_names=('f',)))
    check('reject expected precision mismatch',not jets.verify_taylor(reciprocal,box,proof,output_names=('f',),bits=64))
    for cap,value in (('max_nodes',0),('max_operations',0),('max_rational_bits',1),('max_jet_entries',0)):
        failed=jets.enclose_taylor(reciprocal,box,output_names=('f',),**{cap:value})
        check('resource failure clears all Taylor outputs '+cap,failed['status']=='unresolved' and failed['output_enclosures'] is None)

    paths=('risley_lattice/smooth_dag_taylor_2026_09_27.py',
           'paper/SMOOTH_DAG_TAYLOR_2026_09_27.md',
           'experiments/smooth_dag_taylor_control_2026_09_27.py',
           'risley_lattice/center_expression_arithmetic_2026_09_27.py',
           'risley_lattice/affine_validated_arithmetic.py','risley_lattice/validated_arithmetic.py',
           'risley_lattice/cofactor_expression_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_oracle_probes=oracle_probes,
        reciprocal_natural_lower=str(out['natural_interval'][0]),reciprocal_taylor_lower='1',
        cofactor_natural_lower=str(c['natural_interval'][0]),cofactor_taylor_surplus='3/64',
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        optical_states=0,optical_records=0,optical_values=0,optical_dag_evaluations=0,
        scope='Generic exact smooth derivatives and Taylor enclosures; no optical inverse criterion.')
    path=ROOT/'experiments/results/universal_attack_2026_09_27/smooth_dag_taylor_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','check_count':len(checks),'independent_oracle_probes':oracle_probes}))


if __name__=='__main__':main()
