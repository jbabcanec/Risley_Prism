"""Independent exact generic jet/Taylor checks, never an optical evaluation."""
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice.center_expression_arithmetic_2026_09_27 import ExpressionBuilder
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice import affine_validated_arithmetic as old_ad
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork


def main():
    checks=[]
    def check(label,value):
        if not value:raise AssertionError(label)
        checks.append(label)
    def contains(pair,value):return pair[0]<=F(value)<=pair[1]
    def rejects(call):
        try:call()
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
        return False
    forbidden=AssertionError('No optical construction/evaluation/record/contractor permitted')
    with ExitStack() as stack:
        for owner,names in ((ReducedTransferGraph,('__init__','evaluate','witness_from_theta','observation_constraints')),
            (PolynomialContractorNetwork,('contract',)),(old_ad,('physical_axis_formula',))):
            for name in names:stack.enter_context(patch.object(owner,name,side_effect=forbidden))
        b=ExpressionBuilder();x=b.input('x');y=b.input('y')
        dag=b.freeze({'polynomial':x.square()*x+2*x*y+y.square(),
            'radical':(4+x.square()).sqrt(),'reciprocal':1/(2+y),
            'negative_reciprocal':1/(-2-y)})
        point={'x':F(3),'y':F(1)};direction=({'x':2,'y':-1},)
        cert=smooth.evaluate_smooth_dag(dag,point,output_names=tuple(dict(dag.outputs)),directions=direction)
        check('all smooth generic operation classes produce ready jets',cert['status']=='ready')
        sx,sy=S.symbols('x y');f=sx**3+2*sx*sy+sy**2
        # Independent symbolic polynomial oracle, with exact rational probes.
        oracle_grad=(S.diff(f,sx),S.diff(f,sy));oracle_hessian=S.hessian(f,(sx,sy))
        exact=S.Matrix([2,-1]);at={sx:3,sy:1}
        poly=cert['output_jets']['polynomial']
        check('polynomial gradient agrees with independent symbolic engine',all(contains(poly['gradient'][name],expr.subs(at)) for name,expr in zip(('x','y'),oracle_grad)))
        check('directional first derivative agrees with independent symbolic engine',contains(poly['directional'][0]['first'],(exact.dot(S.Matrix(oracle_grad))).subs(at)))
        check('directional second derivative includes every mixed Hessian term',contains(poly['directional'][0]['second'],(exact.T*oracle_hessian*exact)[0].subs(at)))
        # sqrt13 is irrational; evaluate a separate rational-root point instead.
        root=smooth.evaluate_smooth_dag(dag,{'x':F(0),'y':F(1)},output_names=('radical',),directions=({'x':3},))
        jr=root['output_jets']['radical']
        check('positive-root value and first derivative are exact at rational root',jr['value']==(2,2) and jr['gradient']['x']==(0,0))
        check('sqrt second coefficient retains the half-derivative convention',contains(jr['directional'][0]['half_second'],F(9,4)) and contains(jr['directional'][0]['second'],F(9,2)))
        for name,sign in (('reciprocal',1),('negative_reciprocal',-1)):
            r=cert['output_jets'][name]
            check(name+' exact value derivative and negative-direction second derivative',
                contains(r['value'],F(sign,3)) and contains(r['gradient']['y'],F(-sign,9)) and
                contains(r['directional'][0]['first'],F(sign,9)) and contains(r['directional'][0]['second'],F(2*sign,27)))
        check('actual source and derivative selections replay',smooth.verify_smooth_dag(dag,point,cert,output_names=tuple(dict(dag.outputs)),directions=direction,bits=128))

        whole=smooth.evaluate_smooth_dag(dag,{'x':(-1,1),'y':(0,1)},output_names=('polynomial',),directions=({'x':(-1,2),'y':(2,3)},))
        j=whole['output_jets']['polynomial'];count=0
        for xx,yy,dx,dy in ((-1,0,-1,2),(1,1,2,3),(F(1,3),F(1,2),F(3,2),F(5,2)),(0,0,0,0)):
            # The last zero vector is not in y's declared direction interval;
            # only include probes actually within the declared direction box.
            if not (-1<=dx<=2 and 2<=dy<=3):continue
            vals={sx:xx,sy:yy};vec=S.Matrix([dx,dy])
            check('whole-box polynomial jet encloses exact independent probe'+str(count),
                contains(j['value'],f.subs(vals)) and all(contains(j['gradient'][name],expr.subs(vals)) for name,expr in zip(('x','y'),oracle_grad)) and
                contains(j['directional'][0]['first'],vec.dot(S.Matrix(oracle_grad)).subs(vals)) and
                contains(j['directional'][0]['second'],(vec.T*oracle_hessian*vec)[0].subs(vals)))
            count+=1
        check('directional box is independent of selected gradient coordinates',
              smooth.evaluate_smooth_dag(dag,point,output_names=('polynomial',),coordinates=('x',),directions=({'y':1},))['output_jets']['polynomial']['directional'][0]['second']==(2,2))

        b=ExpressionBuilder();x=b.input('x');y=b.input('y')
        cancel=b.freeze({'f':1+x-x,'product':x*y})
        t=smooth.enclose_taylor(cancel,{'x':(-1,1),'y':(2,2)},output_names=('f',),coordinates=('x',))
        check('Taylor retains singleton inputs without differentiating them',t['status']=='ready' and t['all_varying_inputs_retained'])
        check('center Taylor removes exact linear dependency inflation',t['output_enclosures']['f']['natural_interval']==(-1,3) and t['output_enclosures']['f']['intersection_interval']==(1,1))
        check('ready Taylor certificate replays actual context',smooth.verify_taylor(cancel,{'x':(-1,1),'y':(2,2)},t,output_names=('f',),coordinates=('x',)))
        product=smooth.enclose_taylor(cancel,{'x':(1,2),'y':(3,4)},output_names=('product',),center={'x':F(3,2),'y':F(7,2)})
        cuts=product['output_enclosures']['product']['corner_cuts']
        check('lower-corner Taylor supporting plane has correct signed derivatives',cuts[0]['lower_constant']==-3 and cuts[0]['lower_coefficients']=={'x':3,'y':1})
        check('upper-corner Taylor upper plane reverses derivative endpoint selection',cuts[1]['upper_constant']==-2 and cuts[1]['upper_coefficients']=={'x':3,'y':1})
        check('corner support inequalities have independent exact nonnegative remainder',
              S.expand(sx*sy-(3*sx+sy-3)-(sx-1)*(sy-3))==0 and
              S.expand((3*sx+sy-2)-sx*sy-((2-sx)*(sy-3)+(4-sy)))==0)
        check('Taylor rejects an omitted varying coordinate',rejects(lambda:smooth.enclose_taylor(cancel,{'x':(-1,1),'y':(1,2)},output_names=('product',),coordinates=('x',))))
        check('Taylor rejects a center outside the actual box',rejects(lambda:smooth.enclose_taylor(cancel,{'x':(0,1),'y':(1,2)},output_names=('product',),center={'x':2,'y':1})))
        check('Taylor rejects a nonsingleton proposed center',rejects(lambda:smooth.enclose_taylor(cancel,{'x':(0,1),'y':(1,2)},output_names=('product',),center={'x':(0,1),'y':1})))

        b=ExpressionBuilder();x=b.input('x');zero=b.constant(0);root0=zero.sqrt()
        seams=b.freeze({'seam':b.maximum(x,-x),'same':b.minimum(x,x),'smooth':x+1,'zero_root':root0})
        box={'x':(-1,1)}
        check('active minmax seam is unresolved',smooth.evaluate_smooth_dag(seams,box,output_names=('seam',))['status']=='unresolved')
        check('active zero root is conservatively unresolved',smooth.evaluate_smooth_dag(seams,box,output_names=('zero_root',))['status']=='unresolved')
        same=smooth.evaluate_smooth_dag(seams,box,output_names=('same',))
        check('same-operand minmax has the shared smooth derivative',same['status']=='ready' and same['output_jets']['same']['gradient']['x']==(1,1))
        check('inactive seams and valid zero roots do not block a selected smooth output',smooth.evaluate_smooth_dag(seams,box,output_names=('smooth',))['status']=='ready')
        strict=smooth.evaluate_smooth_dag(seams,{'x':(1,2)},output_names=('seam',))
        check('strict minmax branch has the selected branch derivative',strict['status']=='ready' and strict['output_jets']['seam']['gradient']['x']==(1,1))
        b=ExpressionBuilder();x=b.input('x');bad=1/b.constant(0);undefined=b.freeze({'f':x+1,'unused_bad':bad})
        refuse=smooth.evaluate_smooth_dag(undefined,{'x':(1,2)},output_names=('f',))
        check('unused source reciprocal domain cannot disappear from proof',refuse['status']=='unresolved' and refuse['output_jets'] is None and not refuse['full_source_value_domain_checked'])

        for label,settings in (('node',dict(max_nodes=0)),('value-work',dict(max_operations=0)),
                              ('jet-entry',dict(max_jet_entries=0)),('accepted-rational-bits',dict(max_rational_bits=1))):
            bad=smooth.evaluate_smooth_dag(dag,point,output_names=('polynomial',),directions=direction,**settings)
            check('resource refusal has no usable jets: '+label,bad['status']=='unresolved' and bad['output_jets'] is None and not bad['selected_outputs_smooth_proved'])
        for label,mutate in (('gradient',lambda c:c['output_jets']['polynomial']['gradient'].update(x=(999,999))),
            ('directional remainder',lambda c:c['output_jets']['polynomial']['directional'][0].update(half_second=(999,999))),
            ('smooth flag',lambda c:c.update(selected_outputs_smooth_proved=False)),
            ('domain trace',lambda c:c['value_certificate'].update(node_intervals=()))):
            bad=deepcopy(cert);mutate(bad)
            check('jet replay rejects forged '+label,not smooth.verify_smooth_dag(dag,point,bad,output_names=tuple(dict(dag.outputs)),directions=direction))
        check('jet replay binds actual direction seeds',not smooth.verify_smooth_dag(dag,point,cert,output_names=tuple(dict(dag.outputs)),directions=({'x':1,'y':-1},)))
        check('jet replay binds gradient coordinate order',not smooth.verify_smooth_dag(dag,point,cert,output_names=tuple(dict(dag.outputs)),coordinates=('y','x'),directions=direction))
        check('jet replay binds actual output selection',not smooth.verify_smooth_dag(dag,point,cert,output_names=('polynomial',),directions=direction))
        check('jet replay binds caller expected precision',not smooth.verify_smooth_dag(dag,point,cert,output_names=tuple(dict(dag.outputs)),directions=direction,bits=64))
        bad=deepcopy(product);bad['output_enclosures']['product']['corner_cuts'][0]['lower_coefficients']['x']=999
        check('Taylor replay rejects forged corner coefficients',not smooth.verify_taylor(cancel,{'x':(1,2),'y':(3,4)},bad,output_names=('product',),center={'x':F(3,2),'y':F(7,2)}))
        check('Taylor replay binds caller center',not smooth.verify_taylor(cancel,{'x':(1,2),'y':(3,4)},product,output_names=('product',),center={'x':1,'y':3}))
        check('Taylor replay binds corner policy',not smooth.verify_taylor(cancel,{'x':(1,2),'y':(3,4)},product,output_names=('product',),center={'x':F(3,2),'y':F(7,2)},corner_cuts=False))
        bad=deepcopy(cert);bad['physical_existence_proved']=0
        check('jet replay rejects integer zero in a Boolean scope field',not smooth.verify_smooth_dag(dag,point,bad,output_names=tuple(dict(dag.outputs)),directions=direction))
        bad=deepcopy(product);bad['all_varying_inputs_retained']=1
        check('Taylor replay rejects integer one in a Boolean scope field',not smooth.verify_taylor(cancel,{'x':(1,2),'y':(3,4)},bad,output_names=('product',),center={'x':F(3,2),'y':F(7,2)}))

    paths=('risley_lattice/smooth_dag_taylor_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/affine_validated_arithmetic.py','risley_lattice/validated_arithmetic.py',
        'paper/SMOOTH_DAG_TAYLOR_2026_09_27.md','paper/SMOOTH_DAG_TAYLOR_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/smooth_dag_taylor_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        optical_graphs_constructed=0,optical_records_instantiated=0,optical_states_evaluated=0,
        optical_expression_evaluations=0,optical_forward_calls=0,optical_contractor_visits=0,
        physical_existence_proved=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/smooth_dag_taylor_independent_audit.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent generic smooth-jet/Taylor checks')


if __name__=='__main__':main()
