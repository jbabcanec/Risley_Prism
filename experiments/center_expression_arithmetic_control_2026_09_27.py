"""Generic DAG arithmetic only: no optical graph, center, data or evaluation."""
from copy import deepcopy
from dataclasses import FrozenInstanceError,replace
from fractions import Fraction as F
from itertools import product
from math import isqrt
from pathlib import Path
import hashlib
import json
import random
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import risley_lattice.center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice.center_expression_arithmetic_2026_09_27 import ExpressionBuilder,ExpressionDAG,Node
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor
import risley_lattice.validated_arithmetic as legacy


def rational_reference(dag,inputs):
    """Independent exact scalar semantics; controls use rational square roots."""
    values=[]
    for node in dag.nodes:
        args=[values[j] for j in node.args]
        if node.op=='input':value=F(inputs[node.value])
        elif node.op=='constant':value=F(node.value)
        elif node.op=='add':value=args[0]+args[1]
        elif node.op=='neg':value=-args[0]
        elif node.op=='mul':value=args[0]*args[1]
        elif node.op=='reciprocal':value=1/args[0]
        elif node.op=='square':value=args[0]**2
        elif node.op=='sqrt':
            n,d=isqrt(args[0].numerator),isqrt(args[0].denominator)
            assert n*n==args[0].numerator and d*d==args[0].denominator
            value=F(n,d)
        elif node.op=='minimum':value=min(args)
        elif node.op=='maximum':value=max(args)
        else:raise AssertionError(node.op)
        values.append(value)
    return {name:values[j] for name,j in dag.outputs}


def main():
    checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    def rejects(thunk):
        try:thunk()
        except (ValueError,TypeError,IndexError,AttributeError,FrozenInstanceError):return True
        return False
    forbidden=AssertionError('No optical graph/state/observation evaluation or contraction permitted')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'output',side_effect=forbidden), \
         patch.object(PolynomialContractorNetwork,'contract',side_effect=forbidden), \
         patch.object(VerifiedLPContractor,'contract',side_effect=forbidden), \
         patch.object(legacy,'physical_axis_formula',side_effect=forbidden):
        b=ExpressionBuilder();x=b.input('x');y=b.input('y')
        diff=x-y
        dag=b.freeze({'sum':x+y,'product':x*y,'square':x.square(),'auto_square':x*x,
            'absdiff':diff.square().sqrt(),'quotient':diff/b.maximum(F(1,3),y.square()),
            'lower':b.minimum(x,y),'upper':b.maximum(x,y),'clip':b.clip(x,F(-1,3),F(2,3))})
        check('same expression product uses one square node',dict(dag.outputs)['square']==dict(dag.outputs)['auto_square'])
        box={'x':(F(-3,2),F(5,4)),'y':(F(-7,6),F(9,8))}
        interval=arithmetic.evaluate_dag(dag,box,bits=96)
        check('generic interval DAG ready',interval['status']=='ready')
        check('exact square keeps zero lower through sign crossing',interval['output_intervals']['square'][0]==0)
        probes=[(a,b) for a,b in product((box['x'][0],F(0),box['x'][1]),(box['y'][0],F(0),box['y'][1]))]
        rng=random.Random(20260927)
        probes += [(F(rng.randrange(-100,101),80),F(rng.randrange(-100,101),100)) for _ in range(16)]
        probes=[(a,b) for a,b in probes if box['x'][0]<=a<=box['x'][1] and box['y'][0]<=b<=box['y'][1]]
        for i,(a,c) in enumerate(probes):
            truth=rational_reference(dag,{'x':a,'y':c})
            check('whole-box containment against independent exact scalar semantics '+str(i),all(
                lo<=truth[name]<=hi for name,(lo,hi) in interval['output_intervals'].items()))
        point=arithmetic.evaluate_dag(dag,{'x':F(2,3),'y':F(-1,7)},bits=96)
        truth=rational_reference(dag,{'x':F(2,3),'y':F(-1,7)})
        check('rational point enclosure',all(lo<=truth[name]<=hi for name,(lo,hi) in point['output_intervals'].items()))
        check('fresh actual DAG replay',arithmetic.verify_evaluation(dag,{'x':F(2,3),'y':F(-1,7)},point,bits=96))
        check('JSON rational replay',arithmetic.verify_evaluation(dag,{'x':F(2,3),'y':F(-1,7)},json.loads(json.dumps(point,default=str)),bits=96))
        check('caller precision mismatch rejected',not arithmetic.verify_evaluation(dag,{'x':F(2,3),'y':F(-1,7)},point,bits=128))

        radical=ExpressionBuilder();r=radical.constant(2).sqrt();nested=(1+r).sqrt()
        algebraic=radical.freeze({'root2':r,'nested':nested,'clip':radical.clip(1,-r/2,r/2)})
        enclosures=[]
        for precision in (32,64,128,256,512):
            cert=arithmetic.evaluate_dag(algebraic,{},bits=precision)
            check('arbitrary precision algebraic DAG ready '+str(precision),cert['status']=='ready')
            a,c=cert['output_intervals']['root2']
            check('root2 contains exact irrational by rational squares '+str(precision),0<=a and a*a<=2<=c*c)
            a,c=cert['output_intervals']['nested']
            check('nested radical contains exact irrational by rational squares '+str(precision),
                  a*a>=1 and (a*a-1)**2<=2<=(c*c-1)**2)
            a,c=cert['output_intervals']['clip']
            check('algebraic clipping endpoint encloses sqrt2/2 '+str(precision),0<=a and 2*a*a<=1<=2*c*c)
            enclosures.append(cert)
        check('higher precision tightens all tested algebraic enclosures',all(
            left['output_intervals'][name][0]<=right['output_intervals'][name][0]<=right['output_intervals'][name][1]<=left['output_intervals'][name][1]
            for left,right in zip(enclosures,enclosures[1:]) for name in left['output_intervals']))

        critical=ExpressionBuilder();z=critical.input('z')
        root=critical.maximum(0,F(1,3)-z).sqrt().sqrt()
        critical_dag=critical.freeze({'critical':root})
        widths=[]
        for precision in (32,64,96,128):
            cert=arithmetic.evaluate_dag(critical_dag,{'z':F(1,3)},bits=precision)
            lo,hi=cert['output_intervals']['critical'];widths.append(hi-lo)
            check('double critical root converges with exact quarter rate '+str(precision),lo==0 and hi==F(1,2**(precision//4)))
        zero=ExpressionBuilder();zero_dag=zero.freeze({'zero':zero.constant(0).sqrt()})
        check('zero square root is exact and accepted',arithmetic.evaluate_dag(zero_dag,{})['output_intervals']['zero']==(0,0))

        dynamic=ExpressionBuilder();v=dynamic.input('v');l=dynamic.input('l');u=dynamic.input('u')
        dynamic_dag=dynamic.freeze({'clip':dynamic.clip(v,l,u)})
        dynamic_box={'v':(-3,3),'l':(-1,2),'u':(1,4)}
        result=arithmetic.evaluate_dag(dynamic_dag,dynamic_box)
        check('overlapping algebraic-bound semantics make no endpoint-order guess',all(
            result['output_intervals']['clip'][0]<=min(max(v,l),u)<=result['output_intervals']['clip'][1]
            for v,l,u in product((-3,0,3),(-1,2),(1,4))))
        reversed_result=arithmetic.evaluate_dag(dynamic_dag,{'v':0,'l':2,'u':1})
        check('clip is specified minmax even if endpoints reversed',reversed_result['output_intervals']['clip']==(1,1))

        literals=ExpressionBuilder();literal_dag=literals.freeze({'binary':literals.constant(1.3),'decimal':literals.constant('1.3')})
        literal_cert=arithmetic.evaluate_dag(literal_dag,{},bits=128)
        check('native binary literal is exact stored value',literal_cert['output_intervals']['binary']==(F(1.3),F(1.3)))
        lo,hi=literal_cert['output_intervals']['decimal']
        check('decimal literal keeps distinct rational meaning',lo<=F(13,10)<=hi and not lo<=F(1.3)<=hi)
        check('every computed endpoint is dyadic',all(
            value.denominator&(value.denominator-1)==0 for pair in point['node_intervals'] for value in pair))

        for name,options in (('node cap',{'max_nodes':0}),('zero work',{'max_operations':0}),
                            ('partial work',{'max_operations':3}),('precision bit cap',{'max_rational_bits':64})):
            cert=arithmetic.evaluate_dag(dag,box,bits=96,**options)
            check(name+' returns no partial interval/trace',cert['status']=='unresolved' and all(cert[k] is None
                for k in ('output_intervals','output_midpoints','output_radii','node_intervals')))
            check(name+' failure is fresh replayable',arithmetic.verify_evaluation(dag,box,cert))
        growth=ExpressionBuilder();g=growth.input('g');growth_dag=growth.freeze({'squared':g.square()})
        cap=arithmetic.evaluate_dag(growth_dag,{'g':2**80},bits=64,max_rational_bits=200)
        check('oversized intermediate is transactionally rejected',cap['status']=='unresolved' and cap['completed_nodes']==1 and cap['output_intervals'] is None)
        cap=arithmetic.evaluate_dag(growth_dag,{'g':F(1,2**220)},bits=64,max_rational_bits=200)
        check('oversized exact input rejected before operations',cap['status']=='unresolved' and cap['completed_nodes']==0)
        danger=ExpressionBuilder();d=danger.input('d');division=danger.freeze({'reciprocal':1/d})
        for name,argument in (('zero',0),('cross zero',(-1,1))):
            c=arithmetic.evaluate_dag(division,{'d':argument})
            check('division '+name+' unresolved not excluded',c['status']=='unresolved' and c['reason']=='denominator_interval_contains_zero' and not c['physical_existence_proved'])
        negative=ExpressionBuilder();n=negative.input('n');negative_dag=negative.freeze({'root':n.sqrt()})
        c=arithmetic.evaluate_dag(negative_dag,{'n':(-1,1)})
        check('sqrt interval crossing negative is unresolved without truncation',c['status']=='unresolved' and c['reason']=='sqrt_interval_not_nonnegative')
        floor=ExpressionBuilder();d=floor.input('d');floor_dag=floor.freeze({'reciprocal':1/floor.maximum(F(1,2**40),d)})
        check('positive exact floor may need greater precision',arithmetic.evaluate_dag(floor_dag,{'d':0},bits=32)['status']=='unresolved')
        check('adequate precision certifies tiny positive floor',arithmetic.evaluate_dag(floor_dag,{'d':0},bits=64)['output_intervals']['reciprocal']==(2**40,2**40))

        initial_hash=arithmetic.dag_fingerprint(dag);b.constant(123)
        check('frozen snapshot independent of subsequent construction',arithmetic.dag_fingerprint(dag)==initial_hash)
        check('frozen DAG rejects attribute mutation',rejects(lambda:setattr(dag,'outputs',())))
        other=ExpressionBuilder()
        check('foreign-builder expressions rejected',rejects(lambda:other.freeze({'foreign':x})))
        check('symbolic branch testing rejected',rejects(lambda:bool(x)))
        for label,bad in (
            ('self reference',ExpressionDAG((Node('square',(0,)),),(),(('o',0),))),
            ('wrong input declaration',replace(dag,input_names=tuple(reversed(dag.input_names)))),
            ('duplicate output',replace(dag,outputs=(dag.outputs[0],dag.outputs[0]))),
            ('unknown trig atom',ExpressionDAG((Node('constant',(),F(0)),Node('sin',(0,))),(),(('o',1),))),
            ('mutable node collection',replace(dag,nodes=list(dag.nodes))),
        ):
            check('malformed actual DAG rejected:'+label,rejects(lambda:arithmetic.evaluate_dag(bad,box)))
        for name,inputs in (('missing',{'x':1}),('extra',{'x':1,'y':1,'z':1}),('nan',{'x':float('nan'),'y':1}),
                            ('bool',{'x':True,'y':1}),('reversed',{'x':(1,0),'y':1})):
            check('invalid actual input rejected:'+name,rejects(lambda:arithmetic.evaluate_dag(dag,inputs)))
        for name,mutate in (
            ('output endpoint',lambda c:c['output_intervals'].__setitem__('sum',(F(999),F(999)))),
            ('trace',lambda c:c.update(node_intervals=())),
            ('input hash',lambda c:c.update(input_fingerprint='foreign')),
            ('scope',lambda c:c.update(physical_existence_proved=True)),
            ('operation ledger',lambda c:c.update(completed_nodes=0)),
            ('output names',lambda c:c.update(output_names=('wrong',))),
            ('precision',lambda c:c['settings'].update(bits=128)),
        ):
            corrupt=deepcopy(point);mutate(corrupt)
            payload={k:v for k,v in corrupt.items() if k!='evaluation_fingerprint'}
            corrupt['evaluation_fingerprint']=arithmetic._digest(payload)
            check('self-hashed semantic corruption rejected:'+name,not arithmetic.verify_evaluation(dag,{'x':F(2,3),'y':F(-1,7)},corrupt))
        check('changed actual point cannot reuse certificate',not arithmetic.verify_evaluation(dag,{'x':F(2,3),'y':0},point))
        changed_nodes=list(dag.nodes);changed_nodes[0]=Node('input',(),'renamed')
        changed=ExpressionDAG(tuple(changed_nodes),('renamed','y'),dag.outputs)
        check('changed actual DAG cannot reuse certificate',not arithmetic.verify_evaluation(changed,{'renamed':F(2,3),'y':F(-1,7)},point))
        no_trace=arithmetic.evaluate_dag(dag,box,include_trace=False)
        check('trace omission still freshly replayed',no_trace['node_intervals'] is None and arithmetic.verify_evaluation(dag,box,no_trace))
        keyed=ExpressionBuilder();keyed_dag=keyed.freeze({'0':keyed.constant(1)})
        key_collision=arithmetic.evaluate_dag(keyed_dag,{})
        key_collision['output_intervals']['0']=(F(999),F(999))
        key_collision['output_intervals'][0]=(F(1),F(1))
        check('nonstring duplicate cannot hide a changed named output',not arithmetic.verify_evaluation(keyed_dag,{},key_collision))

    sources=['risley_lattice/center_expression_arithmetic_2026_09_27.py','risley_lattice/validated_arithmetic.py',
        'risley_lattice/poly_dual.py','experiments/center_expression_arithmetic_control_2026_09_27.py',
        'paper/CENTER_EXPRESSION_ARITHMETIC_2026_09_27.md']
    report=dict(status='PASS',check_count=len(checks),checks=checks,exact_scalar_probe_count=len(probes),
        abstract_nested_critical_widths=list(map(str,widths)),trigonometry_deferred=True,
        optical_records_instantiated=0,optical_states_evaluated=0,optical_forward_calls=0,
        actual_optical_graph_evaluated=False,actual_optical_graph_contracted=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources if (ROOT/p).exists()})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/center_expression_arithmetic_control.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'generic arithmetic checks;',len(probes),'independent exact scalar probes')


if __name__=='__main__':main()
