"""Independent generic-flow and source-only audit; optical numerics forbidden."""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
from unittest.mock import patch
from itertools import product
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import support_flow_source_v16_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as a
from risley_lattice import seven_degree_residual_minorant_v13_2026_09_27 as residual
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def main():
    checks=[]
    def check(name,ok):
        assert bool(ok),name
        checks.append(name)
    def refuses(action):
        try:action();return False
        except (ValueError,TypeError):return True
    builder=a.ExpressionBuilder();x=builder.input('x');w=builder.input('w')
    radical=(1+w.square()).sqrt()
    dag=builder.freeze({'r0':radical+x,'r1':radical-x})
    box={'x':(F(1),F(2)),'w':(-F(1),F(1))};rows=(('r0',),('r1',));flows=((0,1,F(1)),)
    program=k.compile_support_flow(dag,rows,flows,(1,),(3,))
    check('generic shared radical flow compiles',program['status']=='ready')
    check('original value-domain prefix retained',program['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('one exact collected difference is used',program['collected_differences']==1)
    proof=k.certify_support_flow(dag,box,rows,flows,(1,),(3,),(13,0),0,200)
    bound=proof['evaluation']['output_intervals'][k.COST_OUTPUT]
    check('collected radical cancellation gives sharp support upper12',bound[1]==12)
    check('generic strict gap produces conditional certificate',proof['flow_certificate']['excluded'] and not proof['optical_source_binding_verified'])
    check('generic actual-DAG proof replay',k.verify_support_flow(dag,box,rows,flows,(1,),(3,),(13,0),0,200,proof))
    natural=a.evaluate_dag(dag,box,bits=128)
    old=3*(natural['output_intervals']['r0'][1]-natural['output_intervals']['r1'][0])
    check('independent row intervals are strictly weaker',old>12)
    equality=k.certify_support_flow(dag,box,rows,flows,(1,),(3,),(12,0),0,200)
    check('exact scalar equality does not exclude',not equality['flow_certificate']['excluded'])
    rms_boundary=k.certify_support_flow(dag,box,rows,flows,(1,),(3,),(13,0),F(1,20),200)
    rms_strict=k.certify_support_flow(dag,box,rows,flows,(1,),(3,),(13,0),F(1,40),200)
    check('selected two rows keep full200 RMS normalization',rms_boundary['flow_certificate']['noise_squared']==1 and not rms_boundary['flow_certificate']['excluded'])
    check('strict shared RMS inequality is squared only after positive gap',rms_strict['flow_certificate']['noise_squared']==F(1,4) and rms_strict['flow_certificate']['excluded'])
    bad=deepcopy(proof);bad['optical_source_binding_verified']=True
    check('forged source provenance refused',not k.verify_support_flow(dag,box,rows,flows,(1,),(3,),(13,0),0,200,bad))
    bad=deepcopy(proof);bad['physical_existence_proved']=0
    check('typed semantic corruption refused',not k.verify_support_flow(dag,box,rows,flows,(1,),(3,),(13,0),0,200,bad))
    check('changed named row map refused',not k.verify_support_flow(dag,box,tuple(reversed(rows)),flows,(1,),(3,),(13,0),0,200,proof))
    check('changed flow orientation refused',not k.verify_support_flow(dag,box,rows,((1,0,F(1)),),(1,),(3,),(13,0),0,200,proof))
    check('zero flow proposal refused',refuses(lambda:k.compile_support_flow(dag,rows,((0,1,0),),(1,),(3,))))
    check('negative flow proposal refused',refuses(lambda:k.compile_support_flow(dag,rows,((0,1,-1),),(1,),(3,))))
    check('float flow coefficient refused',refuses(lambda:k.compile_support_flow(dag,rows,((0,1,1.),),(1,),(3,))))
    check('node resource cap returns unresolved',k.compile_support_flow(dag,rows,flows,(1,),(3,),max_nodes=1)['status']=='unresolved')
    capped=k.certify_support_flow(dag,box,rows,flows,(1,),(3,),(13,0),0,200,max_operations=0)
    check('arithmetic cap has no flow certificate',capped['status']=='unresolved' and capped['flow_certificate'] is None)
    badbuilder=a.ExpressionBuilder();xx=badbuilder.input('x');badbuilder.constant(0).reciprocal()
    invalid=badbuilder.freeze({'r0':xx,'r1':xx})
    invalid_proof=k.certify_support_flow(invalid,{'x':(0,1)},rows,flows,(1,),(3,),(1,0),0,200)
    check('cancelled unused reciprocal remains a domain failure',invalid_proof['status']=='unresolved')
    # A path flow cancels shared intermediate noise exactly once.
    equal=a.ExpressionBuilder();t=equal.input('t');edag=equal.freeze({'z':t})
    erows=(('z',),)*3;path=((0,1,F(1)),(1,2,F(1)))
    pathproof=k.certify_support_flow(edag,{'t':(-1,1)},erows,path,(1,),(3,),(1,1000,0),F(1,20),200)
    p=pathproof['flow_certificate']
    check('path noise telescopes at shared middle sample',p['divergence']==(F(1),F(0),-F(1)) and p['functional']==1)
    check('path uses one full-record shared RMS budget',p['noise_squared']==1 and not p['excluded'])
    # Independent nonsymmetric slope-box comparison across a full rational grid.
    b=a.ExpressionBuilder();X=b.input('X');Y=b.input('Y');Q=b.input('Q');V=b.input('V')
    shared=(1+Q.square()).sqrt()
    gd=b.freeze({'00':shared+X,'01':V,'10':shared,'11':V+Y,'20':shared-X,'21':V-Y})
    gr=(('00','01'),('10','11'),('20','21'));gf=((0,1,F(2)),(1,2,F(3)),(0,2,F(1,2)))
    gb={'X':(1,2),'Y':(-1,1),'Q':(-1,1),'V':(-2,2)}
    gc=k.certify_support_flow(gd,gb,gr,gf,(1,2),(3,4),(0,0,0),0,200)
    upper=gc['evaluation']['output_intervals'][k.COST_OUTPUT][1];comparisons=0
    for Xv,Yv in product((F(1),F(5,4),F(3,2),F(7,4),F(2)),(F(-1),F(-1,2),F(0),F(1,2),F(1))):
        direct=18*Xv+(22*Yv if Yv>=0 else 5*Yv)
        assert direct<=upper;comparisons+=1
    check('aggregate whole-cell upper encloses independent nonsymmetric support formula',comparisons==25 and upper>=58)
    check('generic bound does not assert its derivative premise',not gc['slope_premise_verified'])

    # Source-free proof of every exact unit-rotor operation used by the adapter.
    h,p,C,S=sp.symbols('h p C S',real=True)
    C0=(1-p*p)/(1+p*p);S0=2*p/(1+p*p)
    cs=(1-h*h)/(1+h*h);sn=2*h/(1+h*h)
    check('initial positive phase half-tangent identity',sp.cancel(C0*C0+S0*S0-1)==0)
    check('positive speed half-tangent identity',sp.cancel(cs*cs+sn*sn-1)==0)
    check('one recurrence preserves unit norm identically',sp.cancel((cs*C-sn*S)**2+(sn*C+cs*S)**2-C*C-S*S)==0)
    check('fixed distance scaling converts effective-sine gradient units',sp.cancel(sp.Symbol('d')*sp.Symbol('H')/sp.Symbol('d')-sp.Symbol('H'))==0)
    forbidden=AssertionError('Optical or rotor numerical evaluation forbidden')
    patches=[patch.object(ReducedTransferGraph,name,side_effect=forbidden) for name in ('evaluate','witness_from_theta','observation_constraints')]
    patches += [patch.object(obj,name,side_effect=forbidden) for obj,name in (
        (Polynomial,'evaluate'),(a,'evaluate_dag'),(k,'certify_support_flow'),(k,'certify_seven_degree_flow_source'))]
    for pch in patches:pch.start()
    try:
        graph=build_reduced_transfer_graph(4);actual_flows=((3,0,F(2)),(0,2,F(1,3)),(3,0,F(1,7)))
        actual=k.compile_seven_degree_flow_source(graph,1,actual_flows)
        check('actual sparse source-only compiler succeeds',actual['status']=='ready')
        d=actual['declaration'];names=tuple(residual.NATIVE_ORDER_NAMES)
        check('feature DAG retains all18 original physical inputs',tuple(actual['feature_dag'].input_names)==names and len(names)==18)
        check('actual ordered sample-axis mapping retained',d['sample_indices']==(0,2,3) and d['row_keys']==((0,1),(2,1),(3,1)))
        check('duplicate edges and exact weights remap correctly',d['local_flows']==((2,0,F(2)),(0,1,F(1,3)),(2,0,F(1,7))))
        check('sample clock and full count authenticated',d['sample_count']==4 and d['sample_step']==F(1,20))
        check('feature graph has no target input placeholders',all(not name.startswith('residual:y:') for name in actual['feature_dag'].input_names))
        check('carrier targets remain formal authentication symbols',len(actual['carrier']['dag'].input_names)==21 and d['original_optical_source_reconstructed'])
        check('all three physical slots separately bound',{r['physical_prism'] for r in d['feature_bindings']}=={1,2,3})
        check('source replay succeeds without any numerical evaluation',k.verify_seven_degree_flow_source(graph,1,actual_flows,actual))
        check('foreign axis cannot replay',not k.verify_seven_degree_flow_source(graph,0,actual_flows,actual))
        check('foreign flow endpoints cannot replay',not k.verify_seven_degree_flow_source(graph,1,((0,3,F(2)),),actual))
        changed=deepcopy(graph);changed.dt=F(1,21)
        check('foreign exact clock cannot authenticate',not k.verify_seven_degree_flow_source(changed,1,actual_flows,actual))
        changed=deepcopy(graph);changed.inequalities.append(Constraint('v16independent',Polynomial.variable(16),'ge'))
        check('extra source restriction binds source identity',not k.verify_seven_degree_flow_source(changed,1,actual_flows,actual))
        bad=deepcopy(actual);bad['declaration']['all18_parameters_retained']=1
        check('typed optical metadata forgery refused',not k.verify_seven_degree_flow_source(graph,1,actual_flows,bad))
        bad=deepcopy(actual);bad['declaration']['lower']=(F(1),)*3
        check('unauthenticated stronger slope box refused',not k.verify_seven_degree_flow_source(graph,1,actual_flows,bad))
        capped=k.compile_seven_degree_flow_source(graph,1,actual_flows,max_nodes=1)
        check('source compiler cap has no usable DAG',capped['status']=='unresolved' and capped['dag'] is None)
        check('source scope remains restricted and nonexistential',d['source_complement_unresolved'] and not d['native_angular_membership_proved'] and not d['physical_existence_proved'])
    finally:
        for pch in reversed(patches):pch.stop()
    paths=('risley_lattice/support_flow_source_v16_2026_09_27.py','risley_lattice/monotone_sample_transport_v16_2026_09_27.py',
        'paper/SUPPORT_FLOW_SOURCE_V16_2026_09_27.md','experiments/support_flow_source_v16_control_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/support_flow_source_v16_control.json',
        'risley_lattice/seven_degree_residual_minorant_v13_2026_09_27.py',
        'paper/SEVEN_DEGREE_GENERATOR_GAP_2026_09_27.md','paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SUPPORT_FLOW_SOURCE_INDEPENDENT_AUDIT_V16_2026_09_27.md',
        'experiments/support_flow_source_independent_audit_v16_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_support_comparisons=comparisons,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,observations_instantiated=0,actual_optical_numerical_api_executed=False,
        actual_rotor_numerical_evaluations=0,full18_inverse_proved=False,
        source_sha256={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/support_flow_source_independent_audit_v16.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),support_comparisons=comparisons)))


if __name__=='__main__':main()
