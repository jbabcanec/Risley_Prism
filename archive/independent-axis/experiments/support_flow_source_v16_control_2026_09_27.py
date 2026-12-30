"""Generic shared-cost controls and symbolic-only optical feature compilation."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import support_flow_source_v16_2026_09_27 as gate
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice import partial_inner_minorant_v13_2026_09_27 as partial
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial,Constraint


def main():
    checks=[]
    def check(name,value):assert value,name;checks.append(name)
    def refuses(call):
        try:call()
        except (ValueError,TypeError):return True
        return False
    b=arithmetic.ExpressionBuilder();h=b.input('generic_h');q=b.input('generic_q')
    shared=h.square()+q
    dag=b.freeze({'a':shared,'b':shared+1,'c':shared+2})
    rows=(('a',),('b',),('c',));flows=((2,1,F(1)),(1,0,F(1)))
    box=dict(generic_h=(-F(2),F(3)),generic_q=(-F(4),F(5)))
    args=(dag,box,rows,flows,(F(1),),(F(2),),(F(0),F(1),F(5)),F(1,100),200)
    c=gate.certify_support_flow(*args)
    check('generic aggregate support enclosure ready',c['status']=='ready')
    check('exact shared polynomial differences collected',c['program']['collected_differences']==2)
    check('whole-domain aggregate upper bound is sharp4',c['evaluation']['output_intervals'][gate.COST_OUTPUT][1]==F(4))
    check('RMS strict exclusion follows from aggregate gap',c['flow_certificate']['excluded'] and c['flow_certificate']['gap']==1)
    check('single shared noise charge uses original200 rows',c['flow_certificate']['noise_squared']==F(1,25))
    check('generic source and slope provenance remain conditional',not c['optical_source_binding_verified'] and not c['slope_premise_verified'])
    check('fresh generic exact replay',gate.verify_support_flow(*args,c))
    nofit=gate.certify_support_flow(dag,box,rows,flows,(1,),(2,),(0,F(3,2),3),F(1,100),200)
    check('compatible affine slope remains unresolved',not nofit['flow_certificate']['excluded'])
    backwards=gate.certify_support_flow(dag,box,rows,((0,2,F(1)),),(1,),(2,),(2,1,0),0,200)
    check('negative directed cost upper bound is retained',backwards['evaluation']['output_intervals'][gate.COST_OUTPUT][1]==-F(2))
    check('decreasing generic data violates positive slopes',backwards['flow_certificate']['excluded'])
    duplicate=(('a',),('a',))
    exact=gate.certify_support_flow(dag,box,duplicate,((0,1,F(1)),),(1,),(2,),(1,-1),1,2)
    check('identical feature nodes give exactzero support',exact['evaluation']['output_intervals'][gate.COST_OUTPUT]==(0,0))
    check('RMS boundary equality survives',not exact['flow_certificate']['excluded'] and exact['flow_certificate']['gap']**2==exact['flow_certificate']['noise_squared'])
    strict=gate.certify_support_flow(dag,box,duplicate,((0,1,F(1)),),(1,),(2,),(1,-1),F(99,100),2)
    check('strictly smaller RMS ball excludes identical features',strict['flow_certificate']['excluded'])
    limited=gate.certify_support_flow(*args,max_operations=0)
    check('arithmetic exhaustion never returns a partial flow proof',limited['status']=='unresolved' and limited['flow_certificate'] is None)
    capped=gate.compile_support_flow(dag,rows,flows,(1,),(2,),max_nodes=2)
    check('compile node exhaustion unresolved',capped['status']=='unresolved' and capped['dag'] is None)
    for malformed in (((True,1,F(1)),),((1,1,F(1)),),((1,0,F(-1)),),((1,0,0.5),)):
        check('malformed flow refused '+str(malformed),refuses(lambda:gate.compile_support_flow(dag,rows,malformed,(1,),(2,))))
    changed=deepcopy(c);changed['flow_certificate']['noise_squared']=0
    check('forged shared noise refused',not gate.verify_support_flow(*args,changed))
    changed=deepcopy(c);changed['program']['feature_rows']=tuple(reversed(rows))
    check('forged feature row mapping refused',not gate.verify_support_flow(*args,changed))
    changed=deepcopy(c);changed['program']['original_prefix_retained']=1
    check('typed semantic corruption refused',not gate.verify_support_flow(*args,changed))
    comparisons=0
    for hv,qv,slope in product((-2,0,3),(-4,0,5),(F(1),F(3,2),F(2))):
        x=tuple(F(hv*hv+qv+i) for i in range(3));f=tuple(slope*t for t in x)
        assert sum(w*(f[i]-f[j]) for i,j,w in flows)<=4
        comparisons+=1
    check('27 independent generic shared-shift comparisons',comparisons==27)
    # Exact, free rational rotor identities. No physical rotor is substituted.
    hs,ps,C,S=sp.symbols('h p C S')
    cp=(1-ps*ps)/(1+ps*ps);sp0=2*ps/(1+ps*ps)
    cs=(1-hs*hs)/(1+hs*hs);sn=2*hs/(1+hs*hs)
    check('free phase unit identity',sp.cancel(cp*cp+sp0*sp0-1)==0)
    check('free step unit identity',sp.cancel(cs*cs+sn*sn-1)==0)
    check('free recurrence preserves unit norm',sp.cancel((cs*C-sn*S)**2+(sn*C+cs*S)**2-C*C-S*S)==0)
    A,t=sp.symbols('A t',nonzero=True)
    check('free sine-chart feature cancellation',sp.cancel((A/t)*C/(1/t)-A*C)==0)
    failure=AssertionError('Optical and physical rotor numerical evaluation forbidden')
    guards=[patch.object(ReducedTransferGraph,n,side_effect=failure) for n in ('evaluate','witness_from_theta','observation_constraints')]
    guards += [patch.object(obj,n,side_effect=failure) for obj,n in ((Polynomial,'evaluate'),
        (arithmetic,'evaluate_dag'),(smooth,'evaluate_smooth_dag'),(smooth,'enclose_taylor'),
        (partial,'certify_partial_minorant'),(gate,'certify_support_flow'),(gate,'certify_seven_degree_flow_source'))]
    for guard in guards:guard.start()
    try:
        graph=build_reduced_transfer_graph(3);flow=((2,1,F(1,3)),(1,0,F(2,3)))
        src=gate.compile_seven_degree_flow_source(graph,1,flow)
        check('actual second-axis source compiles without data',src['status']=='ready')
        check('actual source replay',gate.verify_seven_degree_flow_source(graph,1,flow,src))
        check('all18 unknown physical inputs retained',len(src['dag'].input_names)==18 and src['declaration']['all18_parameters_retained'])
        check('actual sample-axis keys retained',src['declaration']['row_keys']==((0,1),(1,1),(2,1)))
        check('source cost has no optical ray roots',all(node.op!='sqrt' for node in src['dag'].nodes))
        check('unused hardware remains in source domain',all(n in src['declaration']['physical_input_bounds'] for n in ('n1','n2','n3','gap','b_x','b_y','source_x','source_y')))
        check('source complement explicitly unresolved',src['declaration']['source_complement_unresolved'] and not src['declaration']['native_angular_membership_proved'])
        changed=deepcopy(src);changed['declaration']['sample_step']=F(1,21)
        changed['fingerprint']=gate.corners._digest(changed['declaration'])
        check('self-hashed clock alteration refused',not gate.verify_seven_degree_flow_source(graph,1,flow,changed))
        check('different axis cannot reuse source',not gate.verify_seven_degree_flow_source(graph,0,flow,src))
        check('different flow weight cannot reuse source',not gate.verify_seven_degree_flow_source(graph,1,((2,1,F(1,2)),(1,0,F(1,2))),src))
        altered=deepcopy(graph);altered.inequalities.append(Constraint('extra_v16',Polynomial.variable(16),'ge'))
        check('additional original source restriction remains bound',not gate.verify_seven_degree_flow_source(altered,1,flow,src))
        full=gate.compile_seven_degree_flow_source(build_reduced_transfer_graph(200),0,tuple((k,0,F(1,200)) for k in range(1,200)))
        check('full200 direct feature source compiles',full['status']=='ready')
        shape=dict(physical_inputs=len(full['dag'].input_names),samples=len(full['declaration']['sample_indices']),
            flows=len(full['declaration']['original_flows']),feature_nodes=len(full['feature_dag'].nodes),
            cost_nodes=full['node_count'],authenticated_optical_nodes=full['carrier']['node_count'])
        check('all200 rows and199 direct flow edges retained',shape['samples']==200 and shape['flows']==199 and shape['physical_inputs']==18)
    finally:
        for guard in reversed(guards):guard.stop()
    paths=('risley_lattice/support_flow_source_v16_2026_09_27.py',
        'risley_lattice/monotone_sample_transport_v16_2026_09_27.py',
        'experiments/support_flow_source_v16_control_2026_09_27.py',
        'paper/SUPPORT_FLOW_SOURCE_V16_2026_09_27.md',
        'risley_lattice/seven_degree_residual_minorant_v13_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'paper/SEVEN_DEGREE_GENERATOR_GAP_2026_09_27.md',
        'paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,full200=shape,
        generic_exact_comparisons=comparisons,generic_aggregate_cost='4',
        actual_optical_or_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/support_flow_source_v16_control.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200=shape)))


if __name__=='__main__':main()
