"""Free product-hull identities, generic controls, symbolic source only."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import rotor_product_support_v19_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as carrier
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def reject(name,fn):
        try:fn()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)
    t=S.symbols('t0:4',real=True);lo=S.symbols('l0:4',real=True);hi=S.symbols('h0:4',real=True)
    bits=tuple(product((0,1),repeat=4));weights=[S.prod(t[j] if b[j] else 1-t[j] for j in range(4)) for b in bits]
    point=[lo[j]+t[j]*(hi[j]-lo[j]) for j in range(4)]
    check('free common-product barycentric weights partition unity',S.expand(sum(weights)-1)==0)
    for j in range(1,4):
        expression=sum(w*(hi[0] if b[0] else lo[0])*(hi[j] if b[j] else lo[j]) for w,b in zip(weights,bits))
        check('free common-product coordinate reproduced '+str(j),S.expand(expression-point[0]*point[j])==0)
    x=S.symbols('x',nonnegative=True)
    check('tangent magnitude to sine is strictly increasing',S.simplify(S.diff(x/S.sqrt(1+x*x),x)-(1+x*x)**S.Rational(-3,2))==0)
    a,b,d=S.symbols('a b d',real=True)
    check('common distance factors complete coefficient sum',S.expand(d*a+d*b-d*(a+b))==0)
    vertices=k.product_vertices((1,3),((1,1),(1,1),(1,1)))
    check('sixteen vertices retained even with singleton amplitudes',len(vertices)==16 and len(set(vertices))==2)
    check('products cannot choose independent distances',max(-4*v[1]+v[2]+v[3] for v in vertices)==-2<2)
    comparisons=0
    amplitudes=((F(0),F(1,2)),(F(1,3),F(2,3)),(F(0),F(1)))
    vertices=k.product_vertices((F(2),F(5)),amplitudes)
    for coefficients in product((F(-2),F(0),F(3)),repeat=3):
        bound=max(sum(c*r for c,r in zip(coefficients,v[1:])) for v in vertices)
        for dd,aa,bb,cc in product((F(2),F(7,2),F(5)),(F(0),F(1,4),F(1,2)),(F(1,3),F(1,2),F(2,3)),(F(0),F(1,2),F(1))):
            assert sum(c*dd*r for c,r in zip(coefficients,(aa,bb,cc)))<=bound;comparisons+=1
    check('2187 distinct generic product-domain support comparisons',comparisons==2187)
    reject('zero distance is outside positive product contract',lambda:k.product_vertices((0,1),amplitudes))
    reject('negative amplitude is not silently signed',lambda:k.product_vertices((1,2),((-1,1),(0,1),(0,1))))

    builder=arithmetic.ExpressionBuilder();q=builder.input('q')
    dag=builder.freeze({'c1':-4*q,'c2':q,'c3':q+0})
    context=dict(coefficient_outputs=('c1','c2','c3'),distance_interval=(1,3),amplitude_intervals=((1,1),)*3,rhs=1,noise_squared=(F(1,4),0))
    proof=k.certify_product_corners(dag,{'q':(1,2)},**context)
    check('generic shared distance corner test excludes',proof['excluded'])
    check('generic conservative corner upper retains common distance',proof['support_upper']==0)
    check('independent product boxes are strictly weaker',-4*1*1+3*1*2+3*1*2==8>proof['support_upper'])
    check('all sixteen complete corner upper bounds present',len(proof['corner_upper_bounds'])==16)
    check('fresh generic corner certificate replay',k.verify_product_corners(dag,{'q':(1,2)},proof,**context))
    equality=k.certify_product_corners(dag,{'q':(1,2)},**{**context,'rhs':F(1,2)})
    check('strict two-axis noise comparison keeps equality',not equality['excluded'])
    bad=deepcopy(proof);bad['corner_upper_bounds']=bad['corner_upper_bounds'][:-1]
    check('omitted corner rejects replay',not k.verify_product_corners(dag,{'q':(1,2)},bad,**context))
    check('changed common distance rejects replay',not k.verify_product_corners(dag,{'q':(1,2)},proof,**{**context,'distance_interval':(1,4)}))
    capped=k.certify_product_corners(dag,{'q':(1,2)},**context,max_nodes=0)
    check('source cap returns unresolved without exclusion',capped['status']=='unresolved' and not capped['excluded'])
    builder2=arithmetic.ExpressionBuilder();qq=builder2.input('q');hidden=(qq-2).sqrt()
    broken=builder2.freeze({'c1':0*hidden,'c2':qq,'c3':-qq})
    check('unused original domain remains guarded',k.certify_product_corners(broken,{'q':(0,1)},**context)['status']=='unresolved')

    forbidden=AssertionError('Actual optical or rotor numerical operation forbidden')
    with patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(carrier,'evaluate_dag',side_effect=forbidden), \
         patch.object(carrier,'verify_evaluation',side_effect=forbidden), \
         patch.object(carrier,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(k,'_enclose',side_effect=forbidden), \
         patch.object(k,'certify_rotor_product_source',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2);dual=(1,0,-1,0);sector=(1,-1,1)
        compiled=k.compile_rotor_product_source(graph,dual,sector)
        check('actual symbolic source compiles without evaluations',compiled['status']=='ready')
        check('fresh actual source replay accepts',k.verify_rotor_product_source(graph,compiled,dual,sector))
        decl=compiled['declaration'];box=decl['physical_inputs']
        check('all eighteen inputs and exact clock retained',len(compiled['dag'].input_names)==18 and decl['sample_step']==F(1,20) and decl['sample_count']==2)
        check('selected coefficients and corners have only six rotor ancestors',all(set(v)<=set(k.ROTORS) for v in decl['corner_dependencies'].values()))
        check('nonzero corner actually retains all six rotor coordinates',set(decl['corner_dependencies'][k.CORNER_OUTPUTS[-1]])==set(k.ROTORS))
        check('baseline canceled with exact independent axis masses',decl['axis_masses']==(0,0))
        check('full original and reference prefix retained',compiled['dag'].nodes[:len(compiled['carrier']['dag'].nodes)]==compiled['carrier']['dag'].nodes)
        check('negative sector orients original tangent bounds',decl['magnitude_tangent_intervals'][1]==(-min(box['a2'][1],0),-box['a2'][0]))
        check('symbolic source does not claim qualification or whole-box exclusion',not decl['direct_fifteen_degree_output_qualification_verified'] and not decl['original_whole_candidate_box_excluded'])
        sector_count=0
        for signs in product((-1,1),repeat=3):
            result=k.compile_rotor_product_source(graph,dual,signs)
            assert result['status']=='ready' and all(lo<=0<=hi for name,(lo,hi) in result['declaration']['covered_sector_box'].items() if name in ('a1','a2','a3'))
            sector_count+=1
        check('all eight closed sign sectors retain zero',sector_count==8)
        narrowed=dict(box,a1=(F(1,10),F(1,5)))
        check('empty negative-sector intersection is unresolved',k.compile_rotor_product_source(graph,dual,(-1,1,1),inputs=narrowed)['status']=='unresolved')
        check('positive narrowed sector compiles',k.compile_rotor_product_source(graph,dual,(1,1,1),inputs=narrowed)['status']=='ready')
        check('nonzero axis mass is refused',k.compile_rotor_product_source(graph,(1,0,0,0),sector)['status']=='unresolved')
        check('cross-axis cancellation does not replace axiswise cancellation',k.compile_rotor_product_source(graph,(1,-1,0,0),sector)['status']=='unresolved')
        check('Boolean sector rejected',k.compile_rotor_product_source(graph,dual,(True,1,1))['status']=='unresolved')
        check('actual node cap has no partial program',k.compile_rotor_product_source(graph,dual,sector,max_nodes=0)['dag'] is None)
        bad=deepcopy(compiled);bad['declaration']['all16_common_product_vertices']=1
        check('typed Boolean declaration corruption rejects source replay',not k.verify_rotor_product_source(graph,bad,dual,sector))
        bad=deepcopy(compiled);bad['corner_bindings']=bad['corner_bindings'][:-1]
        check('missing source corner rejects replay',not k.verify_rotor_product_source(graph,bad,dual,sector))
        check('changed source dual rejected',not k.verify_rotor_product_source(graph,compiled,tuple(-v for v in dual),sector))
        check('changed source sector rejected',not k.verify_rotor_product_source(graph,compiled,dual,(-1,-1,1)))
        foreign=deepcopy(graph);foreign.dt=F(1,19)
        check('foreign source clock refused',k.compile_rotor_product_source(foreign,dual,sector)['status']=='unresolved')
        full_graph=build_reduced_transfer_graph(200);full_dual=(1,0)+tuple(0 for _ in range(396))+(-1,0)
        full=k.compile_rotor_product_source(full_graph,full_dual,sector)
        check('full200 original source compiles symbolically',full['status']=='ready')
        check('full200 all rows and all eighteen inputs retained',len(full['declaration']['row_keys'])==400 and len(full['dag'].input_names)==18)
        check('full200 selected support has at most six nonlinear coordinates',all(set(v)<=set(k.ROTORS) for v in full['declaration']['corner_dependencies'].values()))

    paths=['risley_lattice/rotor_product_support_v19_2026_09_27.py','paper/ROTOR_PRODUCT_SUPPORT_V19_2026_09_27.md',
        'experiments/rotor_product_support_v19_2026_09_27.py','paper/REVERSE_FLATTENING_GAIN_TIGHTENING_V19_2026_09_27.md',
        'paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md','paper/COMMON_BASELINE_AFFINE_RESEARCH_V18_2026_09_27.md',
        'paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md','paper/FIFTEEN_DEGREE_ORDER_HULL_V17_2026_09_27.md',
        'risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py','risley_lattice/shared_flat_baseline_v18_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py']
    report=dict(status='PASS',check_count=len(checks),checks=checks,generic_product_comparisons=comparisons,
        full200_source_nodes=full['node_count'],physical_inputs_retained=18,source_rows=400,rotor_dependency_count=6,
        closed_wedge_sectors=8,common_product_vertices=16,actual_source_symbolic_binding_verified=True,
        generic_independent_product_upper='8',generic_common_product_upper='0',
        numerical_optical_API_executed=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/rotor_product_support_v19.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200_nodes=full['node_count'],generic_comparisons=comparisons)))


if __name__=='__main__':main()
