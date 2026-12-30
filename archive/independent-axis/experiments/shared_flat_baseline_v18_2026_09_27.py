"""Generic exact profile controls and SYMBOLIC original-source binding only."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import shared_flat_baseline_v18_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as a
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice import reduced_transfer_graph as reduced


def independent_profile(intervals,baseline):
    """Exhaustive active-sign faces, independent of sorted breakpoint scan."""
    candidates=[]
    for states in product((-1,0,1),repeat=len(intervals)):
        lo,hi=baseline;active=[]
        for state,(left,right) in zip(states,intervals):
            if state<0:hi=min(hi,left);active.append(left)
            elif state>0:lo=max(lo,right);active.append(right)
            else:lo,hi=max(lo,left),min(hi,right)
        if lo>hi:continue
        x=min(max(sum(active)/len(active),lo),hi) if active else lo
        cost=sum((max(left-x,F(0),x-right)**2 for left,right in intervals),F(0))
        candidates.append(cost)
    return min(candidates)


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError,ArithmeticError):return True
    features=((F(1),F(-1)),)*200;values=(F(1),)*100+(F(6),)*100
    profile=k.common_baseline_profile(features,values,(1,1),(2,2))
    check('exact common baseline',profile['baseline']==F(7,2))
    check('exact full relaxed squared error',profile['minimum_squared_error']==450)
    check('attaining zero-mass dual',profile['dual_mass']==0 and profile['dual']==(F(-3,2),)*100+(F(3,2),)*100)
    check('dual support and deficit',profile['dual_support']==300 and profile['dual_deficit']==450)
    check('actual generic profile replay',k.verify_common_baseline_profile(features,values,(1,1),(2,2),profile))
    check('every pair passes full original RMS budget',all(k.common_baseline_profile(((1,-1),)*2,(left,right),(1,1),(2,2))['minimum_squared_error']<=200 for left,right in product((1,6),repeat=2)))
    check('independent row baselines fit every row',all(k.common_baseline_profile(((1,-1),),(target,),(1,1),(2,2))['minimum_squared_error']==0 for target in (1,6)))
    comparisons=0
    for targets in product((F(-2),F(1,3),F(3)),repeat=3):
        for bounds in ((F(-4),F(4)),(F(-1,2),F(2,3)),(F(3,2),F(3,2))):
            ff=((F(1,2),F(-1)),(F(-2),F(1,3)),(F(0),F(1)))
            cert=k.common_baseline_profile(ff,targets,(F(1,5),F(2,7)),(F(3,2),F(5,4)),baseline_interval=bounds)
            intervals=tuple((target-hi,target-lo) for target,(lo,hi) in zip(targets,cert['offset_intervals']))
            assert cert['minimum_squared_error']==independent_profile(intervals,bounds)
            assert cert['dual_deficit']==sum(v*v for v in cert['dual']);comparisons+=1
    check('independent active-face comparisons including singleton bounds',comparisons==81)
    bounded=k.common_baseline_profile(((1,),),(5,),(1,),(2,),baseline_interval=(0,1))
    check('endpoint baseline retains nonzero dual mass',bounded['baseline']==1 and bounded['dual_mass']==2 and bounded['minimum_squared_error']==4)
    flatmin=k.common_baseline_profile(((1,),)*2,(1,2),(0,),(3,))
    check('flat minimum and zero dual retained',flatmin['minimum_squared_error']==0 and flatmin['dual']==(0,0))
    check('profile row cap unresolved',k.common_baseline_profile(features,values,(1,1),(2,2),max_rows=0)['status']=='unresolved')
    check('float profile input rejected',refuses(lambda:k.common_baseline_profile(((.1,),),(1,),(0,),(1,))))
    # Whole-cell support on a shared radical baseline; it cancels by zero mass.
    b=a.ExpressionBuilder();q=b.input('q');z=b.input('z');baseline=(1+q.square()).sqrt()+z
    dag=b.freeze({'baseline_x':baseline,'baseline_y':2*baseline,'x0':b.constant(1),'x1':b.constant(-1)})
    inputs={'q':(-100,100),'z':(-1000,1000)}
    rows=tuple((i,0,('x0','x1')) for i in range(200));bases=('baseline_x','baseline_y')
    lows=((1,1),)*200;highs=((2,2),)*200;dual=profile['dual']
    options=dict(sample_count=200,axis_rms=(1,0))
    cert=k.certify_baseline_dual(dag,inputs,rows,bases,dual,lows,highs,values,**options)
    check('whole shared nuisance box excluded',cert['excluded'] and cert['gap']==450)
    check('two separate original axis budgets',cert['separate_axis_noise_squared']==(90000,0))
    check('baseline cancels before enclosure',cert['program']['baseline_masses']==(0,0) and cert['support_upper']==300)
    check('original domain prefix retained',cert['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('generic no optical assertion',not cert['actual_optical_exclusion_proved'] and not cert['row_qualification_verified'])
    check('whole-cell source replay',k.verify_baseline_dual(dag,inputs,rows,bases,dual,lows,highs,values,cert,**options))
    boundary=k.certify_baseline_dual(dag,inputs,rows,bases,dual,lows,highs,values,sample_count=200,axis_rms=(F(3,2),0))
    check('exact RMS boundary retained',not boundary['excluded'] and boundary['gap']**2==boundary['separate_axis_noise_squared'][0])
    # Nonzero baseline mass has to retain the actual baseline expression.
    sb=a.ExpressionBuilder();p=sb.input('p');sd=sb.freeze({'b0':p,'b1':-p,'feature':sb.constant(1)})
    sr=((0,0,('feature',)),);so=dict(sample_count=1,axis_rms=(0,0))
    pos=k.certify_baseline_dual(sd,{'p':(0,1)},sr,('b0','b1'),(2,),((1,),),((2,),),(5,),**so)
    neg=k.certify_baseline_dual(sd,{'p':(0,1)},sr,('b0','b1'),(-2,),((1,),),((2,),),(-2,),**so)
    check('positive baseline mass uses upper bound',pos['support_upper']==6 and pos['gap']==4)
    check('negative baseline mass uses lower bound',neg['support_upper']==-2 and neg['gap']==6)
    bothrows=((0,0,('feature',)),(0,1,('feature',)))
    both=k.certify_baseline_dual(sd,{'p':(0,0)},bothrows,('b0','b1'),(1,1),((1,),)*2,((2,),)*2,(3,3),sample_count=1,axis_rms=(1,1))
    check('separate-axis support boundary cannot be falsely pooled',both['gap']==2 and not both['excluded'])
    for field,value in (('excluded',1),('support_upper',F(-100)),('actual_optical_exclusion_proved',True)):
        corrupt=deepcopy(cert);corrupt[field]=value
        check('corrupt certificate '+field,not k.verify_baseline_dual(dag,inputs,rows,bases,dual,lows,highs,values,corrupt,**options))
    check('changed row value rejected',not k.verify_baseline_dual(dag,inputs,rows,bases,dual,lows,highs,(2,)+values[1:],cert,**options))
    check('changed original clock rejected',not k.verify_baseline_dual(dag,inputs,rows,bases,dual,lows,highs,values,cert,sample_count=201,axis_rms=(1,0)))
    check('duplicate row rejected',refuses(lambda:k.certify_baseline_dual(sd,{'p':(0,1)},sr+sr,('b0','b1'),(1,1),((1,),)*2,((2,),)*2,(2,2),**so)))
    check('Boolean row key rejected',refuses(lambda:k.compile_baseline_dual(sd,((False,0,('feature',)),),('b0','b1'),(1,),((1,),),((2,),))))
    check('node cap unresolved',not k.certify_baseline_dual(sd,{'p':(0,1)},sr,('b0','b1'),(1,),((1,),),((2,),),(5,),max_nodes=0,**so)['excluded'])
    check('arithmetic operation cap unresolved',not k.certify_baseline_dual(sd,{'p':(0,1)},sr,('b0','b1'),(1,),((1,),),((2,),),(5,),max_operations=0,**so)['excluded'])
    db=a.ExpressionBuilder();xx=db.input('x');bad=xx.reciprocal()
    dd=db.freeze({'b0':bad-bad,'b1':db.constant(0),'feature':db.constant(1)})
    dc=k.certify_baseline_dual(dd,{'x':(-1,1)},((0,0,('feature',)),(1,0,('feature',))),('b0','b1'),(1,-1),((1,),)*2,((2,),)*2,(10,1),sample_count=2,axis_rms=(0,0))
    check('zero baseline mass cannot erase singular original domain',not dc['excluded'] and dc['evaluation']['status']=='unresolved')
    # Independent formal baseline telescoping, with no optical numbers.
    pp,tt,aa,gg,dist=sp.symbols('p t a g d');Bs=sp.symbols('B1 B2 B3',positive=True)
    position=pp+6*tt
    for j,B in enumerate(Bs):
        position+=3*aa/B
        if j<2:position+=gg*tt
    position+=dist*tt
    formula=pp+(6+2*gg+dist)*tt+3*aa*sum(1/B for B in Bs)
    check('independent symbolic all-flat original height recurrence',sp.cancel(position-formula)==0)
    # Scalar qualification controls are generic arithmetic, not source targets.
    box={'a1':(F(-1,4),F(1,4)),'a2':(F(-1,4),F(1,4)),'a3':(F(-1,4),F(1,4)),'d_W':(50,200)}
    qr=((0,0,('unused',)),(199,1,('unused',)))
    guard=k.direct_row_qualification(box,(1,-1),qr,sample_count=200,axis_rms=(F(1,100),F(1,100)))
    check('exact generic qualification passes',guard['qualified'])
    check('v16 threshold reconstructed exactly',guard['model_output_threshold']==F(10757,3712))
    large=dict(box,a1=(F(-27,100),F(27,100)))
    check('rational cap exceeding exact tan15 refused',not k.direct_row_qualification(large,(1,-1),qr,sample_count=200,axis_rms=(0,0))['qualified'])
    check('RMS full-record allowance matters',not k.direct_row_qualification(box,(1,-1),qr,sample_count=200,axis_rms=(F(1,5),F(1,5)))['qualified'])
    check('threshold equality retained',k.direct_row_qualification(box,(F(10757,3712),),qr[:1],sample_count=200,axis_rms=(0,0))['qualified'])
    # From here onward every numerical expression/source entrypoint is barred.
    def forbidden(*args,**kwargs):raise AssertionError('Numerical physical evaluation forbidden in source controls')
    with patch.object(a,'evaluate_dag',forbidden),patch.object(k,'certify_all_flat_baseline_source',forbidden),patch.object(reduced.ReducedTransferGraph,'witness_from_theta',forbidden):
        graph=reduced.build_reduced_transfer_graph(3)
        source=k.compile_all_flat_baseline_source(graph)
        check('actual source symbolic compilation',source['status']=='ready')
        check('all18 original inputs retained',source['dag'].input_names==flat.INPUT_NAMES and len(source['dag'].input_names)==18)
        check('one baseline per axis source binding',source['declaration']['one_common_baseline_per_axis'] and len(source['declaration']['baseline_outputs'])==2)
        check('all nonlinear baseline hardware remains unknown',all(set(('n1','n2','n3','d_W','gap')).issubset(set(v)) for v in source['declaration']['baseline_dependencies'].values()))
        check('baseline independent of all nine rotor wedge coordinates',all(not set(v)&set(flat.INPUT_NAMES[:9]) for v in source['declaration']['baseline_dependencies'].values()))
        check('exact original clock and row map',source['declaration']['sample_step']==F(1,20) and source['declaration']['row_keys']==tuple((i,axis) for i in range(3) for axis in (0,1)))
        check('qualification remains explicit after symbolic binding',source['row_qualification_verified'] is False and source['declaration']['requires_every_used_row_fifteen_degree_half_margin'] is True)
        check('no mixed15 path silently asserted',source['declaration']['arbitrary_mixed_pair_path_assumed'] is False)
        check('fresh source reconstruction',k.verify_all_flat_baseline_source(graph,source))
        corrupt=deepcopy(source);corrupt['declaration']['baseline_formula']='wrong source equation'
        check('changed analytic source declaration rejected',not k.verify_all_flat_baseline_source(graph,corrupt))
        changed=deepcopy(graph);changed.dt=F(1,10)
        check('changed original clock rejected by authentication',k.compile_all_flat_baseline_source(changed)['status']=='unresolved')
        check('source node cap unresolved',k.compile_all_flat_baseline_source(graph,max_nodes=0)['status']=='unresolved')
        full=reduced.build_reduced_transfer_graph(200);fullsource=k.compile_all_flat_baseline_source(full)
        check('full original200 source compiles symbolically',fullsource['status']=='ready')
        check('all400 original rows and1200 physical features',len(fullsource['declaration']['rows'])==400 and len(fullsource['dag'].outputs)==1202)
    paths=(
        'risley_lattice/shared_flat_baseline_v18_2026_09_27.py','paper/SHARED_FLAT_BASELINE_V18_2026_09_27.md',
        'experiments/shared_flat_baseline_v18_2026_09_27.py','risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md','risley_lattice/reference_face_terminal_v17_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py','risley_lattice/joint_row_minorant_v15_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        independent_exact_profile_comparisons=comparisons,generic_200_profile_energy='450',generic_original_RMS_budget='200',
        all_generic_pair_profiles_at_most='9/2',exact_fixed_feature_profile_complete=True,
        source_rows=400,source_physical_inputs=18,source_feature_nodes=len(fullsource['dag'].nodes),source_outputs=len(fullsource['dag'].outputs),
        actual_source_formula_row_clock_binding=True,all18_unknowns_retained=True,
        optical_numerical_API_executed=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        arbitrary_mixed_fifteen_degree_path_assumed=False,source_half_margin_qualification_required=True,
        frozen_cover_integrated=False,optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,rotor_expression_evaluations=0,observations_instantiated=0)
    output=ROOT/'experiments/results/universal_attack_2026_09_27/shared_flat_baseline_v18.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({name:report[name] for name in ('status','check_count','independent_exact_profile_comparisons','source_feature_nodes','source_outputs')}))


if __name__=='__main__':main()
