"""Independent scalar proof replay, unrelated controls, source-only audit."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as S
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import row_coupling_v20_2026_09_27 as k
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
    check('positive T before any root-margin assumption',F(4,5)*F(24,25)-F(13,50)==F(127,250)>0)
    check('quarter-margin T improves beyond24over25',F(1,4)+F(13,10)**2-1==F(47,50)>F(24,25)**2)
    check('quarter-margin forward vertical stays positive',F(1,2)*F(24,25)-F(7,8)*F(13,50)==F(101,400)>F(1,4))
    qa=1+F(13,50)/F(4,5);fa=qa*(1+F(7,8)*F(13,50)/F(1,2));fs=F(21,16)/(F(24,25)*F(1,2))
    check('independent q derivative cap',qa==F(53,40)<F(4,3) and F(29,16)/F(24,25)<2)
    check('reciprocal source gain bound uses correlated factors',fa==F(15423,8000)<2)
    check('positive wedge response bounded by175over64',fs==F(175,64)<3)
    aa=[(F(0),)*3]
    qq=[]
    for j in range(3):
        qq.append(tuple(F(4,3)*aa[-1][i]+(2 if i==j else 0) for i in range(3)))
        aa.append(tuple(2*aa[-1][i]+(3 if i==j else 0) for i in range(3)))
    check('independent triangular sensitivity matrix',tuple(qq)==((2,0,0),(4,2,0),(8,4,2)))
    check('single weighted tube dominates every stage',all(all(a<=b for a,b in zip(row,(8,4,2))) for row in qq))
    check('strict half-margin anchor bound',F(71,100)**2>F(1,2))
    check('continuation leaves exact positive quarter-margin reserve',F(3,4)-(F(71,100)+F(3,20))**2==F(13,1250)>0)
    check('independent C contact envelope',F(5,4)*(F(13,50)+F(25,48))==F(937,960)<1)
    check('independent D contact envelope',F(13,50)*(1+F(13,50)*F(5,4))==F(689,2000)<F(7,20))
    check('glass derivative upper is conservative',3*F(29,16)**2/F(4,5)**3<20)
    ratio=F(21,16)/(F(24,25)*F(1,2)*F(1,4)**2)
    check('correlated response over vertical cube retains175over4',ratio==F(175,4))
    U=F(11,8);P0=(5+6*F(15,32))/50;offset=F(3,1)/F(4,5)/50
    qbar=[P0+offset]
    for _ in range(2):qbar.append(U*qbar[-1]+F(3,10)*4+offset)
    check('whole-native normalized position envelope reconstructed',tuple(qbar)==(F(37,160),F(2039,1280),F(7097,2048)))
    e=[F(0)]*4;ell=(F(3,10),F(3,10),F(1));bounds=[]
    for i in (3,2,1):e[i-1]=U**(3-i)*(F(11,20)+128*(ell[i-1]+F(7,20)*qbar[i-1]))+2*e[i]
    for i in (1,2,3):bounds.append(ratio*U**(3-i)*(ell[i-1]+qbar[i-1])+fs*e[i])
    check('independent adjoint constants match exact values',tuple(bounds)==tuple(F(v,8192) for v in (16471777,7289905,1600375)))
    check('all three rounded response caps strictly contain envelope',all(v<w for v,w in zip(bounds,k.UPPER)))

    u,v=S.symbols('u v',real=True);rr,ii=S.Integer(0),S.Integer(0)
    for lag in range(1,6):
        rr,ii=u-1+u*rr-v*ii,v+v*rr+u*ii
        expected=S.expand((u+S.I*v)**lag-1)
        check('free lag polynomial identity '+str(lag),S.expand(rr-S.re(expected))==0 and S.expand(ii-S.im(expected))==0)
    delta=((F(-1,10**7),F(1,10**7)),(F(-2,10**7),F(2,10**7)),(0,0))
    near=dict(delta_intervals=delta,distance=(50,200),native_fifteen=True,anchor_half=True)
    cost=k.coupling_cost(**near);half={**near,'delta_intervals':tuple((F(a)/2,F(b)/2) for a,b in delta)}
    check('distinct generic near-state cost is explicit',cost['upper']==F(3791,50000) and cost['lower']==-F(3791,50000))
    check('near-state bound vanishes linearly',k.coupling_cost(**half)['upper']==cost['upper']/2)
    check('missing qualification leaves nonzero difference unresolved',k.coupling_cost(**{**near,'anchor_half':False})['upper'] is None)
    edge={**near,'delta_intervals':((F(3,160),F(3,160)),(0,0),(0,0))}
    check('closed tube boundary is admitted',k.coupling_cost(**edge)['upper'] is not None)
    check('just outside tube is unresolved without other premise',k.coupling_cost(**{**edge,'delta_intervals':((F(3,160)+F(1,10**8),)*2,(0,0),(0,0))})['upper'] is None)
    ordered=k.coupling_cost(((-F(1,1000),)*2,(-F(2,1000),)*2,(0,0)),(50,200),native_fifteen=True,endpoints_half=True)
    check('ordered negative response upper keeps distance sign',ordered['upper']==-F(3,62500))
    zero=dict(delta_intervals=((0,0),)*3,distance=(1,2))
    check('identical generic states require no angle qualification',k.coupling_cost(**zero)['upper']==0)
    keys=tuple((i,0) for i in range(4));values=(1,-1,1,-1);pairs={(0,1):zero,(2,3):zero}
    context=dict(sample_count=4,axis_rms=(F(3,4),0));flows=((0,1,1),(2,3,1))
    a=k.flow_certificate(keys,values,pairs,flows[:1],**context);b=k.flow_certificate(keys,values,pairs,flows[1:],**context)
    joint=k.flow_certificate(keys,values,pairs,flows,**context)
    check('each distinct generic pair alone survives RMS budget',not a['excluded'] and not b['excluded'])
    check('joint rows repair false fit with one shared noise charge',joint['excluded'] and joint['gap']==4 and joint['separate_axis_noise_squared']==(9,0))
    boundary=k.flow_certificate(keys,values,pairs,flows,sample_count=4,axis_rms=(1,0))
    check('exact generic relaxed distance equality survives',not boundary['excluded'] and boundary['separate_axis_noise_squared']==(16,0))
    check('fresh generic flow replay',k.verify_flow_certificate(keys,values,pairs,flows,joint,**context))
    check('pair-cost serialization is deterministic and typed',type(joint['pair_specs']) is tuple and tuple(item[0] for item in joint['pair_specs'])==((0,1),(2,3)))
    check('changed generic data rejects replay',not k.verify_flow_certificate(keys,(2,-1,1,-1),pairs,flows,joint,**context))
    check('missing used direction remains unresolved',not k.flow_certificate(keys,values,{(0,1):zero},flows,**context)['excluded'])
    reject('Boolean premise cannot masquerade as integer flag',lambda:k.coupling_cost(((0,0),)*3,(1,2),native_fifteen=1))
    reject('Boolean mapping key cannot alias an original row',lambda:k.flow_certificate(keys,values,{(False,1):zero},flows[:1],**context))
    reject('opposite axes cannot be equated',lambda:k.flow_certificate(((0,0),(0,1)),(1,0),{(0,1):zero},((0,1,1),),sample_count=1,axis_rms=(0,0)))

    forbidden=AssertionError('Numerical optical operation forbidden')
    with patch.object(arithmetic,'evaluate_dag',side_effect=forbidden),patch.object(arithmetic,'verify_evaluation',side_effect=forbidden),\
         patch.object(carrier,'evaluate_dag',side_effect=forbidden),patch.object(carrier,'verify_evaluation',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden),patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden),patch.object(Polynomial,'evaluate',side_effect=forbidden),\
         patch.object(k,'certify_row_coupling_source',side_effect=forbidden):
        graph=build_reduced_transfer_graph(3);source_pairs=(((2,1),(0,1)),((0,0),(1,0)))
        compiled=k.compile_row_coupling_source(graph,source_pairs)
        check('actual three-sample source compiles symbolically',compiled['status']=='ready')
        check('actual source replay is purely symbolic',k.verify_row_coupling_source(graph,source_pairs,compiled))
        d=compiled['declaration'];bindings=d['bindings']
        check('all18 coordinates and original clock remain',len(compiled['dag'].input_names)==18 and d['sample_step']==F(1,20) and d['sample_count']==3)
        check('original row bindings align with selected original keys',tuple((v['sample'],v['axis']) for v in d['original_row_bindings'])==d['row_keys'])
        check('both pair orientations and lags bound correctly',tuple((v['orientation'],v['lag']) for v in bindings)==((1,2),(-1,1)))
        check('each actual difference has only its own prism ancestors',all(set(d['dependencies'][name])=={prefix+str(j) for prefix in ('a','h','p')} for binding in bindings for j,name in enumerate(binding['delta_outputs'],1)))
        check('every original operation node survives',compiled['dag'].nodes[:d['original_prefix_nodes']]==compiled['carrier']['dag'].nodes)
        check('symbolic source does not claim data qualification',not d['data_qualification_verified'] and not d['arbitrary_half_endpoint_segment_assumed'])
        bad=deepcopy(compiled);bad['declaration']['tube_radius']=F(1)
        check('changed tube premise rejects source replay',not k.verify_row_coupling_source(graph,source_pairs,bad))
        foreign=deepcopy(graph);foreign.dt=F(1,19)
        check('foreign source clock is refused',k.compile_row_coupling_source(foreign,source_pairs)['status']=='unresolved')
        check('opposite-axis source pair refused',k.compile_row_coupling_source(graph,(((0,0),(1,1)),))['status']=='unresolved')
        check('source resource cap preserves unresolved',k.compile_row_coupling_source(graph,source_pairs,max_nodes=0)['status']=='unresolved')

    paths=['risley_lattice/row_coupling_v20_2026_09_27.py','paper/ROW_COUPLING_V20_2026_09_27.md',
        'experiments/row_coupling_independent_audit_v20_2026_09_27.py','paper/ROW_COUPLING_INDEPENDENT_AUDIT_V20_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md','paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md','paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'risley_lattice/affine_baseline_support_v19_2026_09_27.py','risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/row_coupling_v20.json']
    report=dict(status='PASS',check_count=len(checks),checks=checks,quarter_margin_tube_weights=['8','4','2'],
        quarter_margin_tube_radius='3/20',unflattened_response_upper=['2011','890','196'],
        source_symbolic_replay_verified=True,actual_source_numeric_API_executed=False,
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/row_coupling_independent_audit_v20.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),source_nodes=compiled['node_count'])))


if __name__=='__main__':main()
