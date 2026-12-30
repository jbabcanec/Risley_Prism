"""Independent free-envelope/generic controls and symbolic source replay only."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys
import sympy as S
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import global_half_row_transport_v22_2026_09_27 as k
from risley_lattice import quarter_margin_transport_v21_2026_09_27 as old
from risley_lattice import row_coupling_v20_2026_09_27 as frozen
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as carrier
from risley_lattice import phase_free_graph_energy_v22_2026_09_27 as graph_energy
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial,Constraint


def main():
    checks=[]
    def check(name,condition):assert condition,name;checks.append(name)
    def zero(name,expr):check(name,S.cancel(expr)==0)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
    check('strict rational air vertical floor',F(70,99)**2<F(1,2))
    check('half glass and longitudinal floors',F(13,10)**2-F(1,2)>F(109,100)**2)
    check('correlated direction to glass ratio',F(50,119)<F(13,20)**2)
    check('complete native Delta upper bound',1+2*F(70,99)>F(585,256))
    check('half reciprocal gain upper bound',F(1169,1000)*F(63,50)==F(73647,50000)<F(3,2))
    check('face response and vertical-cube correlation',1+F(13,48)==F(61,48) and 1/(F(24,25)*F(70,99)*F(1,2))==F(165,56))
    check('correlated glass derivative under4',F(300,109)*(1+F(13,20)**2)==F(1707,436)<4)
    check('contact C remains below5over6',F(1169,1000)*F(2831,4000)==F(3309439,4000000)<F(5,6))
    check('contact D remains below2over7',F(13,50)*(1+F(13,50)*F(13,40))==F(28197,100000)<F(2,7))
    check('combined reciprocal angular denominator',F(3,2)*F(99,35)==F(297,70))
    check('all native binary64 glass endpoints retained',F(1.3)>=F(13,10) and F(1.8)<F(29,16))

    # Reconstruct unnormalized affine geometry envelopes independently, then
    # maximize their ratios over the full d/g rectangle.
    d,g=S.symbols('distance gap',positive=True);U=S.Rational(11,8)
    q=[S.Rational(285,32)]
    for _ in range(2):q.append(U*q[-1]+g+S.Rational(39,20))
    E=[S.Integer(0)]*4;ells=(g,g,d)
    for i in (3,2,1):
        E[i-1]=U**(3-i)*(U*4+S.Rational(297,70)*(ells[i-1]+S.Rational(2,7)*q[i-1]))+S.Rational(3,2)*E[i]
    raw=tuple(S.Rational(165,56)*U**(3-i)*(ells[i-1]+S.Rational(5,6)*q[i-1])+S.Rational(61,48)*E[i] for i in (1,2,3))
    expected=(F(205774584103,12042240000),F(3942968513,376320000),F(13189539,2293760))
    for i,expr in enumerate(raw):
        polynomial=S.Poly(expr,d,g)
        check('response bound affine with positive native geometry coefficients '+str(i),polynomial.total_degree()==1 and all(z>0 for z in polynomial.coeffs()))
        corners=[S.cancel(expr/d).subs({d:dd,g:gg}) for dd,gg in product((50,200),(2,15))]
        maximum=S.cancel(expr/d).subs({d:50,g:15})
        check('complete geometry maximum '+str(i),maximum==max(corners))
        check('independent exact half response '+str(i),F(maximum)==expected[i]<k.HALF_RESPONSE_UPPER[i])
    check('global linear caps bind both pointwise and path constants',
          18+9*k.CLIP_COUPLING<F(57,2) and 11+6*k.CLIP_COUPLING<18
          and k.GLOBAL_PAIR_UPPER==(F(57,2),18,6))

    spec=dict(delta_intervals=((F(1,5),)*2,(-F(1,5),)*2,(0,0)),distance=(50,60),native_fifteen=True,endpoints_half=True)
    cost=k.global_pair_cost(**spec)
    check('unordered distant pair gets a global cost where v21 has none',old.coupling_cost(**spec)['upper'] is None and cost['upper'] is not None)
    expected_cost=60*(F(29,5)+6*k.CLIP_COUPLING*F(1,2))
    check('global max variation formula is preserved exactly',cost['upper']==expected_cost and cost['lower']==-expected_cost)
    check('one distant half anchor cannot invoke global path',k.global_pair_cost(**dict(spec,endpoints_half=False,anchor_half=True))['upper'] is None)
    check('missing native angle premise cannot invoke global path',k.global_pair_cost(**dict(spec,native_fifteen=False))['upper'] is None)
    check('generic premise flags require Boolean types',refuses(lambda:k.global_pair_cost(**dict(spec,endpoints_half=1))))
    ordered=dict(spec,delta_intervals=((-F(1,5),)*2,(-F(1,5),)*2,(0,0)))
    check('earlier signed ordered upper bound survives symmetric new cost',k.global_pair_cost(**ordered)['upper']==-F(4,625))
    eqspec=dict(delta_intervals=((0,0),)*3,distance=(50,60))
    check('identical effective states need no new angle or margin premise',k.global_pair_cost(**eqspec)['lower']==k.global_pair_cost(**eqspec)['upper']==0)

    keys=((0,0),(2,0),(3,0));values=(1,0,-1);specs={(0,1):eqspec,(1,2):eqspec};flows=((0,1,1),(1,2,1))
    context=dict(sample_count=4,axis_rms=(F(2,3),0))
    proof=k.flow_certificate(keys,values,specs,flows,**context)
    check('global flow shares and cancels original middle-row noise',proof['excluded'] and proof['row_weights']==(1,0,-1) and proof['separate_axis_noise_squared']==(F(32,9),0))
    check('flow freshly replays with typed pair-map serialization',k.verify_flow_certificate(keys,values,specs,flows,proof,**context))
    check('missing used pair remains unresolved',not k.flow_certificate(keys,values,{(0,1):eqspec},flows,**context)['excluded'])
    boundary=k.flow_certificate(keys,values,specs,flows,sample_count=8,axis_rms=(F(1,2),0))
    check('exact original-RMS equality is retained',not boundary['excluded'] and boundary['separate_axis_noise_squared']==(4,0))
    for field,value in (('excluded',1),('actual_optical_exclusion_proved',True),('aggregate_cost',F(1))):
        bad=deepcopy(proof);bad[field]=value
        check('generic replay rejects changed '+field,not k.verify_flow_certificate(keys,values,specs,flows,bad,**context))

    # Unit-step/chord identities are free algebra; no physical speed is substituted.
    h=S.symbols('h',real=True);co=(1-h*h)/(1+h*h);si=2*h/(1+h*h)
    zero('rational clock step has exact unit norm',co*co+si*si-1)
    xx,yy,cc,ss=S.symbols('x y c s',real=True)
    nr=cc+cc*xx-ss*yy-1;ni=ss+ss*xx+cc*yy
    zero('lag-minus-one recurrence keeps original complex power',nr+1-(cc*(xx+1)-ss*yy))
    zero('imaginary lag recurrence keeps original complex power',ni-(ss*(xx+1)+cc*yy))
    zero('return chord has half-angle square',S.rem(S.Poly((cc-1)**2+ss**2-2*(1-cc),ss),S.Poly(ss*ss+cc*cc-1,ss)).as_expr())
    aa=S.symbols('a',real=True)
    zero('tangent amplitude to sine square is normalized exactly',aa*aa/(1+aa*aa)*(1+aa*aa)-aa*aa)

    forbidden=AssertionError('Numerical optical/source/rotor/observation API forbidden in this audit')
    with patch.object(arithmetic,'evaluate_dag',side_effect=forbidden),patch.object(arithmetic,'verify_evaluation',side_effect=forbidden),\
         patch.object(carrier,'evaluate_dag',side_effect=forbidden),patch.object(carrier,'verify_evaluation',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden),patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden),patch.object(Polynomial,'evaluate',side_effect=forbidden),\
         patch.object(k,'certify_global_half_source',side_effect=forbidden),patch.object(k,'certify_phase_free_source',side_effect=forbidden),\
         patch.object(old,'certify_quarter_source',side_effect=forbidden),patch.object(frozen,'certify_row_coupling_source',side_effect=forbidden),\
         patch.object(graph_energy,'certify_phase_free_graph',side_effect=forbidden):
        graph=build_reduced_transfer_graph(4)
        pairs=(((3,0),(1,0)),((0,1),(2,1)))
        program=k.compile_global_half_source(graph,pairs)
        check('four-sample original global pair source compiles symbolically',program['status']=='ready')
        dec=program['declaration']
        check('global pair source fresh replay',k.verify_global_half_source(graph,pairs,program))
        check('global pair source keeps full18 and original clock',len(program['dag'].input_names)==18 and dec['sample_count']==4 and dec['sample_step']==F(1,20))
        check('global pair wrapper keeps parent DAG without domain deletion',program['dag']==program['parent_program']['dag'])
        check('global source binds endpoint requirement without convexity claim',dec['both_half_endpoints_required_for_global_bound'] is True and dec['global_bound_requires_small_tube'] is False and dec['straight_segment_admissibility_asserted'] is False)
        edges=((3,0,F(2)),(1,3,F(3,2)))
        phase=k.compile_phase_free_source(graph,edges)
        check('distinct original weighted phase-free source compiles symbolically',phase['status']=='ready')
        pd=phase['declaration']
        check('phase-free source freshly replays',k.verify_phase_free_source(graph,edges,phase))
        check('phase-free source has both axes at every selected sample',set(pd['row_keys'])=={(i,a) for i in (0,1,3) for a in (0,1)} and pd['both_axes_required_at_every_selected_sample'] is True)
        check('phase-free return ancestry exactly one speed coordinate',all(set(v)=={'h'+name.rsplit(':',1)[1]} for name,v in pd['return_dependencies'].items()))
        check('amplitude ancestry exactly its own tangent coordinate',all(set(v)=={'a'+name.rsplit(':',1)[1]} for name,v in pd['amplitude_dependencies'].items()))
        check('complete original source domain prefix retained',phase['dag'].nodes[:pd['original_prefix_nodes']]==phase['parent_program']['dag'].nodes)
        check('weighted edge lag and order are bound',tuple((r['samples'],r['weight'],r['lag']) for r in pd['return_bindings'])==(((3,0),F(2),3),((1,3),F(3,2),2)))
        check('source compilation does not qualify data or execute phase search',pd['data_qualification_verified'] is False and pd['phase_search_performed'] is False and phase['actual_optical_exclusion_proved'] is False)
        narrow=deepcopy(graph);narrow.rational_bounds[12]=(F(80),F(90));narrow.rational_bounds[5]=(F(-1,9),F(-1,10))
        narrow.equalities.append(Constraint('v22_audit_extra_source',Polynomial.variable(3)+Polynomial.variable(5),'eq'))
        restricted=k.compile_phase_free_source(narrow,edges)
        check('narrowed source coordinates remain actual declarations',restricted['status']=='ready' and restricted['declaration']['candidate_input_bounds']['d_W']==(80,90) and restricted['declaration']['candidate_input_bounds']['a3']==(-F(1,9),-F(1,10)))
        check('extra source restriction is bound without inferred existence',restricted['declaration']['original_constraints_remain_obligations'] is True and k.verify_phase_free_source(narrow,edges,restricted) and not k.verify_phase_free_source(graph,edges,restricted))
        for field,value in (('both_axes_required_at_every_selected_sample',1),('global_pair_upper',(1,1,1)),('return_formula','foreign'),('data_qualification_verified',True)):
            bad=deepcopy(phase);bad['declaration'][field]=value
            check('source reconstruction rejects '+field,not k.verify_phase_free_source(graph,edges,bad))
        foreign=deepcopy(graph);foreign.dt=F(1,21)
        check('changed original sample clock rejected',k.compile_phase_free_source(foreign,edges)['status']=='unresolved')
        check('changed edge weights reject replay',not k.verify_phase_free_source(graph,((3,0,F(3)),(1,3,F(3,2))),phase))
        check('Boolean sample alias refused',k.compile_phase_free_source(graph,((True,3,1),))['status']=='unresolved')
        check('same unordered edge cannot be duplicated',k.compile_phase_free_source(graph,((3,0,1),(0,3,1)))['status']=='unresolved')
        check('source resource limit leaves unresolved',k.compile_phase_free_source(graph,edges,max_nodes=0)['status']=='unresolved')
    paths=(
      'risley_lattice/global_half_row_transport_v22_2026_09_27.py',
      'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md',
      'experiments/global_half_row_transport_v22_2026_09_27.py',
      'experiments/results/universal_attack_2026_09_27/global_half_row_transport_v22.json',
      'paper/GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27.md',
      'experiments/results/universal_attack_2026_09_27/global_half_margin_path_v22.json',
      'paper/GLOBAL_HALF_ROW_TRANSPORT_INDEPENDENT_AUDIT_V22_2026_09_27.md',
      'experiments/global_half_row_transport_independent_audit_v22_2026_09_27.py',
      'risley_lattice/quarter_margin_transport_v21_2026_09_27.py',
      'risley_lattice/row_coupling_v20_2026_09_27.py',
      'risley_lattice/shared_flat_baseline_v18_2026_09_27.py',
      'risley_lattice/phase_free_graph_energy_v22_2026_09_27.py')
    report=dict(status='PASS',checks=len(checks),check_names=checks,source_sample_count=4,
      pair_source_nodes=program['node_count'],phase_free_source_nodes=phase['node_count'],no_defect_found=True,
      actual_source_numeric_API_executed=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,
      full18_recovery_proved=False,optical_states=0,optical_records=0,optical_expression_evaluations=0,
      optical_derivative_boxes=0,optical_forward_calls=0,optical_observations_instantiated=0,
      physical_rotor_numerical_evaluations=0,
      sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/global_half_row_transport_independent_audit_v22.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),pair_source_nodes=program['node_count'],phase_free_source_nodes=phase['node_count'],report_sha256=hashlib.sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':main()
