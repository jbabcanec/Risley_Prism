"""Exact all-domain algebra for prior-wide optical margin sharpening.

No optical observations, parameter states, rotor trajectories, forward calls,
inverse trials or optical-graph contractor visits are performed.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Constraint,Polynomial as P
from risley_lattice.model import LO,HI
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_margin_sharpening_2026_09_27 import (
    NUP,OUTER_OUTPUT_CAP,OUTER_T_LOWER,OUTER_U_ABS,OUTER_GLASS_SLOPE,
    OUTER_SHIFT_CAP,OUTER_SLOPE_CAP,build_outer_margin_overlay,native_margin_descriptor)
from risley_lattice.validated_arithmetic import DyadicContext


def signature(graph):
    data=(graph.variable_names,graph.physical_names,str(graph.dt),graph.n_samples,
        {j:tuple(map(str,b)) for j,b in graph.rational_bounds.items()},
        [(p.variable,p.lower.export(),p.upper.export()) for p in graph.priors],
        [(c.label,c.relation,c.polynomial.export()) for c in graph.equalities+graph.inequalities])
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def main():
    import sympy as S
    checks={}
    n,x,t,u,B,Q,V,E,C,r=S.symbols('n x t u B Q V E C r',real=True)
    # EC=Q(Bt+ux-1), after C=B-t, Q(u-x)=VC and u²+t²=1.
    residual=(Q*t-V*u)*(B-t)-Q*(B*t+u*x-1)
    checks['forward_support_identity']=S.expand(residual+u*(V*(B-t)-Q*(u-x))-Q*(1-u*u-t*t))==0
    checks['root_forward_correlation_identity']=S.expand(2*B*t-t*t+x*x-1-
        (2*(B*t+u*x-1)+(u-x)**2-(u*u+t*t-1)))==0
    checks['index_forward_correlation_identity']=S.expand((2*n*t-t*t+x*x-1)-
        (2*B*t-t*t+x*x-1)-2*t*(n-B))==0
    # Exact critical root expressed as two unit-vector components.
    kappa=S.symbols('kappa',positive=True)
    small=(B-x*S.sqrt(kappa))/(1+kappa)
    companion=(x+B*S.sqrt(kappa))/(1+kappa)
    checks['critical_unit_identity']=S.cancel(small*small+companion*companion-1-(B*B+x*x-1-kappa)/(1+kappa))==0
    checks['critical_support_identity']=S.cancel(B*small+x*companion-1-(B*B+x*x-1-kappa)/(1+kappa))==0
    checks['critical_derivative_sign_identity']=S.cancel(B*companion-x*small-S.sqrt(kappa)-
        S.sqrt(kappa)*(B*B+x*x-1-kappa)/(1+kappa))==0
    checks['critical_rationalization_identity']=S.expand((B-x*S.sqrt(kappa))*(B+x*S.sqrt(kappa))-
        (1+kappa)*(1-x*x)-(B*B+x*x-1-kappa))==0
    checks['denominator_below_three_polynomial']=S.expand((3-S.Rational(3,2)*r)**2-
        (S.Rational(13,4)-r*r)-(1-r)*(23-13*r)/4)==0
    checks['native_glass_strictly_below_threshold']=all(F(float(HI[j]))<NUP and F(float(LO[j]))>=F(13,10) for j in range(9,12)) and NUP*NUP<F(13,4)
    # Thus denominator<3 and 3t+x²>=1 without any new TIR margin.

    ctx=DyadicContext(160)
    sin25,_=ctx.sincos_turns(F(5,72))
    sin18,_=ctx.sincos_turns(F(1,20))
    checks['native_beam_sine_cap']=sin25.upper<F(423,1000)
    checks['native_wedge_sine_cap']=sin18.upper<F(31,100)
    checks['outer_beam_correlated_sine_cap']=F(4473,10000)**2>F(1,5)
    checks['outer_face_correlated_sine_cap']=F(3163,10000)**2>F(1,10)
    first_bounds={}
    fixtures=(('outer',F(4473,10000),F(3163,10000),F(9487,10000),F(349,200),F(977,1000),F(213,1000),F(43,50)),
        ('native',F(423,1000),F(31,100),F(951,1000),F(1751,1000),F(473,500),F(81,250),F(4,5)))
    for label,X,H,cbar,Bbar,qbar,Rlower,ubar in fixtures:
        checks[label+'_first_monotonic_rectangle']=(F(13,10)**2*(1-H*H)>X*X and X*X+H*H<1)
        checks[label+'_first_root_and_cosine_caps']=(1-H*H<cbar*cbar and NUP*NUP-X*X<Bbar*Bbar)
        checks[label+'_first_q_upper']=X*cbar+Bbar*H<qbar<1
        checks[label+'_first_exit_root_lower']=1-qbar*qbar>Rlower*Rlower
        outgoing=qbar*cbar-Rlower*H
        checks[label+'_first_air_horizontal_cap']=outgoing<ubar
        first_bounds[label]=dict(q_upper=str(qbar),exit_root_lower=str(Rlower),horizontal_upper=str(outgoing),rounded_horizontal_cap=str(ubar))
    checks['outer_first_vertical_cap']=1-F(43,50)**2>F(51,100)**2
    checks['native_first_vertical_cap']=1-F(4,5)**2==F(3,5)**2

    # Whole-domain critical-root tests; these are exact scalar inequalities,
    # not substituted optical states or sampled trajectories.
    for label,X,tau,Bbar,cbar in (
        ('outer',F(43,50),F(9,100),F(1583,1000),F(249,250)),
        ('native',F(4,5),F(16,125),F(16137,10000),F(4959,5000))):
        checks[label+'_second_root_cap']=NUP*NUP-X*X<Bbar*Bbar
        checks[label+'_second_cosine_cap']=1-tau*tau<cbar*cbar
        checks[label+'_second_critical_test']=Bbar*tau+X*cbar<1 and tau<F(1,2)
    checks['outer_third_vertical_recurrence']=F(9,100)**2/3==F(27,10000)
    checks['native_third_vertical_recurrence']=F(16,125)**2/3==F(256,46875)

    native=native_margin_descriptor()
    incoming2_outer=(F(1,5),F(43,50)**2,1-F(9,100)**2)
    incoming2_native=(F(423,1000)**2,F(4,5)**2,1-F(16,125)**2)
    for label,squares,caps in (('outer',incoming2_outer,OUTER_GLASS_SLOPE),
                              ('native',incoming2_native,native['glass_slope_abs'])):
        checks[label+'_glass_slope_caps']=all(sq<cap*cap*(F(13,10)**2-sq) for sq,cap in zip(squares,caps))
    checks['outer_B_lower_caps']=all(F(13,10)**2-sq>lo*lo for sq,lo in zip(incoming2_outer,(F(61,50),F(97,100),F(167,200))))
    checks['outer_air_slope_first']=F(43,50)**2<F(17,10)**2*(1-F(43,50)**2)
    checks['outer_air_slope_second']=F(249,250)/F(9,100)==F(166,15)
    checks['outer_air_slope_third']=1/F(27,10000)==F(10000,27)
    checks['native_air_slope_second']=F(124,125)/F(16,125)==F(31,4) and 1-F(16,125)**2<F(124,125)**2
    checks['Q_E_upper']=F(10,9)<F(211,200)**2
    checks['D_lower_invariant']=F(69,100)>F(83,100)**2
    checks['D_upper_invariant']=NUP*NUP*F(10,9)<F(19,10)**2
    checks['normal_gap_C_lower']=F(237,250)**2<F(9,10) and F(237,250)*F(3,10)==F(711,2500)
    checks['normal_gap_C_upper']=NUP*NUP-1<F(3,2)**2
    checks['beam_norm_upper']=F(5,4)<F(28,25)**2
    checks['outer_H_transfer_cap']=2*(2*OUTER_SHIFT_CAP[0]+OUTER_SHIFT_CAP[1])+OUTER_SHIFT_CAP[2]==F(129,16)
    checks['outer_J_transfer_cap']=2*(2*OUTER_SLOPE_CAP[0]+OUTER_SLOPE_CAP[1])==F(434,15)
    checks['outer_output_bound']=8*F(11,2)+3*F(129,16)+15*F(434,15)+200*OUTER_SLOPE_CAP[2]==OUTER_OUTPUT_CAP
    shifts=native['transfer_shift_abs'];slopes=native['air_slope_abs']
    checks['native_H_transfer_cap']=2*(2*shifts[0]+shifts[1])+shifts[2]==F(301,40)
    checks['native_J_transfer_cap']=2*(2*slopes[0]+slopes[1])==F(125,6)
    checks['native_output_bound']=8*F(11,2)+3*F(301,40)+15*F(125,6)+200*slopes[2]==native['output_abs']

    graph=build_reduced_transfer_graph(3)
    original=signature(graph)
    overlay=build_outer_margin_overlay(graph)
    indices={name:i for i,name in enumerate(graph.variable_names)}
    checks['outer_overlay_ready']=overlay['status']=='ready'
    checks['all18_coordinates_retained']=overlay['retained_physical_indices']==tuple(range(18)) and overlay['retained_coordinate_count']==len(graph.variable_names)
    checks['graph_unchanged']=signature(graph)==original
    checks['native_angle_constants_never_applied_to_outer_graph']=not overlay['native18_25_improvements_applied'] and not native['applies_to_rational_angular_outer_graph']
    checks['first_E_positive_bound']=overlay['bounds'][indices['prism_0_0_0_E']][0]==F(213,1000)
    checks['third_T_new_bound']=overlay['bounds'][indices['prism_0_0_2_T']]==(-F(10000,27),F(10000,27))
    checks['outer_overlay_output_bound']=overlay['bounds'][indices['output_0_0_y']]==(-OUTER_OUTPUT_CAP,OUTER_OUTPUT_CAP)
    checks['all_new_cuts_are_quadratic']=all(c.relation=='ge' and c.polynomial.degree<=2 for c in overlay['extra_constraints']) and len(overlay['extra_constraints'])==72
    checks['every_bound_is_only_tightened']=all(graph.rational_bounds[j][0]<=lo<=hi<=graph.rational_bounds[j][1] for j,(lo,hi) in overlay['bounds'].items())
    for label in ('beam_norm_0:root','prism_0_0_0_B:root','prism_0_0_1:tangential','prism_0_0_2:unit','prism_0_0_2:shared_invariant','prism_0_0_2:transfer_consistency'):
        changed=deepcopy(graph)
        j=next(j for j,c in enumerate(changed.equalities) if c.label==label)
        c=changed.equalities[j];changed.equalities[j]=Constraint(c.label,c.polynomial+1,c.relation)
        checks['reject_changed_source_'+label]=build_outer_margin_overlay(changed)['status']=='unresolved'
    changed=deepcopy(graph);changed.inequalities.pop()
    checks['reject_missing_source_guard']=build_outer_margin_overlay(changed)['status']=='unresolved'
    changed=deepcopy(graph);changed.rational_bounds[9]=(F(13,10),F(9,5))
    checks['reject_decimal_native_glass_substitution']=build_outer_margin_overlay(changed)['status']=='unresolved'
    changed=deepcopy(graph);changed.equalities.append(Constraint('extra_synthetic_tautology',P.constant(0),'eq'))
    checks['additional_constraints_can_strengthen_source']=build_outer_margin_overlay(changed)['status']=='ready'
    narrow=dict(graph.rational_bounds)
    j=indices['prism_0_0_2_t'];narrow[j]=(narrow[j][0],F(1,1000))
    checks['new_bound_excludes_synthetic_auxiliary_cell']=build_outer_margin_overlay(graph,narrow)['status']=='excluded'
    floated=dict(graph.rational_bounds);floated[0]=(-.5,.5)
    checks['float_cell_not_silently_rationalized']=build_outer_margin_overlay(graph,floated)['status']=='unresolved'
    full=build_reduced_transfer_graph(200)
    full_overlay=build_outer_margin_overlay(full)
    checks['full200_symbolic_graph_overlay_complete']=(full_overlay['status']=='ready' and len(full_overlay['extra_constraints'])==4800 and
        len(full_overlay['bounds'])==len(full.variable_names) and full_overlay['retained_physical_indices']==tuple(range(18)))
    assert all(checks.values()),[name for name,value in checks.items() if not value]
    old_T=graph.rational_bounds[indices['prism_0_0_2_T']][1]
    old_Y=graph.rational_bounds[indices['output_0_0_y']][1]
    report=dict(status='PASS',checks=checks,number_of_checks=len(checks),first_stage_envelopes=first_bounds,
        rational_outer_scope=dict(air_vertical_lower=OUTER_T_LOWER,air_slope_abs=OUTER_SLOPE_CAP,output_abs=OUTER_OUTPUT_CAP,
            original_T3_cap=old_T,original_output_cap=old_Y,T3_cap_improvement=old_T/OUTER_SLOPE_CAP[2],output_cap_improvement=old_Y/OUTER_OUTPUT_CAP),
        native_descriptor=native,original_graph_signature=original,
        optical_state_or_observation_evaluations=0,optical_forward_calls=0,optical_inverse_trials=0,optical_graph_contractor_visits=0)
    sources=(Path(__file__),ROOT/'risley_lattice/optical_margin_sharpening_2026_09_27.py',ROOT/'risley_lattice/reduced_transfer_graph.py',
        ROOT/'paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md')
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    output=ROOT/'experiments/results/constructive_turbo_2026_09_27/optical_margin_sharpening.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,default=str,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: {len(checks)} optical-margin algebra/source controls; no optical evaluations.')
    print('Outer output cap:',OUTER_OUTPUT_CAP,' improvement factor:',float(old_Y/OUTER_OUTPUT_CAP))
    print(output)


if __name__=='__main__':main()
