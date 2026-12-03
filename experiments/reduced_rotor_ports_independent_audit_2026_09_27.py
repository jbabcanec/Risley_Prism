"""Independent symbolic/cell audit of reduced graph rotor port extraction.

No forward witness, ray, rotor-state sequence, screen coordinate, observation,
or inverse iteration is evaluated. Synthetic cells constrain auxiliary graph
variables directly and are not physical truth instances.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Constraint,Polynomial as P,Prior,BoundValue
from risley_lattice.model import LO,HI
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.reduced_rotor_ports import (reduced_graph_rotor_problem,
    make_reduced_rotor_cut,rotor_cut_constraint_for_cell)
from risley_lattice.rotor_cell_exclusion import propose_cell_exclusion
from risley_lattice.validated_arithmetic import DyadicContext


def graph_signature(g):
    data=dict(names=g.variable_names,physical_names=g.physical_names,
        dt=str(g.dt),samples=g.n_samples,
        bounds={str(i):[str(x) for x in pair] for i,pair in g.rational_bounds.items()},
        priors=[(p.variable,p.lower.export(),p.upper.export()) for p in g.priors],
        equalities=[(c.label,c.relation,c.polynomial.export()) for c in g.equalities],
        inequalities=[(c.label,c.relation,c.polynomial.export()) for c in g.inequalities])
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def main():
    import sympy as S
    g=build_reduced_transfer_graph(3)
    names={name:i for i,name in enumerate(g.variable_names)}
    original=graph_signature(g)
    checks={}
    h,p,a,x,y,nx,ny=S.symbols('h p a x y nx ny',real=True)
    c,ss=(1-h*h)/(1+h*h),2*h/(1+h*h)
    u0,w0=a*(1-p*p)/(1+p*p),2*a*p/(1+p*p)
    checks['symbolic_initial_tan_radius']=S.cancel(u0*u0+w0*w0-a*a)==0
    checks['symbolic_positive_initial_rotation']=S.cancel(u0+S.I*w0-a*(1+S.I*p)/(1-S.I*p))==0
    checks['symbolic_step_rotation_unit']=S.cancel(c*c+ss*ss-1)==0
    checks['symbolic_step_preserves_radius']=S.cancel((c*x-ss*y)**2+(ss*x+c*y)**2-x*x-y*y)==0
    checks['symbolic_row_pullback_orientation']=S.cancel(
        (c*nx+ss*ny)*x+(c*ny-ss*nx)*y-nx*(c*x-ss*y)-ny*(ss*x+c*y))==0
    checks['symbolic_phase_slope_monotonicity']=S.cancel(S.diff(2*p/(1-p*p),p)-2*(1+p*p)/(1-p*p)**2)==0
    answer=reduced_graph_rotor_problem(g,g.rational_bounds)
    checks['root_ports_ready']=answer['status']=='ready'
    checks['all18_preserved']=answer['retained_physical_indices']==tuple(range(18))
    checks['tan_radius_not_sine_radius']=answer['radius2']==F(1,9)
    checks['signed_speed_interval']=answer['interval']==(-F(2,3),F(2,3))
    checks['native_full_phase_outer_slope']=answer['phase_tangent_interval']==(-F(12,35),F(12,35))
    checks['both_signs_at_zero']=answer['sign_branches']==(-1,1)
    checks['graph_untouched']=graph_signature(g)==original
    checks['root_remains_unresolved']=all(propose_cell_exclusion(
        b['rows'],b['radius2'],b['interval'])['status']=='unresolved' for b in answer['branches'])

    # Independent cap proofs use the native angular endpoints and exact
    # trigonometric intervals, never the graph witness evaluator.
    ctx=DyadicContext(160)
    caps=[]
    for label,turns,upper in (
        ('speed_half_increment',F(7,80),F(2,3)),
        ('wedge_tangent',F(1,20),F(1,3)),
        ('phase_half_tangent',F(1,40),F(1,6)),
        ('beam_tangent',F(5,72),F(1,2))):
        sine,cosine=ctx.sincos_turns(turns)
        assert cosine.lower>0
        tangent=sine/cosine
        checks[label+'_native_outer_cap']=tangent.upper<upper
        caps.append(dict(label=label,turns=str(turns),tangent_interval=(str(tangent.lower),str(tangent.upper)),outer=str(upper)))
    glass=tuple(g.rational_bounds[i] for i in range(9,12))
    checks['actual_native_binary_glass']=all(pair==(F(float(LO[i])),F(float(HI[i])))
        for i,pair in zip(range(9,12),glass))
    checks['not_decimal_glass_claim']=all(pair!=(F(13,10),F(9,5)) for pair in glass)
    checks['all_nonangular_native_priors']=all(g.rational_bounds[i]==(F(float(LO[i])),F(float(HI[i])))
        for i in (9,10,11,12,13,16,17))
    for i in range(9,12):
        changed=deepcopy(g);changed.rational_bounds[i]=(F(13,10),F(9,5))
        checks[f'reject_decimal_glass_bounds_{i}']=reduced_graph_rotor_problem(
            changed,changed.rational_bounds)['status']=='unresolved'
        for kind,sign,label in (('rational',-1,'sign'),('tan_pi',1,'kind')):
            changed=deepcopy(g)
            j=next(j for j,prior in enumerate(changed.priors) if prior.variable==i)
            prior=changed.priors[j]
            changed.priors[j]=Prior(i,BoundValue(kind,prior.lower.value,sign),prior.upper)
            checks[f'reject_glass_prior_{label}_{i}']=reduced_graph_rotor_problem(
                changed,changed.rational_bounds)['status']=='unresolved'

    # Cell tightening and sign sectors, checked against independently
    # derived coefficients rather than the adapter's helper functions.
    b=dict(g.rational_bounds)
    b[names['a3']]=(F(1,20),F(1,10))
    b[names['a2_2']]=(0,F(1,200))
    b[names['p3']]=(-F(1,12),F(1,9))
    port=reduced_graph_rotor_problem(g,b)
    tlo,thi=-F(24,143),F(9,40)
    checks['asymmetric_phase_exact']=port['phase_tangent_interval']==(tlo,thi)
    checks['a2_upper_caps_radius']=port['radius2']==F(1,200)
    checks['positive_only_branch']=port['sign_branches']==(1,)
    checks['positive_phase_rows']=port['branches'][0]['rows'][:3]==(
        (0,-thi,F(1),F(0)),(0,tlo,F(-1),F(0)),(0,F(-1),F(0),F(0)))
    b[names['a3']]=(-F(1,10),-F(1,20))
    port=reduced_graph_rotor_problem(g,b)
    checks['negative_only_branch']=port['sign_branches']==(-1,)
    checks['negative_phase_rows']=port['branches'][0]['rows'][:3]==(
        (0,thi,F(-1),F(0)),(0,-tlo,F(1),F(0)),(0,F(1),F(0),F(0)))
    b[names['a2_2']]=(0,F(1,9))
    checks['a_endpoint_caps_radius']=reduced_graph_rotor_problem(g,b)['radius2']==F(1,100)

    zero=dict(g.rational_bounds)
    zero[names['a3']]=(0,0);zero[names['a2_2']]=(0,0);zero[names['p3']]=(0,0)
    for k in range(g.n_samples):
        zero[names[f'U_2_{k}']]=(0,0);zero[names[f'W_2_{k}']]=(0,0)
    z=reduced_graph_rotor_problem(g,zero)
    checks['zero_amplitude_retained']=z['radius2']==0 and z['sign_branches']==(-1,1)
    checks['zero_phase_sign_row_retained']=all(branch['rows'][2]==(0,F(-branch['sign']),0,0)
        for branch in z['branches'])
    checks['zero_cell_not_falsely_excluded']=all(propose_cell_exclusion(
        branch['rows'],0,branch['interval'])['status']=='unresolved' for branch in z['branches'])
    inconsistent=dict(zero);inconsistent[names['U_2_0']]=(F(1,10),F(1,9))
    bad=reduced_graph_rotor_problem(g,inconsistent)
    checks['zero_radius_contradictory_port_excluded']=all(propose_cell_exclusion(
        branch['rows'],0,branch['interval'])['status']=='excluded' for branch in bad['branches'])

    # Tampered encoding and incomplete/unproved boxes fail closed.
    for label in ('h2_2:value','p2_2:value','a2_2:value','U_2_0:ratio','W_2_0:ratio',
                  'U_2_1:value','W_2_2:value','rotor_norm_2_2'):
        changed=deepcopy(g)
        j=next(i for i,c in enumerate(changed.equalities) if c.label==label)
        c=changed.equalities[j]
        changed.equalities[j]=Constraint(c.label,c.polynomial+1,c.relation)
        checks['reject_corrupt_'+label]=reduced_graph_rotor_problem(changed,changed.rational_bounds)['status']=='unresolved'
    changed=deepcopy(g);changed.dt=F(1,10)
    checks['reject_wrong_grid']=reduced_graph_rotor_problem(changed,changed.rational_bounds)['status']=='unresolved'
    checks['reject_bool_prism']=reduced_graph_rotor_problem(g,g.rational_bounds,prism_index=True)['status']=='unresolved'
    checks['reject_missing_box']=reduced_graph_rotor_problem(g,None)['status']=='unresolved'
    incomplete=dict(g.rational_bounds);incomplete.pop(names['source_y'])
    checks['reject_missing_affine_coordinate']=reduced_graph_rotor_problem(g,incomplete)['status']=='unresolved'
    floating=dict(g.rational_bounds);floating[names['h3']]=(-.5,.5)
    checks['reject_float_endpoints']=reduced_graph_rotor_problem(g,floating)['status']=='unresolved'
    widened=dict(g.rational_bounds);widened[names['h3']]=(-F(1),F(1))
    checks['reject_outside_graph_box']=reduced_graph_rotor_problem(g,widened)['status']=='unresolved'

    # Supported RHS feedback, independently checking exact linear forms.
    # A common-sample combination of +U and +W has squared normal 2,
    # independent of speed. Its certified constant is dyadic >= sqrt(2)/3.
    # The sign row combined with +U instead cancels the normal exactly,
    # giving U>=0 only on the positive amplitude branch (and -U>=0 on
    # the negative branch). These are symbolic cuts, not rotor samples.
    for i in range(3):
        prefix=f'prism_{i}_'
        port=reduced_graph_rotor_problem(g,g.rational_bounds,prism_index=i)
        checks[prefix+'ports_map_physical_order']=(port['status']=='ready' and
            (port['half_tangent_index'],port['wedge_tangent_index'],port['phase_half_tangent_index'])==(i,3+i,6+i) and
            port['port_indices']==tuple((names[f'U_{i}_{k}'],names[f'W_{i}_{k}']) for k in range(g.n_samples)))
        cut=make_reduced_rotor_cut(g,g.rational_bounds,((3,F(1)),(5,F(1))),prism_index=i)
        gamma=-cut['proof']['lower']
        checks[prefix+'rhs_cut_norm_verified']=(cut['status']=='ready' and
            cut['proof']['norm_enclosure']['squared_norm_upper']==2 and gamma*gamma>=F(2,9) and
            (gamma-F(1,2**80))**2<F(2,9))
        expected=P.variable(names[f'U_{i}_0'])+P.variable(names[f'W_{i}_0'])+gamma
        rebuilt=rotor_cut_constraint_for_cell(g,g.rational_bounds,cut)
        checks[prefix+'rectangle_rhs_linear_form']=(rebuilt is not None and rebuilt.relation=='ge' and
            rebuilt.polynomial.terms==expected.terms and cut['sign_independent'])
        for sign,row in ((1,3),(-1,4)):
            label=prefix+('positive_' if sign==1 else 'negative_')
            sector=make_reduced_rotor_cut(g,g.rational_bounds,((2,F(1)),(row,F(1))),prism_index=i,sign=sign)
            checks[label+'sector_normal_cancels']=(sector['status']=='ready' and
                sector['proof']['lower']==0 and sector['required_sign']==sign and
                sector['constraint'].polynomial.terms==(sign*P.variable(names[f'U_{i}_0'])).terms)
            checks[label+'sector_broad_sign_rejected']=rotor_cut_constraint_for_cell(g,g.rational_bounds,sector) is None
            signed=dict(g.rational_bounds);signed[3+i]=(F(0),F(1,3)) if sign==1 else (-F(1,3),F(0))
            checks[label+'sector_matching_sign_allowed']=rotor_cut_constraint_for_cell(g,signed,sector) is not None
            wrong=dict(g.rational_bounds);wrong[3+i]=(-F(1,3),F(0)) if sign==1 else (F(0),F(1,3))
            checks[label+'sector_wrong_sign_rejected']=rotor_cut_constraint_for_cell(g,wrong,sector) is None
            zero_sign=dict(g.rational_bounds);zero_sign[3+i]=(F(0),F(0))
            checks[label+'zero_amplitude_sign_allowed']=rotor_cut_constraint_for_cell(g,zero_sign,sector) is not None
        # Zero sector weights are removed before sign-locality is decided.
        neutral=make_reduced_rotor_cut(g,g.rational_bounds,((2,F(0)),(3,F(1))),prism_index=i)
        checks[prefix+'zero_sector_weight_not_sign_local']=neutral['required_sign'] is None

        # Source scope is checked in every graph coordinate, including an
        # affine source coordinate unrelated to the selected rotor proof.
        local=dict(g.rational_bounds)
        for name in (f'h{i+1}',f'a{i+1}',f'p{i+1}',f'a2_{i}','source_y'):
            lo,hi=local[names[name]]
            local[names[name]]=((3*lo+hi)/4,(lo+3*hi)/4)
        scoped=make_reduced_rotor_cut(g,local,((3,F(1)),),prism_index=i)
        checks[prefix+'own_source_scope_allowed']=rotor_cut_constraint_for_cell(g,local,scoped) is not None
        for name in (f'h{i+1}',f'a{i+1}',f'p{i+1}',f'a2_{i}','source_y'):
            target=dict(local);target[names[name]]=g.rational_bounds[names[name]]
            checks[prefix+'reject_scope_broadening_'+name]=rotor_cut_constraint_for_cell(g,target,scoped) is None
        forged=deepcopy(cut)
        forged['constraint']=Constraint('fake',P.constant(-1),'ge')
        forged['proof']={'lower':F(10**6)}
        reconstructed=rotor_cut_constraint_for_cell(g,g.rational_bounds,forged)
        checks[prefix+'reported_cut_and_proof_untrusted']=(reconstructed is not None and reconstructed.polynomial.terms==expected.terms)
        changed=deepcopy(g)
        j=next(j for j,c in enumerate(changed.equalities) if c.label==f'U_{i}_1:value')
        prior=changed.equalities[j]
        changed.equalities[j]=Constraint(prior.label,prior.polynomial+1,prior.relation)
        checks[prefix+'feedback_rechecks_rotor_identity']=rotor_cut_constraint_for_cell(changed,g.rational_bounds,cut) is None
        changed=deepcopy(g);changed.variable_names[-1],changed.variable_names[-2]=changed.variable_names[-2],changed.variable_names[-1]
        checks[prefix+'feedback_binds_all_variable_names']=rotor_cut_constraint_for_cell(changed,g.rational_bounds,cut) is None

    checks['all_controls_preserve_original_graph']=graph_signature(g)==original
    assert all(checks.values()),[name for name,value in checks.items() if not value]
    report=dict(status='PASS',checks=checks,number_of_checks=len(checks),
        original_graph_signature=original,native_angular_cap_proofs=caps,
        actual_glass_prior_bounds=[[str(x) for x in pair] for pair in glass],
        scope=dict(all_constraints_of_supplied_graph_preserved=True,
                   native_glass_metadata_independently_verified=True,
                   rhs_feedback_sign_scope_and_all_three_prisms_verified=True,
                   graph_full_model_equivalence_not_reproved=True,
                   provenance_of_narrowed_cell_bounds_is_caller_obligation=True,
                   physical_state_or_observation_evaluations=0))
    paths=(Path(__file__),ROOT/'risley_lattice/reduced_rotor_ports.py',
           ROOT/'risley_lattice/reduced_transfer_graph.py',ROOT/'risley_lattice/rotor_cell_exclusion.py')
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    output=ROOT/'experiments/results/constructive_turbo_2026_09_27/reduced_rotor_ports_independent_audit.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: {len(checks)} independent symbolic and synthetic-port checks.')
    print(output)


if __name__=='__main__':main()
