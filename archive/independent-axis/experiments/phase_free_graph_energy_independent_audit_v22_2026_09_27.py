"""Independent exact graph audit; unrelated generic values, no optical calls."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import phase_free_graph_energy_v22_2026_09_27 as K


def main():
    names=[]
    def check(name, value):
        assert value, name
        assert name not in names
        names.append(name)
    def refuses(fn):
        try:fn()
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
        return False

    ids=(2,5,9,12,17)
    rows=((2,F(0),F(0)),(5,F(1),F(0)),(9,F(1),F(2)),(12,F(0),F(2)),(17,F(7),F(-3)))
    edges=((2,5,F(1,2)),(5,9,F(1,2)),(9,12,F(1,2)),(12,2,F(1,2)))
    returns=((F(1,2),F(1,4),F(0)),(F(1,4),F(1,2),F(1,3)))*2
    kw=dict(sample_count=25,axis_rms=(F(1,10),F(1,20)),
        response_caps=(F(2),F(3),F(5,2)),
        amplitude_intervals=((F(1,100),F(1,20)),(F(0),F(1,30)),(F(1,80),F(1,40))),
        distance_interval=(F(2),F(3)),return_caps=returns,
        pair_bound_mode='global_half',tube_radius=F(0),laplacian_upper=F(2),bits=20,
        source_tag='independent_weighted_cycle_and_isolated_row')
    got=K.certify_phase_free_graph(rows,edges,**kw)
    check('distinct_weighted_cycle_excludes_with_varying_caps',got['excluded'])
    check('fresh_actual_context_replays',K.verify_phase_free_graph(rows,edges,got,**kw))
    loc={i:j for j,i in enumerate(ids)}
    D=S.zeros(len(edges),len(ids)); W=S.zeros(len(edges))
    for e,(i,j,w) in enumerate(edges):D[e,loc[i]]=-1;D[e,loc[j]]=1;W[e,e]=S.Rational(w.numerator,w.denominator)
    lap=D.T*W*D; psd=2*S.eye(len(ids))-lap
    Y=S.Matrix([[x,y] for _,x,y in rows])
    energy=S.trace(Y.T*lap*Y)
    check('independent_incidence_energy_is_five',energy==5 and got['data_energy']==5)
    minor_count=0
    for size in range(1,len(ids)+1):
        for subset in combinations(range(len(ids)),size):
            assert psd.extract(subset,subset).det()>=0
            minor_count+=1
    check('all31_principal_minors_independently_certify_spectral_bound',minor_count==31 and got['spectral_bound_verified'])
    alternating=S.Matrix([1,-1,1,-1,0])
    check('independent_laplacian_upper_is_attained',lap*alternating==2*alternating)
    check('zero_spectral_pivot_retained',0 in got['spectral_psd_pivots'])
    too_small=K.certify_phase_free_graph(rows,edges,**dict(kw,laplacian_upper=F(199,100)))
    check('strictly_understated_spectral_bound_refused',not too_small['excluded'] and too_small['reason']=='spectral_bound_not_psd')
    bad_zero=K._psd(((F(0),F(1)),(F(1),F(2))),100,100)
    check('zero_pivot_nonzero_column_refused',bad_zero[0] is False)

    moments=tuple(sum(w*q[j]**2 for (_,_,w),q in zip(edges,returns)) for j in range(3))
    check('independent_variable_return_moments',moments==(F(5,16),F(5,16),F(1,9)) and got['rotor_energy_moments']==moments)
    roots=got['moment_root_upper']; quantum=F(1,2**kw['bits'])
    check('all_three_roots_are_independently_outward_and_one_quantum_tight',
        all((max(F(0),r-quantum))**2<=m<=r*r for r,m in zip(roots,moments)))
    vertex_values=[]
    for dd in kw['distance_interval']:
        for aa in product(*kw['amplitude_intervals']):
            vertex_values.append(2*dd*sum(c*a*r for c,a,r in zip(kw['response_caps'],aa,roots)))
    check('independent16_common_distance_support_matches',
        len(vertex_values)==16 and max(vertex_values)**2==got['physical_energy_upper'])
    noise=25*2*(F(1,10)**2+F(1,20)**2)
    check('original25_not_selected5_controls_noise',noise==F(5,8) and got['noise_squared']==noise)
    widened=K.certify_phase_free_graph(rows,edges,**dict(kw,distance_interval=(F(2),F(20))))
    check('whole_product_cell_widening_retains_candidate',not widened['excluded'] and widened['physical_energy_upper']>got['physical_energy_upper'])
    more_original=K.certify_phase_free_graph(rows,edges,**dict(kw,sample_count=100))
    check('larger_original_RMS_count_can_remove_gap',not more_original['excluded'] and more_original['noise_squared']==F(5,2))
    shifted=tuple((i,x+101,y-F(23,7)) for i,x,y in rows)
    shiftproof=K.certify_phase_free_graph(shifted,edges,**kw)
    check('both_unknown_baselines_cancel_independently',shiftproof['data_energy']==got['data_energy'] and shiftproof['excluded'])
    reversed_edges=tuple((j,i,w) for i,j,w in edges)
    reversed_proof=K.certify_phase_free_graph(rows,reversed_edges,**kw)
    check('graph_orientation_does_not_change_energy_or_noise',
        reversed_proof['data_energy']==got['data_energy'] and reversed_proof['noise_squared']==got['noise_squared'])

    # Exact original RMS error witness in the top graph eigenspace.
    errors=tuple((i,F(1,4)*v,F(1,2)*v) for i,v in zip(ids,(1,-1,1,-1,0)))
    eproof=K.certify_phase_free_graph(errors,edges,**dict(kw,
        amplitude_intervals=((0,0),)*3,axis_rms=(F(1,10),F(1,5))))
    check('separate_axis_RMS_pool_bound_can_be_attained',
        sum(x*x for _,x,y in errors)==25*F(1,10)**2
        and sum(y*y for _,x,y in errors)==25*F(1,5)**2)
    check('zero_physical_energy_exact_noise_boundary_survives',
        not eproof['excluded'] and eproof['physical_energy_upper']==0
        and eproof['data_energy']==eproof['noise_squared']==F(5,2))
    no_error=K.certify_phase_free_graph(errors,edges,**dict(kw,amplitude_intervals=((0,0),)*3,axis_rms=(0,0)))
    check('same_generic_variation_excludes_zero_signal_zero_noise',no_error['excluded'])
    constants=tuple((i,F(13),F(-11)) for i in ids)
    constantproof=K.certify_phase_free_graph(constants,edges,**dict(kw,amplitude_intervals=((0,0),)*3,axis_rms=(0,0)))
    check('constant_records_and_zero_products_preserved',not constantproof['excluded'] and constantproof['data_energy']==0)

    # Free unit-circle algebra, no rotor or physical phase is instantiated.
    c,s,u,v=S.symbols('c s u v')
    dx=c*u-s*v-c;dy=s*u+c*v-s
    ideal=S.groebner([c*c+s*s-1,u*u+v*v-1],c,s,u,v)
    check('phase_elimination_is_exact_free_circle_identity',ideal.reduce(S.expand(dx*dx+dy*dy-2*(1-u)))[1]==0)
    xx=S.symbols('x0:4');zz=S.symbols('z0:4')
    defect=sum(x*x for x in xx)*sum(z*z for z in zz)-sum(x*z for x,z in zip(xx,zz))**2
    squares=sum((xx[i]*zz[j]-xx[j]*zz[i])**2 for i in range(4) for j in range(i+1,4))
    check('stacked_edge_Cauchy_defect_is_sum_of_squares',S.expand(defect-squares)==0)

    common=K.certify_phase_free_graph(rows,edges,**dict(kw,return_caps=((F(1,4),F(1,3),F(1,5)),)*4))
    common_term=3*sum(c*a[1]*q for c,a,q in zip(kw['response_caps'],kw['amplitude_intervals'],(F(1,4),F(1,3),F(1,5))))
    check('common_return_branch_keeps_one_exact_radical',
        common['physical_energy_upper']==4*F(2)*common_term**2 and common['moment_root_upper'] is None)
    local=K.certify_phase_free_graph(rows,edges,**dict(kw,pair_bound_mode='local_tube'))
    check('missing_local_tube_is_unresolved',not local['excluded'] and local['reason']=='tube_guard_unproved')
    check('global_mode_retains_both_axis_half_margin_obligation',
        got['both_axis_endpoint_half_margins_required'] is True and got['endpoint_qualification_verified'] is False
        and got['local_tube_required'] is False)
    check('return_caps_and_response_constants_remain_unverified',
        got['rotor_return_caps_verified'] is False and got['physical_response_caps_verified'] is False)
    for cap,value in (('max_nodes',4),('max_edges',3),('max_operations',0),('max_rational_bits',2)):
        capped=K.certify_phase_free_graph(rows,edges,**dict(kw,**{cap:value}))
        check(cap+'_resource_failure_preserves_candidate',not capped['excluded'] and capped['status']=='unresolved')
    check('strict_two_radical_equality_and_positive_gap',
        not K.strict_root_sum(18,2,8) and K.strict_root_sum(F(18001,1000),2,8)
        and not K.strict_root_sum(17,2,8))
    check('return_cap_wrap_crossing_and_zero_are_exact_scalar_bounds',
        K.rational_return_cap((F(2999,1000),F(3001,1000)),3)==F(11,3500)
        and K.rational_return_cap((3,3),3)==0 and K.rational_return_cap((-7,8),3)==1)
    for field,value in (('source_binding_verified',True),('excluded',1),('data_energy',F(51,10))):
        corrupted=deepcopy(got);corrupted[field]=value
        check('replay_rejects_'+field,not K.verify_phase_free_graph(rows,edges,corrupted,**kw))
    for field,value in (('axis_rms',(F(1,9),F(1,20))),('sample_count',26),('source_tag','foreign'),
                        ('return_caps',tuple(reversed(returns))),('laplacian_upper',F(3))):
        check('fresh_caller_binds_'+field,not K.verify_phase_free_graph(rows,edges,got,**dict(kw,**{field:value})))
    check('duplicate_reverse_edge_rejected',refuses(lambda:K.certify_phase_free_graph(rows,edges+((5,2,F(1)),),**dict(kw,return_caps=returns+(returns[0],)))))
    check('missing_second_axis_rejected',refuses(lambda:K.certify_phase_free_graph(((2,0),(5,1)),edges,**kw)))
    check('Boolean_original_count_rejected',refuses(lambda:K.certify_phase_free_graph(rows,edges,**dict(kw,sample_count=True))))
    check('negative_graph_weight_rejected',refuses(lambda:K.certify_phase_free_graph(rows,((2,5,-1),),**dict(kw,return_caps=(returns[0],)))))
    check('false_physical_scope_not_promoted',all(got[k] is False for k in
        ('source_binding_verified','actual_optical_exclusion_proved','full18_recovery_proved')))

    files=['experiments/phase_free_graph_energy_independent_audit_v22_2026_09_27.py',
        'paper/PHASE_FREE_GRAPH_ENERGY_INDEPENDENT_AUDIT_V22_2026_09_27.md',
        'risley_lattice/phase_free_graph_energy_v22_2026_09_27.py',
        'paper/PHASE_FREE_GRAPH_ENERGY_V22_2026_09_27.md',
        'experiments/phase_free_graph_energy_v22_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/phase_free_graph_energy_v22.json',
        'risley_lattice/shared_product_contraction_v20_2026_09_27.py']
    report=dict(status='PASS',check_count=len(names),check_names=names,
        independent_principal_minors=minor_count,independent_common_product_vertices=16,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
        weighted_cycle_graph_energy='5',original_sample_count=25,original_noise_squared='5/8',
        both_axes_required=True,one_original_noise_record_verified=True,
        generic_source_provenance_verified=False,source_binding_verified=False,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,physical_existence_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0)
    p=ROOT/'experiments/results/universal_attack_2026_09_27/phase_free_graph_energy_independent_audit_v22.json'
    p.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(names),sha256=sha256(p.read_bytes()).hexdigest())))


if __name__=='__main__':main()
