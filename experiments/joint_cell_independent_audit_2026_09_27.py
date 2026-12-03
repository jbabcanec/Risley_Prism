"""Independent exact toy controls for joint cell integration.

All graph constraints here are synthetic algebraic relations. No optical
equations, observations, physical witness, sampled rotor trajectory, forward
model or inverse iteration are evaluated.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Constraint,Polynomial as P
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.rotor_bernstein_2026_09_27 import (
    squared_norm_polynomials,norm_enclosure,supported_rhs_cut,
    verify_supported_rhs_cut,verify_cell_exclusion)
from risley_lattice.verified_lp_contractor_2026_09_27 import (
    VerifiedLPContractor,verify_lp_proposal)
from risley_lattice.poly_dual import verify_bound
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.joint_cell_2026_09_27 import JointCellContractor


def toy_graph(constraints,dimension=18):
    names=[f'x_{j}' for j in range(dimension)]
    return SimpleNamespace(variable_names=names,physical_names=names[:18],
        equalities=[c for c in constraints if c.relation=='eq'],
        inequalities=[c for c in constraints if c.relation!='eq'])


def contains(box,point):
    return box is not None and all(lo<=x<=hi for (lo,hi),x in zip(box,point))


def exact_linear_proposer(lp,index,sense,time_limit):
    """Exact toy linear-system dual; no numerical optimizer is invoked."""
    import sympy as S
    objective={} if index is None else {index:F(1)}
    multipliers=[F(0)]*len(lp.eq_rows)
    if index is not None and lp.eq_rows:
        matrix=S.Matrix([[S.Rational(row.get(j,F(0))) for row in lp.eq_rows]
                         for j in range(len(lp.names))])
        vector=S.Matrix([objective.get(j,F(0)) for j in range(len(lp.names))])
        try:
            solution,parameters=matrix.gauss_jordan_solve(vector)
            solution=solution.subs({p:0 for p in parameters})
            multipliers=[F(int(v.p),int(v.q)) for v in solution]
        except ValueError:
            pass
    proof=verify_bound(objective,lp.eq_rows,lp.eq_rhs,lp.ub_rows,lp.ub_rhs,
        lp.bounds,multipliers,[F(0)]*len(lp.ub_rows),sense=sense)
    return dict(certificate=proof,proposal=dict(success=False,status='deliberately untrusted'))


def synthetic_rotor_projection():
    """Retain only algebraic rotor identities, with no optical constraints."""
    graph=build_reduced_transfer_graph(2)
    prefixes=('h2_','p2_','a2_','cstep_','sstep_','step_unit_','U_','W_','rotor_norm_')
    graph.equalities=[c for c in graph.equalities if c.label.startswith(prefixes)]
    graph.inequalities=[]
    return graph


def main():
    checks={}
    x,y=P.variable(0),P.variable(1)
    graph=toy_graph((Constraint('shared_sum',x+y-1,'eq'),
                     Constraint('shared_difference',x-y,'eq')))
    network=PolynomialContractorNetwork.from_graph(graph)
    root=((F(0),F(1)),(F(0),F(1)))+((F(0),F(0)),)*16
    unique=(F(1,2),F(1,2))+(F(0),)*16
    plain=network.contract(root)
    checks['term_isolation_loses_cross_equation_correlation']=plain['box']==root
    checks['shared_solution_retained']=contains(plain['box'],unique)
    checks['all18_same_indices_retained']=plain['shared_indices']==tuple(range(18))
    cid=network.cid(root,0,slices=2)
    checks['cid_recovers_shared_equation_correlation']=(cid['box'][0]==(F(1,2),F(1,2)) and
        cid['box'][1]==(F(1,2),F(1,2)) and contains(cid['box'],unique))
    checks['closed_cid_boundary_preserved_in_both_children']=all(contains(b['box'],unique) for b in cid['branches'])
    exhausted=network.cid(root,0,slices=3,max_total_steps=0)
    checks['zero_cid_budget_retains_parent']=(exhausted['status']=='unresolved' and exhausted['box']==root and
        exhausted['surviving_slices']==3 and exhausted['constraint_visits']==0)
    limited=network.cid(root,0,slices=3,max_total_steps=1)
    checks['partial_cid_budget_retains_true_point']=contains(limited['box'],unique)
    checks['unprocessed_cid_children_retained']=all(b['termination']=='step_limit' for b in limited['branches'][1:])
    bit_limited=network.contract(root,max_rational_bits=1)
    checks['arithmetic_budget_never_means_exclusion']=(bit_limited['status']=='unresolved' and contains(bit_limited['box'],unique))
    for relation in ('gt','ne'):
        zero_graph=toy_graph((Constraint('zero_guard',x,relation),))
        zero_network=PolynomialContractorNetwork.from_graph(zero_graph)
        zero_box=((F(0),F(0)),)*18
        checks['exact_zero_'+relation+'_guard_excluded']=zero_network.contract(zero_box)['status']=='excluded'
        checks['unvisited_'+relation+'_guard_unresolved']=zero_network.contract(zero_box,max_steps=0)['status']=='unresolved'

    # Pairwise dot/determinant orientation and rational identity. These are
    # abstract halfplane normals, not optical or sampled rotor trajectories.
    positive_det=((0,1,0,0),(1,0,1,0))
    weights=((0,F(1)),(1,F(1)))
    polynomial=squared_norm_polynomials(positive_det,weights)
    checks['positive_det_has_positive_sine']=(polynomial['numerator']==(F(2),F(4),F(2)) and
        polynomial['denominator']==(F(1),F(0),F(1)))
    negative_det=((0,0,1,0),(2,1,0,0))
    polynomial=squared_norm_polynomials(negative_det,weights)
    checks['negative_det_two_step_sine_orientation']=polynomial['numerator']==tuple(map(F,(2,-8,4,8,2)))
    cancellation=((0,1,0,0),(1,-2,0,0),(2,1,0,0))
    weights3=((0,F(1)),(1,F(1)),(2,F(1)))
    exact=squared_norm_polynomials(cancellation,weights3)
    checks['second_difference_norm_identity']=(exact['numerator']==tuple(map(F,(0,0,0,0,16))) and
        exact['denominator']==tuple(map(F,(1,0,2,0,1))))
    translated=tuple((k+100,c,s,b) for k,c,s,b in cancellation)
    shifted=squared_norm_polynomials(translated,weights3)
    checks['common_index_shift_preserves_rational_identity']=(exact['numerator']==shifted['numerator'] and
        exact['denominator']==shifted['denominator'])
    same_index=((0,1,0,0),(0,-1,0,0))
    zero=squared_norm_polynomials(same_index,weights)
    checks['equal_index_cancellation_exact_before_degree_cap']=(zero['numerator']==(F(0),) and zero['degree']==0)
    interval=(-F(1,100),F(1,100))
    enclosure=norm_enclosure(cancellation,interval,weights3)
    checks['bernstein_retains_second_difference_cancellation']=(enclosure['squared_norm_upper']==F(16,100020001) and
        enclosure['baseline_squared_norm_upper']==F(2,625))
    leaves=enclosure['leaves']
    checks['bernstein_closed_leaves_cover_parent']=(leaves[0]['interval'][0]==interval[0] and
        leaves[-1]['interval'][1]==interval[1] and
        all(a['interval'][1]==b['interval'][0] for a,b in zip(leaves,leaves[1:])))
    limited=norm_enclosure(cancellation,interval,weights3,max_degree=2)
    checks['degree_cap_retains_old_whole_cell_bound']=(limited['termination']=='degree_limit' and
        limited['squared_norm_upper']==enclosure['baseline_squared_norm_upper'])
    limited=norm_enclosure(cancellation,interval,weights3,max_rational_bits=1)
    checks['bit_cap_retains_old_whole_cell_bound']=(limited['termination']=='rational_bit_limit' and
        limited['squared_norm_upper']==enclosure['baseline_squared_norm_upper'])
    # A broad denominator may have nonpositive Bernstein coefficients;
    # that leaf must use its validated fallback, without dropping the leaf.
    wide=norm_enclosure(positive_det,(-F(2),F(2)),weights,subdivision_depth=0)
    checks['nonpositive_denominator_coefficients_fall_back']=(not wide['leaves'][0]['positive_denominator'] and
        wide['leaves'][0]['squared_norm_upper']==wide['leaves'][0]['fallback_upper'])
    cut=supported_rhs_cut(cancellation,F(1),interval,weights3)
    checks['actual_supported_cut_reverified']=verify_supported_rhs_cut(cancellation,F(1),interval,weights3,cut)
    corrupt=deepcopy(cut);corrupt['lower']=F(0)
    checks['forged_sharper_cut_rejected']=not verify_supported_rhs_cut(cancellation,F(1),interval,weights3,corrupt)
    checks['cut_rebound_to_larger_radius_rejected']=not verify_supported_rhs_cut(cancellation,F(4),interval,weights3,cut)
    checks['cut_rebound_to_larger_speed_cell_rejected']=not verify_supported_rhs_cut(cancellation,F(1),(-F(1,50),F(1,50)),weights3,cut)
    forged=dict(kind='rotor_bernstein_exclusion',multipliers=weights3,
        squared_norm_upper=F(0),options={})
    checks['reported_zero_norm_cannot_authorize_exclusion']=not verify_cell_exclusion(cancellation,F(1),interval,forged)
    checks['malformed_supported_cut_none_rejected']=not verify_supported_rhs_cut(cancellation,F(1),interval,weights3,None)
    checks['malformed_supported_cut_string_rejected']=not verify_supported_rhs_cut(cancellation,F(1),interval,weights3,'forged')

    # Exact singleton elimination and actual-LP binding. Free coordinates are
    # original0 and original18, separated by singleton physical coordinates.
    u,c=P.variable(18),P.variable(7)
    singleton_graph=toy_graph((Constraint('fixed_hardware_product',c*u-3*x,'eq'),
        Constraint('shared_hardware_sum',u+x-1,'eq')),dimension=20)
    singleton_network=PolynomialContractorNetwork.from_graph(singleton_graph)
    cell=[(F(0),F(0))]*20
    cell[0]=cell[18]=(F(0),F(1));cell[7]=(F(3),F(3))
    point=[F(0)]*20;point[0]=point[18]=F(1,2);point[7]=F(3)
    lp_contractor=VerifiedLPContractor.from_network(singleton_network)
    result=lp_contractor.contract(cell,coordinates=(0,7,18),max_rounds=2,
        proposer=exact_linear_proposer,include_events=True)
    checks['lp_exact_shared_correlation_with_singleton_hardware']=(result['box'][0]==(F(1,2),F(1,2)) and
        result['box'][18]==(F(1,2),F(1,2)) and contains(result['box'],point))
    checks['lp_retains_all_original_coordinates']=(result['retained_coordinate_count']==20 and
        result['shared_indices']==tuple(range(18)) and result['box'][7]==(F(3),F(3)))
    checks['lp_original_to_reduced_coordinate_map']=(result['rounds'][0]['free_original_indices']==(0,18) and
        {event['original_coordinate'] for event in result['events']}=={0,18})
    checks['lp_rebuild_eliminates_new_singletons']=(result['termination']=='all_coordinates_singleton' and
        result['rounds'][-1]['free_original_indices']==())
    checks['numeric_failure_flag_does_not_overrule_valid_proof']=result['verified_proposal_count']==5
    no_budget=lp_contractor.contract(cell,max_proposals=0,proposer=exact_linear_proposer)
    checks['zero_lp_budget_retains_entire_cell']=(no_budget['status']=='unresolved' and no_budget['box']==tuple(cell))
    def failed_proposer(*args):
        raise RuntimeError('synthetic proposal failure')
    failed=lp_contractor.contract(cell,proposer=failed_proposer)
    checks['proposal_exceptions_never_exclude']=failed['status']=='unresolved' and failed['box']==tuple(cell)
    def private_mutation_proposer(lp,index,sense,time_limit):
        lp.eq_rows=[];lp.eq_rhs=[]
        return exact_linear_proposer(lp,index,sense,time_limit)
    mutated=lp_contractor.contract(cell,proposer=private_mutation_proposer)
    checks['foreign_mutated_lp_witness_rejected']=(mutated['box']==tuple(cell) and mutated['verified_proposal_count']==0 and
        mutated['rejected_proposal_count']==5)
    captured=[]
    def capture_proposer(lp,index,sense,time_limit):
        proposal=exact_linear_proposer(lp,index,sense,time_limit)
        captured.append((deepcopy(lp),deepcopy(proposal),index,sense))
        return proposal
    lp_contractor.contract(cell,coordinates=(0,),proposer=capture_proposer)
    authoritative,proposal,index,sense=captured[1]
    checks['replay_valid_actual_lp_proposal']=verify_lp_proposal(authoritative,proposal,index=index,sense=sense) is not None
    corrupt=deepcopy(proposal);corrupt['certificate']['exact_bound']='999'
    checks['corrupt_exact_lp_bound_rejected']=verify_lp_proposal(authoritative,corrupt,index=index,sense=sense) is None
    corrupt=deepcopy(proposal);corrupt['certificate']['witness']['objective'][0][0]=False
    checks['bool_lp_witness_column_rejected']=verify_lp_proposal(authoritative,corrupt,index=index,sense=sense) is None
    corrupt=deepcopy(proposal);corrupt['certificate']['witness']['eq_rhs'][0]={'numerator':'1','denominator':'1'}
    checks['foreign_rhs_lp_witness_rejected']=verify_lp_proposal(authoritative,corrupt,index=index,sense=sense) is None
    checks['malformed_lp_proposals_rejected']=all(verify_lp_proposal(authoritative,bad,index=index,sense=sense) is None
        for bad in (None,{},'forged',dict(certificate=None)))
    def poor_dual_proposer(lp,index,sense,time_limit):
        objective={} if index is None else {index:1}
        proof=verify_bound(objective,lp.eq_rows,lp.eq_rhs,lp.ub_rows,lp.ub_rhs,lp.bounds,
            [F(12345)]*len(lp.eq_rows),[F(0)]*len(lp.ub_rows),sense=sense)
        return dict(certificate=proof)
    poor=lp_contractor.contract(cell,proposer=poor_dual_proposer)
    checks['bad_dual_residual_correction_preserves_true_point']=contains(poor['box'],point)
    for relation in ('eq','ge','gt','ne'):
        polynomial=-1 if relation in ('eq','ge') else 0
        constant_network=PolynomialContractorNetwork.from_graph(toy_graph((Constraint('constant_false',P.constant(polynomial),relation),)))
        constant_lp=VerifiedLPContractor.from_network(constant_network)
        all_zero=((F(0),F(0)),)*18
        excluded=constant_lp.contract(all_zero,proposer=failed_proposer)
        checks['lp_constant_'+relation+'_contradiction_exact']=(excluded['status']=='excluded' and excluded['proposal_count']==0 and
            constant_lp.verify_constant_exclusion(all_zero,excluded['exclusion']['certificate']))
    # Passing singleton cells are unresolved outer cells, never feasibility.
    passing=lp_contractor.contract(tuple((value,value) for value in point),proposer=failed_proposer)
    checks['singleton_success_is_not_existence']=(passing['status']=='unresolved' and
        passing['physical_existence_claimed'] is False and passing['proposal_count']==0)

    # Integration uses only the synthetic rotor projection above. It never
    # contracts the original optical graph, even without observations.
    projection=synthetic_rotor_projection()
    by_name={name:i for i,name in enumerate(projection.variable_names)}
    root_projection=dict(projection.rational_bounds)
    sign_supports={2:(((2,F(1)),(3,F(1))),((2,F(1)),(4,F(1))))}
    joint=JointCellContractor(projection,rotors=(2,),supports=sign_supports)
    signed=joint.contract(root_projection,max_rounds=1,max_rotor_calls=0,include_events=True)
    checks['joint_closed_sign_branches_both_retained']=(signed['status']=='unresolved' and
        signed['statistics']['sign_branches']==2 and signed['box'][5][0]<0<signed['box'][5][1])
    checks['joint_child_sign_cuts_not_leaked_into_hull']=(signed['box'][by_name['U_2_0']][0]<0<signed['box'][by_name['U_2_0']][1] and
        signed['statistics']['accepted_local_cuts']==4 and signed['statistics']['local_cut_sets_discarded']==2 and
        not signed['local_cuts_exported_for_unrestricted_reuse'])
    checks['joint_all_supplied_constraints_and_shared_coords_retained']=(signed['supplied_constraint_count']==len(projection.equalities) and
        signed['shared_indices']==tuple(range(18)) and signed['retained_coordinate_count']==len(projection.variable_names))
    zero=dict(root_projection)
    zero[5]=(F(0),F(0));zero[by_name['a2_2']]=(F(0),F(0))
    for k in range(2):
        zero[by_name[f'U_2_{k}']]=zero[by_name[f'W_2_{k}']]=(F(0),F(0))
    zresult=joint.contract(zero,max_rounds=1,max_rotor_calls=0)
    checks['joint_zero_wedge_preserves_speed_and_phase_fibers']=(zresult['status']=='unresolved' and
        zresult['box'][2]==root_projection[2] and zresult['box'][8]==root_projection[8] and
        zresult['statistics']['sign_branches']==2)
    contradiction=dict(zero)
    contradiction[by_name['U_2_0']]=(F(1,10),F(1,9))
    both=joint.contract(contradiction,max_rounds=1,max_constraint_visits=0,max_cut_calls=0,max_rotor_calls=2)
    checks['joint_exclusion_requires_both_covering_sign_proofs']=(both['status']=='excluded' and
        both['statistics']['rotor_exclusions']==2 and both['used']['rotor_calls']==2)
    one=joint.contract(contradiction,max_rounds=1,max_constraint_visits=0,max_cut_calls=0,max_rotor_calls=1)
    checks['joint_budget_after_first_excluded_sign_retains_other']=(one['status']=='unresolved' and
        one['box']==tuple(contradiction[i] for i in range(len(projection.variable_names))) and
        one['statistics']['rotor_exclusions']==1)
    capped=joint.contract(contradiction,max_rounds=1,max_constraint_visits=0,max_cut_calls=0,max_rotor_input_bits=0)
    checks['joint_rotor_bit_cap_retains_contradictory_unknown_cell']=capped['status']=='unresolved'
    cid=joint.contract(root_projection,max_rounds=1,max_constraint_visits=0,max_rotor_calls=0,max_cut_calls=0,
        cid_coordinate=2,cid_slices=3,max_cid_slices=3)
    survivors=cid['surviving_cid_boxes']
    checks['joint_cid_zero_budget_cover_retains_all_children']=(cid['status']=='unresolved' and len(survivors)==3 and
        cid['box']==tuple(root_projection[i] for i in range(len(projection.variable_names))) and
        survivors[0][2][0]==root_projection[2][0] and survivors[-1][2][1]==root_projection[2][1] and
        all(a[2][1]==b[2][0] for a,b in zip(survivors,survivors[1:])))
    over=joint.contract(contradiction,cid_coordinate=2,cid_slices=3,max_cid_slices=2)
    checks['joint_slice_cap_returns_unprocessed_parent']=(over['status']=='unresolved' and over['statistics']['cid_children']==0)
    custom=JointCellContractor(projection,rotors=(2,),supports=sign_supports,
        cut_maker=supported_rhs_cut,cut_checker=verify_supported_rhs_cut)
    verified_custom=custom.contract(root_projection,max_rounds=1,max_rotor_calls=0)
    checks['bernstein_cut_checker_integrates_without_false_exclusion']=(verified_custom['status']=='unresolved' and
        verified_custom['statistics']['accepted_local_cuts']==4 and verified_custom['box'][5][0]<0<verified_custom['box'][5][1])
    def forged_cut(*args):
        return dict(lower=F(0),multipliers=((3,F(1)),))
    rejected=JointCellContractor(projection,rotors=(2,),supports={2:(((3,F(1)),),)},
        cut_maker=forged_cut,cut_checker=verify_supported_rhs_cut).contract(root_projection,max_rounds=1,max_rotor_calls=0)
    checks['joint_unverified_sharp_cut_cannot_exclude']=(rejected['status']=='unresolved' and
        rejected['statistics']['accepted_local_cuts']==0 and rejected['statistics']['rejected_cut_proposals']==2)
    changed_projection=deepcopy(projection)
    stale=JointCellContractor(changed_projection,rotors=(2,),supports=sign_supports)
    changed_projection.equalities.append(Constraint('new_false_constraint',P.constant(-1),'ge'))
    stale_result=stale.contract(root_projection)
    checks['joint_changed_source_graph_cannot_inherit_old_network']=(stale_result['status']=='unresolved' and
        stale_result['termination']=='source_graph_changed' and stale_result['box']==tuple(root_projection[i] for i in range(len(projection.variable_names))))

    # Optional LP passes see the exact current network. The following graph
    # has only two synthetic shared equalities, no rotor/optical equations.
    correlated=deepcopy(projection)
    center=sum(correlated.rational_bounds[9],F(0))/2
    q0,q1=P.variable(9),P.variable(10)
    correlated.equalities=[Constraint('toy_same_shared',q0-q1,'eq'),
        Constraint('toy_shared_sum',q0+q1-2*center,'eq')]
    correlated.inequalities=[]
    correlated_box={i:((lo+hi)/2,(lo+hi)/2) for i,(lo,hi) in correlated.rational_bounds.items()}
    correlated_box[9]=correlated.rational_bounds[9];correlated_box[10]=correlated.rational_bounds[10]
    combined=JointCellContractor(correlated,rotors=(),supports={})
    solved=combined.contract(correlated_box,max_rounds=1,max_constraint_visits=0,
        max_lp_proposals=5,max_lp_proposals_per_pass=5,lp_coordinates=(9,10),lp_proposer=exact_linear_proposer)
    checks['joint_optional_lp_recovers_shared_correlation']=(solved['status']=='unresolved' and
        solved['box'][9]==(center,center) and solved['box'][10]==(center,center) and
        solved['used']['lp_proposals']==5 and solved['statistics']['verified_lp_proposals']==5)
    budgeted=combined.contract(correlated_box,max_rounds=1,max_constraint_visits=0,
        max_lp_proposals=1,max_lp_proposals_per_pass=5,lp_coordinates=(9,10),lp_proposer=exact_linear_proposer,
        cid_coordinate=9,cid_slices=3)
    checks['joint_lp_budget_global_across_cid_children']=(budgeted['status']=='unresolved' and
        budgeted['used']['lp_proposals']==1 and len(budgeted['surviving_cid_boxes'])==3 and
        budgeted['box']==tuple(correlated_box[i] for i in range(len(correlated.variable_names))))
    failure=combined.contract(correlated_box,max_rounds=1,max_constraint_visits=0,
        max_lp_proposals=3,max_lp_proposals_per_pass=3,lp_coordinates=(9,),lp_proposer=failed_proposer)
    checks['joint_failed_lp_preserves_unprocessed_cell']=(failure['status']=='unresolved' and
        failure['used']['lp_proposals']==3 and failure['statistics']['failed_lp_proposals']==3 and
        failure['box']==tuple(correlated_box[i] for i in range(len(correlated.variable_names))))
    scoped_lp=joint.contract(root_projection,max_rounds=1,max_rotor_calls=0,max_constraint_visits=0,
        max_lp_proposals=3,max_lp_proposals_per_pass=1,lp_coordinates=(),lp_proposer=exact_linear_proposer,include_events=True)
    passes=[event for event in scoped_lp['events'] if event['kind']=='verified_lp']
    checks['joint_lp_rebuilt_with_each_child_local_cut_set']=(len(passes)==3 and
        [event['local_cut_count'] for event in passes]==[0,2,2] and
        scoped_lp['used']['lp_proposals']==3 and scoped_lp['statistics']['local_cut_sets_discarded']==2 and
        scoped_lp['box'][5][0]<0<scoped_lp['box'][5][1])
    delayed=deepcopy(projection)
    delayed.equalities=[Constraint(f'inert_prefix_{j}',P.constant(0),'eq') for j in range(130)]
    delayed.inequalities=[Constraint('late_shared_lower_bound',P.variable(9)-F(3,2),'ge')]
    delayed_box={i:((lo+hi)/2,(lo+hi)/2) for i,(lo,hi) in delayed.rational_bounds.items()}
    delayed_box[9]=delayed.rational_bounds[9]
    reached=JointCellContractor(delayed,rotors=(),supports={}).contract(delayed_box,
        max_rounds=2,max_constraint_visits=256,max_constraint_visits_per_pass=128,max_lp_proposals=0)
    checks['rotating_priority_reaches_late_shared_constraint']=(reached['status']=='unresolved' and
        reached['box'][9][0]==F(3,2) and 130 in reached['base_constraint_indices_visited'])
    checks['unchanged_truncated_pass_does_not_stop_next_round']=(reached['used']['constraint_visits']>128 and
        reached['statistics']['incomplete_polynomial_passes']==2 and reached['used']['constraint_visits']<=256)

    assert all(checks.values()),[name for name,value in checks.items() if not value]
    report=dict(status='PASS',checks=checks,number_of_checks=len(checks),
        optical_equations_contracted=0,optical_observations=0,optical_forward_calls=0,
        optical_inverse_iterations=0,physical_or_sampled_rotor_states_evaluated=0,
        full18_recovery_claimed=False)
    sources=(Path(__file__),ROOT/'risley_lattice/polynomial_contractors.py',
        ROOT/'risley_lattice/rotor_bernstein_2026_09_27.py',ROOT/'risley_lattice/rotor_cell_exclusion.py',
        ROOT/'risley_lattice/verified_lp_contractor_2026_09_27.py',ROOT/'risley_lattice/polynomial_lp.py',
        ROOT/'risley_lattice/poly_dual.py',ROOT/'risley_lattice/joint_cell_2026_09_27.py',
        ROOT/'risley_lattice/reduced_rotor_ports.py',ROOT/'risley_lattice/reduced_transfer_graph.py',
        ROOT/'paper/JOINT_CELL_INDEPENDENT_AUDIT_2026_09_27.md',
        ROOT/'experiments/shared_rotor_lp_integration_2026_09_27.py')
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    output=ROOT/'experiments/results/constructive_turbo_2026_09_27/joint_cell_independent_audit.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: {len(checks)} independent joint-integration checks.')
    print(output)


if __name__=='__main__':main()
