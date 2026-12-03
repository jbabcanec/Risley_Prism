"""Nonoptical rotor-only graph controls for the bounded joint-cell driver."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Constraint,Prior,BoundValue,Polynomial as P
from risley_lattice.model import LO,HI
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph
from risley_lattice.joint_cell_2026_09_27 import JointCellContractor
from risley_lattice.rotor_bernstein_2026_09_27 import supported_rhs_cut,verify_supported_rhs_cut


def rotor_only_graph(samples=3):
    """Construct only native coordinates and terminal rotor polynomials.

    No beam/ray/position/sample-output equation or observation is present.
    This is a synthetic algebraic interface, not an optical graph instance.
    """
    graph = ReducedTransferGraph(samples)
    names = ['h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
             'd_W','gap','b_x','b_y','source_x','source_y']
    native = [graph._variable(name) for name in names]
    graph.physical_names = names.copy()
    caps = {**{j:F(2,3) for j in range(3)}, **{j:F(1,3) for j in range(3,6)},
            **{j:F(1,6) for j in range(6,9)},14:F(1,2),15:F(1,2)}
    for j,variable in enumerate(native):
        lo,hi = (-caps[j],caps[j]) if j in caps else (F(float(LO[j])),F(float(HI[j])))
        graph._bound(variable,lo,hi)
        graph.priors.append(Prior(j,BoundValue('rational',lo),BoundValue('rational',hi)))
    B = graph._assign_bounded
    h,a,p = native[2],native[5],native[8]
    h2 = B('h2_2',h*h,(0,F(4,9)))
    p2 = B('p2_2',p*p,(0,F(1,36)))
    a2 = B('a2_2',a*a,(0,F(1,9)))
    c = B('cstep_2',1-h2,(F(5,13),1),1+h2)
    s = B('sstep_2',2*h,(-F(12,13),F(12,13)),1+h2)
    graph._equality('step_unit_2',c*c+s*s-1)
    u = B('U_2_0',a*(1-p2),(-F(1,3),F(1,3)),1+p2)
    w = B('W_2_0',2*a*p,(-F(1,3),F(1,3)),1+p2)
    states = [(u,w)]
    for k in range(1,samples):
        u,w = (B(f'U_2_{k}',c*u-s*w,(-F(1,3),F(1,3))),
               B(f'W_2_{k}',s*u+c*w,(-F(1,3),F(1,3))))
        states.append((u,w))
    for k,(u,w) in enumerate(states):
        graph._equality(f'rotor_norm_2_{k}',u*u+w*w-a2)
    return graph


def main():
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    graph = rotor_only_graph()
    indices = {name:j for j,name in enumerate(graph.variable_names)}
    x,v = P.variable(16),P.variable(17)
    u0,u1,u2 = [P.variable(indices[f'U_2_{k}']) for k in range(3)]
    extras = (Constraint('synthetic_sample_0',u0-v-x+1,'eq'),
              Constraint('synthetic_sample_1',u1-v,'eq'),
              Constraint('synthetic_sample_2',u2-v-x+1,'eq'))
    bounds = dict(graph.rational_bounds)
    bounds[2] = (-F(1,100),F(1,100))
    bounds[16],bounds[17] = (F(0),F(2)),(-F(1,3),F(1,3))
    supports = {2:(((3,1),(8,2),(11,1)),((4,1),(7,2),(12,1)))}
    options = dict(max_rounds=1,max_constraint_visits=384,max_constraint_visits_per_pass=128,
                   max_rotor_calls=0,max_cut_calls=4,max_rotor_input_bits=4096,
                   max_lp_proposals=9,max_lp_proposals_per_pass=3,lp_coordinates=(16,),include_events=True)
    results = {}
    results['interval_only'] = JointCellContractor(graph,extras,rotors=()).contract(
        bounds,**dict(options,max_lp_proposals=0))
    results['lp_without_rotor_cuts'] = JointCellContractor(graph,extras,rotors=(2,),supports={2:()}).contract(bounds,**options)
    results['default_cut_and_lp'] = JointCellContractor(graph,extras,rotors=(2,),supports=supports).contract(bounds,**options)
    results['bernstein_cut_and_lp'] = JointCellContractor(graph,extras,rotors=(2,),supports=supports,
        cut_maker=supported_rhs_cut,cut_checker=verify_supported_rhs_cut).contract(bounds,**options)
    for name,result in results.items():
        check(name+':no existence verdict',result['status']=='unresolved' and not result['physical_existence_claimed'])
        check(name+':all eighteen retained',result['shared_indices']==tuple(range(18)) and
              result['retained_coordinate_count']==len(graph.variable_names))
        check(name+':all supplied constraints retained',result['supplied_constraint_count']==len(graph.equalities)+len(extras))
        check(name+':shared target value retained',result['box'][16][0]<=1<=result['box'][16][1])
        check(name+':unrelated physical coordinates retained',all(result['box'][j]==bounds[j]
              for j in (0,1,3,4,6,7,9,10,11,12,13,14,15)))
    interval = results['interval_only']['box'][16]
    uncut = results['lp_without_rotor_cuts']['box'][16]
    default = results['default_cut_and_lp']['box'][16]
    tight = results['bernstein_cut_and_lp']['box'][16]
    check('interval-only sample equations leave wide shared coordinate',interval[0]<=F(1,3) and interval[1]>=F(5,3))
    check('Bernstein plus LP improves same-budget uncut LP by over35',35*(tight[1]-tight[0])<uncut[1]-uncut[0])
    check('combined outer interval is inside1 plus/minus1e-4',F(9999,10000)<tight[0]<1<tight[1]<F(10001,10000))
    check('default derivative norm does not match Bernstein gain here',default==uncut)
    check('both amplitude signs used and cuts discarded',results['bernstein_cut_and_lp']['statistics']['sign_branches']==2 and
          results['bernstein_cut_and_lp']['statistics']['local_cut_sets_discarded']==2)
    check('combined resource ledger',results['bernstein_cut_and_lp']['used']==dict(constraint_visits=384,rotor_calls=0,cut_calls=4,lp_proposals=9))

    # The same affine coupling can reject a whole cell; no sampled state is evaluated.
    incompatible = dict(bounds); incompatible[16] = (F(99,100),F(9999,10000))
    results['uncut_incompatible_cell'] = JointCellContractor(graph,extras,rotors=(2,),supports={2:()}).contract(incompatible,**options)
    results['cut_incompatible_cell'] = JointCellContractor(graph,extras,rotors=(2,),supports=supports,
        cut_maker=supported_rhs_cut,cut_checker=verify_supported_rhs_cut).contract(incompatible,**options)
    check('uncut LP leaves incompatible synthetic cell unresolved',results['uncut_incompatible_cell']['status']=='unresolved')
    check('combined cuts and LP exclude entire synthetic cell',results['cut_incompatible_cell']['status']=='excluded')

    # Exercise actual continuous-speed exclusion independently of propagation.
    impossible = dict(graph.rational_bounds); impossible[2] = (-F(1,1000),F(1,1000))
    for name,value in (('U_2_0',F(1,5)),('W_2_0',F(0)),('U_2_1',F(0)),('W_2_1',F(1,5))):
        impossible[indices[name]] = (value,value)
    rotor_options = dict(max_rounds=1,max_constraint_visits=0,max_cut_calls=0,include_events=True)
    rotor_driver = JointCellContractor(graph,rotors=(2,),supports={2:()})
    results['both_rotor_signs_excluded'] = rotor_driver.contract(impossible,max_rotor_calls=2,**rotor_options)
    results['one_rotor_call_retains_unknown_sign'] = rotor_driver.contract(impossible,max_rotor_calls=1,**rotor_options)
    check('both sign branches exactly excluded',results['both_rotor_signs_excluded']['status']=='excluded' and
          results['both_rotor_signs_excluded']['statistics']['rotor_exclusions']==2)
    check('rotor budget preserves unfinished branch',results['one_rotor_call_retains_unknown_sign']['status']=='unresolved' and
          results['one_rotor_call_retains_unknown_sign']['used']['rotor_calls']==1)

    zero = dict(graph.rational_bounds)
    for j,name in enumerate(graph.variable_names):
        if name=='a3' or name=='a2_2' or name.startswith(('U_2_','W_2_')):
            zero[j] = (F(0),F(0))
    results['zero_wedge'] = rotor_driver.contract(zero,max_rotor_calls=0,**rotor_options)
    check('zero wedge remains in both closed sign branches',results['zero_wedge']['box']==tuple(zero[j] for j in range(len(zero))) and
          results['zero_wedge']['statistics']['sign_branches']==2)

    cid_driver = JointCellContractor(graph,extras,rotors=())
    empty_budget = dict(max_rounds=1,max_constraint_visits=0,max_rotor_calls=0,max_cut_calls=0,max_lp_proposals=0,
                        cid_coordinate=16,cid_slices=3)
    results['cid_zero_budget'] = cid_driver.contract(bounds,**empty_budget)
    check('zero-budget CID preserves closed full cover',results['cid_zero_budget']['box']==tuple(bounds[j] for j in range(len(bounds))) and
          len(results['cid_zero_budget']['surviving_cid_boxes'])==3)
    results['cid_cap'] = cid_driver.contract(bounds,**dict(empty_budget,max_cid_slices=2))
    check('CID allocation cap preserves parent',results['cid_cap']['box']==tuple(bounds[j] for j in range(len(bounds))))
    results['cid_global_visits'] = cid_driver.contract(bounds,**dict(empty_budget,max_constraint_visits=1))
    check('CID shares global constraint budget and keeps all children',results['cid_global_visits']['used']['constraint_visits']==1 and
          len(results['cid_global_visits']['surviving_cid_boxes'])==3)

    # A truncated first sweep must not restart its inert prefix forever.
    late = rotor_only_graph()
    late.equalities = [Constraint(f'inert_{j}',P.constant(0),'eq') for j in range(130)]
    late.inequalities = [Constraint('late_shared_glass_guard',P.variable(9)-F(3,2),'ge')]
    late_bounds = {j:((lo+hi)/2,(lo+hi)/2) for j,(lo,hi) in late.rational_bounds.items()}
    late_bounds[9] = late.rational_bounds[9]
    results['rotating_late_constraint'] = JointCellContractor(late,rotors=()).contract(late_bounds,max_rounds=2,
        max_constraint_visits=256,max_constraint_visits_per_pass=128,max_rotor_calls=0,max_cut_calls=0)
    check('second bounded pass reaches late shared constraint',results['rotating_late_constraint']['box'][9][0]==F(3,2))
    check('initial constraint sweep coverage exposed',results['rotating_late_constraint']['base_constraint_indices_visited']==tuple(range(131)))
    check('rotating schedule respects total cap',results['rotating_late_constraint']['used']['constraint_visits']<=256)

    source_files = ['risley_lattice/joint_cell_2026_09_27.py','risley_lattice/polynomial_contractors.py',
                    'risley_lattice/reduced_rotor_ports.py','risley_lattice/rotor_cell_exclusion.py',
                    'risley_lattice/rotor_bernstein_2026_09_27.py','risley_lattice/verified_lp_contractor_2026_09_27.py',
                    'experiments/joint_cell_control_2026_09_27.py']
    report = dict(status='PASS',check_count=len(checks),checks=checks,results=results,
                  optical_records_evaluated=0,optical_forward_calls=0,
                  actual_optical_graph_constraints_contracted=False,
                  supplied_nonoptical_constraint_count=len(graph.equalities)+len(extras),
                  width_improvement_over_uncut_lp=(uncut[1]-uncut[0])/(tight[1]-tight[0]),
                  source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_files})
    output = ROOT/'experiments/results/universal_attack_2026_09_27/joint_cell_control.json'
    output.write_text(json.dumps(report,default=str,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'checks; synthetic shared interval',tuple(float(q) for q in tight),
          'width improvement',float(report['width_improvement_over_uncut_lp']))


if __name__ == '__main__':
    main()
