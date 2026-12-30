"""Independent five-variable rational minimax audit; synthetic rows only."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import risley_lattice.affine_fiber_profile_2026_09_27 as fiber
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def exact_problem(rows,targets,bounds,eta=None):
    return fiber.interval_affine_problem([(0,0)]*len(rows),
        [[(v,v) for v in row] for row in rows],targets,bounds,eta)


def rebuilt_lp(problem,signs,box,variant):
    """Independent direct endpoint construction, without midpoint arithmetic."""
    upper=variant=='robust';rows=[];rhs=[]
    for beta,A,y,eta in zip(problem['beta'],problem['matrix'],problem['targets'],problem['allowances']):
        for residual_sign in (1,-1):
            # Max or min of signed beta and signed a_j*l_j on a sign box.
            constant=(max if upper else min)(residual_sign*beta[0],residual_sign*beta[1])
            coeff=[]
            for endpoints,coordinate_sign in zip(A,signs):
                values=[residual_sign*v for v in endpoints]
                choose_max=upper==(coordinate_sign>0)
                coeff.append((max if choose_max else min)(values))
            rows.append(tuple(coeff)+(F(-1),))
            rhs.append(residual_sign*y+eta-constant)
    lower=tuple(a for a,b in box)
    cap=max([F(0)]+[sum((a*x for a,x in zip(row[:4],lower)),F(0))-b for row,b in zip(rows,rhs)])
    return dict(rows=tuple(rows),rhs=tuple(rhs),bounds=box+((F(0),cap),))


def independent_dual(lp,multipliers):
    mu=tuple(map(F,multipliers))
    assert len(mu)==len(lp['rows']) and all(v>=0 for v in mu)
    residual=[F(0)]*4+[F(1)]
    bound=-sum((v*b for v,b in zip(mu,lp['rhs'])),F(0))
    for row,weight in zip(lp['rows'],mu):
        residual=[r+weight*a for r,a in zip(residual,row)]
    bound+=sum((min(r*lo,r*hi) for r,(lo,hi) in zip(residual,lp['bounds'])),F(0))
    return max(F(0),bound)


def main():
    checks=[]
    def check(label,result):
        assert result,label
        checks.append(label)
    w=(1,2,3,4);box=((-1,1),)*4
    profiles=[]
    # All five LP coordinates are free. A separate triangle-inequality proof
    # gives the exact optimum; every possible minimizing sign branch is used.
    for signs in product((-1,1),repeat=4):
        rows=[tuple(signs[j]*int(i==j) for j in range(4)) for i in range(4)]
        rows.append(tuple(a*s for a,s in zip(w,signs)))
        problem=exact_problem(rows,[0,0,0,0,F(11,2)],box)
        cert=fiber.profile_interval_fiber(problem,max_total_pivots=4096)
        check('full five-dimensional balanced minimax '+str(signs),
              cert['lower_bound']==cert['upper_bound']==F(1,2) and cert['termination']=='exact_profile')
        check('fresh certificate replay '+str(signs),fiber.verify_interval_fiber_profile(problem,cert))
        profiles.append((problem,cert))
    problem,cert=profiles[-1]
    # Positive row weights give D <= (1+sum(w))*rho; l_i=rho attains equality.
    check('independent full-rank objective lower identity',F(11,2)/(1+sum(w))==F(1,2))
    eta=(F(1,10),F(1,5),F(3,10),F(2,5),F(1,7))
    target=F(3,10)*(1+sum(w))+sum((a*b for a,b in zip(w,eta)),F(0))+eta[4]
    noisy=exact_problem([tuple(row[j][0] for j in range(4)) for row in problem['matrix']],
                        [0,0,0,0,target],box,eta)
    noisy_cert=fiber.profile_interval_fiber(noisy,max_total_pivots=4096)
    check('five-dimensional heterogeneous allowance balance',noisy_cert['lower_bound']==noisy_cert['upper_bound']==F(3,10))
    rows=[tuple(row[j][0] for j in range(4)) for row in problem['matrix']]
    degenerate=exact_problem(rows+rows+[(0,0,0,0)],[0,0,0,0,F(11,2)]*2+[0],box)
    deg_cert=fiber.profile_interval_fiber(degenerate,max_total_pivots=4096)
    check('degenerate duplicate constraints terminate with exact balance',
          deg_cert['lower_bound']==deg_cert['upper_bound']==F(1,2) and not deg_cert['resource_limits'])

    interval_rows=[[(int(i==j),int(i==j)) for j in range(4)] for i in range(4)]+[[(1,2)]*4]
    interval=fiber.interval_affine_problem([(0,0)]*5,interval_rows,[0,0,0,0,5],((-2,2),)*4)
    interval_cert=fiber.profile_interval_fiber(interval,max_total_pivots=4096)
    check('interval family lower is exact optimistic minimum',interval_cert['lower_bound']==F(5,9))
    check('uniform robust witness upper differs from supremum of profiles',interval_cert['upper_bound']==F(5,3))
    check('interval uncertainty remains explicitly unresolved',interval_cert['termination']=='interval_coefficient_gap')
    for coefficients in product((1,2),repeat=4):
        fixed_rows=[tuple(int(i==j) for j in range(4)) for i in range(4)]+[coefficients]
        fixed=exact_problem(fixed_rows,[0,0,0,0,5],((-2,2),)*4)
        fixed_cert=fiber.profile_interval_fiber(fixed,max_total_pivots=4096)
        truth=F(5,1+sum(coefficients))
        check('independent fixed-coefficient profile '+str(coefficients),
              fixed_cert['lower_bound']==fixed_cert['upper_bound']==truth and
              interval_cert['lower_bound']<=truth<=1<interval_cert['upper_bound'])
    # Negative affine coordinates and coefficient signs matter in endpoint selection.
    mixed=fiber.interval_affine_problem([(-2,3),(1,2)],
        [[(-3,2),(-2,-1),(1,4),(-1,3)],[(1,2),(-4,1),(-3,3),(0,2)]],
        [F(7,3),F(-4,5)],((-2,1),)*4,[F(1,7),F(2,9)])
    mixed_cert=fiber.profile_interval_fiber(mixed,max_total_pivots=4096)
    replay_cases=0
    for p,c in ((problem,cert),(mixed,mixed_cert),(interval,interval_cert)):
        branch_bounds=[]
        for j,(signs,branchbox) in enumerate(fiber._sign_boxes(p['affine_bounds'])):
            for offset,variant in enumerate(('optimistic','robust')):
                lp=rebuilt_lp(p,signs,branchbox,variant)
                implementation=fiber._lp(p,signs,branchbox,variant)
                assert all(lp[k]==implementation[k] for k in ('rows','rhs','bounds'))
                rec=c['branches'][2*j+offset]
                assert rec['primal'] is not None
                point=rec['primal']
                assert all(lo<=v<=hi for v,(lo,hi) in zip(point,lp['bounds']))
                assert all(sum((a*x for a,x in zip(row,point)),F(0))<=b for row,b in zip(lp['rows'],lp['rhs']))
                bound=independent_dual(lp,rec['multipliers'])
                assert bound==rec['lower']<=point[4]
                if rec['termination']=='optimal':assert bound==point[4]
                if variant=='optimistic':branch_bounds.append(bound)
                replay_cases+=1
        check('independent endpoint rows and dual residual replay '+p['fingerprint'][:8],min(branch_bounds)==c['lower_bound'])
    check('all five-variable branch LP witnesses independently checked',replay_cases==96)

    for limits in ({'max_total_pivots':0},{'max_total_pivots':1},{'max_rational_bits':1},
                   {'max_sign_branches':1},{'max_rows':1}):
        capped=fiber.profile_interval_fiber(problem,**limits)
        check('finite cap retains all closed sign branches '+str(limits),
            len(capped['branches'])==32 and capped['lower_bound']<=F(1,2)<=capped['upper_bound'] and
            fiber.verify_interval_fiber_profile(problem,capped))
        if 'max_total_pivots' in limits:
            check('pivot ledger obeys global cap '+str(limits),capped['pivots']<=limits['max_total_pivots'])
    for kind in ('missing_branch','negative_dual','primal','lower','target_context','existence'):
        bad=deepcopy(cert);actual=problem
        if kind=='missing_branch':bad['branches']=bad['branches'][:-1]
        elif kind=='negative_dual':bad['branches'][0]['multipliers']=(-1,)*10
        elif kind=='primal':bad['branches'][0]['primal']=(2,2,2,2,0)
        elif kind=='lower':bad['lower_bound']=F(100)
        elif kind=='target_context':actual=dict(problem,targets=(0,0,0,0,0))
        else:bad['physical_existence_proved']=True
        check('invalid proof or context rejected '+kind,not fiber.verify_interval_fiber_profile(actual,bad))
    for malformed in (None,[],{},False):
        check('malformed profile rejected '+repr(malformed),not fiber.verify_interval_fiber_profile(problem,malformed))

    forbidden=AssertionError('Numerical optical evaluation or graph contraction forbidden')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(P,'evaluate',side_effect=forbidden), \
         patch.object(PolynomialContractorNetwork,'contract',side_effect=forbidden), \
         patch.object(VerifiedLPContractor,'contract',side_effect=forbidden):
        graph=build_reduced_transfer_graph(1)
        source=fiber.graph_affine_coefficients(graph)
        check('source bound extraction replay',fiber.verify_graph_affine_coefficients(graph,None,source))
        for key,value in (('physical_existence_proved',True),('affine_indices',(16,17,12,13)),
                          ('nonlinear_indices',()),('retained_physical_indices',tuple(range(17)))):
            corrupt=deepcopy(source);corrupt[key]=value
            check('source proof scope corruption rejected '+key,
                  not fiber.verify_graph_affine_coefficients(graph,None,corrupt))
        sparse=fiber.graph_affine_coefficients(graph,row_keys=((1,0),))
        sparse_certificate=dict(source=sparse,profile=object())
        # Opaque sentinels, not optical targets: row association must be checked
        # before any interval problem is constructed from numerical data.
        opaque_targets,opaque_allowances=object(),object()
        with patch.object(fiber,'interval_affine_problem',side_effect=AssertionError('Data binding must not occur')):
            check('default all-row mapping rejects sparse certificate before data binding',
                not fiber.verify_graph_fiber_profile(graph,None,opaque_targets,opaque_allowances,sparse_certificate))
            check('caller row mapping cannot be selected by certificate',
                not fiber.verify_graph_fiber_profile(graph,None,opaque_targets,opaque_allowances,sparse_certificate,row_keys=((0,0),)))
        captured=[]
        def abstract_binding(*args,**kwargs):
            captured.append((args,kwargs));return object()
        with patch.object(fiber,'interval_affine_problem',side_effect=abstract_binding), \
             patch.object(fiber,'verify_interval_fiber_profile',return_value=True):
            check('explicit sparse row mapping reaches the intended data-binding protocol',
                fiber.verify_graph_fiber_profile(graph,None,opaque_targets,opaque_allowances,sparse_certificate,row_keys=((1,0),)) and
                captured[0][1]['row_ids']==('axis1:sample0',) and captured[0][0][2] is opaque_targets)
        check('all four native affine coordinates remain unknown',source['affine_indices']==(12,13,16,17) and
            source['affine_bounds']==((F(50),F(200)),(F(2),F(15)),(F(-5),F(5)),(F(-5),F(5))))
        check('fourteen nonlinear coordinates and all eighteen retained',len(source['nonlinear_indices'])==14 and
            source['retained_physical_indices']==tuple(range(18)))
        for axis,row in enumerate(source['matrix']):
            idx=graph.variable_names.index(f'output_{axis}_0_K')
            check('axis source gain placement '+str(axis),row[2+axis]==graph.rational_bounds[idx] and row[3-axis]==(0,0))
        narrowed=dict(graph.rational_bounds);narrowed[16]=(F(-1),F(1))
        local=fiber.graph_affine_coefficients(graph,narrowed)
        check('local source cannot be replayed on a broader box',not fiber.verify_graph_affine_coefficients(graph,None,local))
        extra=deepcopy(graph);extra.inequalities.append(Constraint('audit:additional_source_obligation',P.variable(16),'ge'))
        added=fiber.graph_affine_coefficients(extra)
        check('additional source obligations imply only an outer formula family',
            added['physical_existence_proved'] is False and not fiber.verify_graph_affine_coefficients(extra,None,source))
        for kind in ('equation','guard','index','output'):
            bad=deepcopy(graph)
            if kind=='equation':bad.equalities.pop(0)
            elif kind=='guard':bad.inequalities.pop(0)
            elif kind=='index':bad.priors.pop()
            else:bad.output_indices[0]=list(reversed(bad.output_indices[0]))
            check('modified actual optical source rejected '+kind,not fiber.verify_graph_affine_coefficients(bad,None,source))
    paths=('risley_lattice/affine_fiber_profile_2026_09_27.py','risley_lattice/poly_dual.py',
        'paper/AFFINE_FIBER_PROFILE_2026_09_27.md',
        'experiments/affine_fiber_profile_independent_audit_2026_09_27.py',
        'paper/AFFINE_FIBER_PROFILE_INDEPENDENT_AUDIT_2026_09_27.md')
    report=dict(status='PASS',independent_audit=True,check_count=len(checks),checks=checks,
        full_five_dimensional_balance_cases=16,independently_replayed_branch_LPs=replay_cases,
        interval_example_lower='5/9',interval_example_uniform_upper='5/3',
        interval_example_exact_supremum_of_fixed_profiles='1',
        optical_observations=0,optical_states=0,optical_forward_calls=0,optical_graph_contractions=0,
        physical_existence_claimed=False,full18_recovery_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/affine_fiber_profile_independent_audit.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent affine-profile checks;',replay_cases,'LP witnesses replayed')


if __name__=='__main__':main()
