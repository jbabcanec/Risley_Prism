"""Independent refined-cut source audit; symbolic graphs and scalar radii only."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor
from risley_lattice.optical_relaxation_2026_09_27 import compile_optical_relaxation
from risley_lattice.output_geometry_bridge_2026_09_27 import _fingerprint
from risley_lattice.output_transmission_margins_2026_09_27 import (
    build_output_margin_graph as original_build,
    exit_margins_from_amplitude as original_margins,
    SECOND_COEFFICIENT as OLD_C)
from risley_lattice.output_transmission_refinement_2026_09_27 import (
    build_refined_output_margin_graph as build,
    verify_refined_output_margin_graph as verify,
    refined_output_margins_for_cell as attach,
    exit_margins_from_amplitude as margins,
    refined_second_constraint,SECOND_THRESHOLD as A,SECOND_COEFFICIENT as C)


def main():
    checks=[]
    def check(label,result):
        assert result,label
        checks.append(label)
    c=F(237,250);umin=c*F(18,19)
    check('refined constants match exact proof',A==51+48*c/25==F(165063,3125) and
          C==OLD_C+18/umin+48*c/25==F(1024942546639,995400000))
    check('refined positive-margin threshold below terminal threshold',45<A<150)
    check('new second conditional bound dominates old at zero radius',A*OLD_C>45*C)
    check('new second conditional bound has smaller slope magnitude',C>OLD_C)
    for radius in (F(0),F(20),F(45),F(50),F(52),A-F(1,10**6),A,A+1,F(150),F(200)):
        result=margins(radius);old=original_margins(radius)
        second=max(F(0),(A-radius)/C);chi=F(200,211)*second
        check('exact conditional margins at abstract radius '+str(radius),
            result['second_E_lower']==second and result['second_chi_lower']==chi and
            result['second_chi_squared_lower']==chi*chi and
            result['third_E_lower']==old['third_E_lower'] and
            result['third_chi_lower']==old['third_chi_lower'] and
            result['third_chi_squared_lower']==old['third_chi_squared_lower'] and
            result['both_later_exit_roots_positive']==(radius<A) and
            result['second_E_lower']>=old['second_E_lower'])
    check('radius fifty improves earlier moderate-output constant',margins(F(50))['second_chi_lower']>F(3,3250))
    for bad in (True,F(-1),0.1,float('nan')):
        try:margins(bad);rejected=False
        except (ValueError,TypeError):rejected=True
        check('invalid radius rejected '+repr(bad),rejected)
    for args in ((True,2),(0,False),(-1,2),(1,1)):
        try:refined_second_constraint(*args,label='audit');rejected=False
        except ValueError:rejected=True
        check('invalid kernel coordinate indices rejected '+repr(args),rejected)

    forbid=AssertionError('No optical values, observations, or graph contractions allowed')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbid), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbid), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbid), \
         patch.object(ReducedTransferGraph,'output',side_effect=forbid), \
         patch.object(P,'evaluate',side_effect=forbid), \
         patch.object(PolynomialContractorNetwork,'contract',side_effect=forbid), \
         patch.object(VerifiedLPContractor,'contract',side_effect=forbid):
        graph=build_reduced_transfer_graph(2)
        source_hash=_fingerprint(graph)
        ports=((0,0),(1,0),(0,1),(1,1))
        base=original_build(graph,ports=ports)
        certificate=build(graph,ports=ports)
        check('selected complete symbolic ports compile',certificate['status']=='ready')
        check('source graph unchanged',_fingerprint(graph)==source_hash)
        check('fresh exact replay',verify(graph,None,certificate))
        extended=certificate['graph']
        rows=lambda seq:tuple((r.label,r.relation,r.polynomial.terms) for r in seq)
        check('earlier graph lift and both old cuts retained exactly',
            rows(extended.equalities)==rows(base['graph'].equalities) and
            rows(extended.inequalities[:len(base['graph'].inequalities)])==rows(base['graph'].inequalities))
        check('full original priors and eighteen ranges retained',extended.priors==graph.priors and
            extended.physical_names==graph.physical_names and
            all(extended.rational_bounds[j]==graph.rational_bounds[j] for j in range(18)))
        check('one new linear inequality per selected port',
            len(extended.inequalities)-len(base['graph'].inequalities)==4 and
            certificate['added_inequalities']==16 and certificate['added_equalities']==4 and
            certificate['added_variables']==4)
        for descriptor in certificate['descriptors']:
            wi,yi,ei=(descriptor[k] for k in ('abs_output','output','second_E'))
            w,y,e=P.variable(wi),P.variable(yi),P.variable(ei)
            check('exact absolute-output root equation '+str((descriptor['axis'],descriptor['sample'])),
                any(r.relation=='eq' and r.polynomial.terms==(w*w-y*y).terms for r in extended.equalities))
            check('closed nonnegative absolute-output branch '+str((descriptor['axis'],descriptor['sample'])),
                extended.rational_bounds[wi][0]==0 and any(r.relation=='ge' and r.polynomial.terms==w.terms for r in extended.inequalities))
            check('exact refined polynomial '+str((descriptor['axis'],descriptor['sample'])),
                any(r.relation=='ge' and r.polynomial.terms==(w+C*e-A).terms for r in extended.inequalities))
        check('no new strict or nonzero-root guard',all(r.relation=='ge' and r.polynomial.degree<=2
            for r in extended.inequalities[len(graph.inequalities):]))
        compiled=compile_optical_relaxation(graph,cone_port_limit=4,energy_ports=((0,0),(1,0),(2,0)))
        check('composed original source remains accepted',compiled['status']=='ready' and
            build(compiled['graph'],ports=ports)['status']=='ready')
        check('repeated same-port absolute lift refuses namespace collision',
            build(base['graph'],ports=ports)['status']=='unresolved')
        collision=deepcopy(graph)
        collision.inequalities.append(Constraint('otm_refined_0_0:second_exit',P.constant(0),'ge'))
        check('derived refined namespace collision refused',build(collision,ports=ports)['status']=='unresolved')

        for kind in ('equation','guard','prior','output_mapping','native_bound'):
            bad=deepcopy(graph)
            if kind=='equation':bad.equalities.pop(0)
            elif kind=='guard':bad.inequalities.pop(0)
            elif kind=='prior':bad.priors.pop()
            elif kind=='output_mapping':bad.output_indices[0]=list(reversed(bad.output_indices[0]))
            else:bad.rational_bounds[9]=(F(13,10),bad.rational_bounds[9][1])
            check('source corruption rejected '+kind,build(bad,ports=ports)['status']=='unresolved' and
                  not verify(bad,None,certificate))
        local=dict(graph.rational_bounds)
        selected=list(range(18))+[graph.output_indices[0][0],graph.variable_names.index('prism_0_0_1_E')]
        for j in selected:
            lo,hi=local[j];local[j]=((3*lo+hi)/4,(lo+3*hi)/4)
        scoped=build(graph,local,ports=ports)
        check('full local source certificate replays',verify(graph,local,scoped))
        for j in selected:
            wider=dict(local);wider[j]=graph.rational_bounds[j]
            check('source-cell broadening refused '+graph.variable_names[j],attach(graph,wider,scoped)['status']=='unresolved')
        child=dict(local)
        for j in selected:
            lo,hi=child[j];child[j]=((lo+hi)/2,(lo+hi)/2)
        check('contained singleton child retains a verified extension',attach(graph,child,scoped)['status']=='ready')

        for key,value in (
            ('added_variables',0),('added_equalities',0),('added_inequalities',0),
            ('retained_physical_coordinates',17),('all_original_obligations_retained',False),
            ('added_margin_assumption',True),('zero_wedges_retained',False),
            ('critical_branches_retained_when_output_permits',False),
            ('refinement_threshold',A+1),('refinement_coefficient',C+1),
            ('physical_existence_claimed',True),('physical_state_evaluations',1),
            ('optical_record_evaluations',1),('optical_forward_calls',1),('optical_contractor_visits',1)):
            bad=deepcopy(certificate);bad[key]=value
            check('certificate scope/counter corruption rejected '+key,not verify(graph,None,bad))
        bad=deepcopy(certificate);bad['descriptors'][0]['second_E']+=1
        check('descriptor/root reassignment rejected',not verify(graph,None,bad))
        for kind in ('root_equation','root_branch','refined_cut','abs_bound','source_guard'):
            bad=deepcopy(certificate);altered=bad['graph']
            if kind=='root_equation':
                row=altered.equalities[-1];altered.equalities[-1]=Constraint(row.label,row.polynomial+1,row.relation)
            elif kind=='root_branch':
                j=len(graph.inequalities);row=altered.inequalities[j]
                altered.inequalities[j]=Constraint(row.label,-row.polynomial,row.relation)
            elif kind=='refined_cut':
                row=altered.inequalities[-1];altered.inequalities[-1]=Constraint(row.label,row.polynomial+1,row.relation)
            elif kind=='abs_bound':altered.rational_bounds[len(graph.variable_names)]=(F(0),F(0))
            else:altered.inequalities.pop(0)
            bad['extended_fingerprint']=_fingerprint(altered)
            check('self-consistent forged content rejected '+kind,not verify(graph,None,bad))
        for malformed in (None,[],{},1,{'status':'ready'}):
            check('malformed proof rejected '+repr(malformed),not verify(graph,None,malformed))
            check('malformed attachment returns unresolved '+repr(malformed),attach(graph,None,malformed)['status']=='unresolved')
        for options in ({'ports':((True,0),)},{'ports':((0,False),)},
                        {'ports':((0,0),(0,0))},{'ports':ports,'max_ports':0}):
            answer=build(graph,**options)
            check('malformed/capped construction returns no graph '+repr(options),answer['status']=='unresolved' and answer['graph'] is None)
        check('all source controls preserve the original object',_fingerprint(graph)==source_hash)

    paths=('risley_lattice/output_transmission_refinement_2026_09_27.py',
        'paper/OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md',
        'risley_lattice/output_transmission_margins_2026_09_27.py',
        'paper/OUTPUT_MARGIN_REFINEMENT_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/output_transmission_refinement_source_audit_2026_09_27.py',
        'paper/OUTPUT_TRANSMISSION_REFINEMENT_SOURCE_AUDIT_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_source_audit=True,
        coefficient=str(C),threshold=str(A),retained_physical_coordinates=18,
        closed_absolute_value_boundary_retained=True,old_cuts_preserved=True,
        old_files_modified=False,abstract_radii_are_not_observations=True,
        optical_observations=0,optical_states=0,optical_forward_calls=0,optical_graph_contractions=0,
        physical_existence_claimed=False,full18_recovery_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/output_transmission_refinement_source_audit.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent refined-source checks; no optical evaluations')


if __name__=='__main__':main()
