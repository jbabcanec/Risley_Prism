"""Exact scalar bounds and symbolic source reconstruction; no optical states."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.output_transmission_margins_2026_09_27 import (
    SECOND_SOURCE_ERROR,SECOND_COEFFICIENT as OLD_C,TERMINAL_ERROR,_fingerprint)
from risley_lattice.output_transmission_refinement_2026_09_27 import (
    SECOND_THRESHOLD as A,SECOND_COEFFICIENT as C,exit_margins_from_amplitude,
    refined_second_constraint,build_refined_output_margin_graph,
    verify_refined_output_margin_graph,refined_output_margins_for_cell)


def main():
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    c=F(237,250);umin=c*F(18,19)
    check('horizontal lower bound exact',umin==F(2133,2375))
    check('third glass cap has positive exact square slack',
        F(25,16)**2-(F(1801,1000)**2-umin**2)==F(1270233,288800000))
    check('second near-critical direction retains sign',umin>F(1,2))
    check('negative face improves transfer gain',umin>F(25,48))
    check('third slope support stays positive',F(9,10)-F(5,2)*c/19>0)
    check('second slope support stays positive',3-F(9,19)/umin>0)
    check('refined threshold reconstructed',A==51+48*c/25)
    check('refined coefficient reconstructed',C==OLD_C+18/umin+48*c/25)
    check('positive face domination at zero',150-A==F(303687,3125))
    check('positive face domination at cutoff',150-A+(C-450/umin-SECOND_SOURCE_ERROR)/19==F(38609287,493750))
    check('large-root branch automatic with exact slack',C/19-A==F(25975988623,18912600000))
    w,e,r=map(P.variable,range(3))
    constraint=refined_second_constraint(0,1,label='scalar_implication')
    check('amplitude implication exact polynomial identity',not (C*e+r-A-constraint.polynomial-(r-w)).terms)
    check('refinement exceeds former threshold fifty',A>50)
    # On [0,45], the new second-root floor exceeds the old one: the
    # difference has a positive slope and is positive at zero.
    check('refined scalar floor dominates old one on whole interval',A/C>45/OLD_C and C>OLD_C)
    at50=exit_margins_from_amplitude(50)
    check('second normalized floor at fifty exact',at50['second_chi_lower']==F(561437452800,216262877340829))
    check('second floor improves September17 bound',at50['second_chi_lower']>F(3,3250))
    check('terminal floor improves September17 explicit bound',at50['third_chi_lower']>F(6144000,144367141))
    check('new threshold retains second critical boundary',exit_margins_from_amplitude(A)['second_E_lower']==0)
    check('terminal threshold retains third critical boundary',exit_margins_from_amplitude(150)['third_E_lower']==0)
    for bad in (-1,True,1.0):
        try:exit_margins_from_amplitude(bad);refused=False
        except ValueError:refused=True
        check('invalid amplitude premise rejected '+str(bad),refused)

    forbidden=AssertionError('No optical record, state or witness evaluation allowed')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden),\
         patch.object(P,'evaluate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2);before=_fingerprint(graph)
        ports=((0,0),(1,0),(0,1),(1,1))
        cert=build_refined_output_margin_graph(graph,ports=ports)
        check('source-bound refined lift ready',cert['status']=='ready')
        check('complete reconstruction accepts',verify_refined_output_margin_graph(graph,None,cert))
        check('source graph unchanged',_fingerprint(graph)==before)
        ext=cert['graph'];sig=lambda row:(row.label,row.relation,row.polynomial.terms)
        check('every original equality retained',[sig(x) for x in ext.equalities[:len(graph.equalities)]]==[sig(x) for x in graph.equalities])
        check('every original inequality retained',[sig(x) for x in ext.inequalities[:len(graph.inequalities)]]==[sig(x) for x in graph.inequalities])
        check('all18 native priors retained',ext.priors==graph.priors and all(ext.rational_bounds[j]==graph.rational_bounds[j] for j in range(18)))
        check('both earlier cuts retained per port',all(sum(row.label.startswith(f'otm_{a}_{k}:') for row in ext.inequalities)==2 for a,k in ports))
        check('counts include old and refined cuts',cert['added_variables']==4 and cert['added_equalities']==4 and cert['added_inequalities']==16)
        check('zero absolute output retained',all(ext.rational_bounds[p['abs_output']][0]==0 for p in cert['descriptors']))
        check('quadratic degree retained',all(row.polynomial.degree<=2 for row in ext.equalities+ext.inequalities))
        local=dict(graph.rational_bounds);local[9]=(F(7,5),F(8,5))
        narrowed=build_refined_output_margin_graph(graph,local,ports=ports)
        child=dict(local);child[9]=(F(29,20),F(31,20))
        check('whole-cell child attachment accepts',refined_output_margins_for_cell(graph,child,narrowed)['status']=='ready')
        check('broader hull cannot inherit local bounds',refined_output_margins_for_cell(graph,None,narrowed)['status']=='unresolved')
        limited=build_refined_output_margin_graph(graph,ports=ports,max_ports=3)
        check('resource limit gives no substitute graph',limited['status']=='unresolved' and limited['graph'] is None)
        corrupt=deepcopy(cert);corrupt['graph'].inequalities[-1]=Constraint('forged',P.constant(-1),'ge')
        corrupt['extended_fingerprint']=_fingerprint(corrupt['graph'])
        check('self-hashed altered cut rejected',not verify_refined_output_margin_graph(graph,None,corrupt))
        corrupt=deepcopy(cert);corrupt['refinement_threshold']=F(53)
        check('metadata theorem inflation rejected',not verify_refined_output_margin_graph(graph,None,corrupt))
        corrupt=deepcopy(graph);corrupt.inequalities.pop()
        check('missing branch guard rejected',build_refined_output_margin_graph(corrupt,ports=ports)['status']=='unresolved')
        corrupt=deepcopy(graph);corrupt.equalities.pop()
        check('missing source equation rejected',build_refined_output_margin_graph(corrupt,ports=ports)['status']=='unresolved')
        corrupt=deepcopy(graph);corrupt.output_indices[-1].reverse()
        check('incorrect output mapping rejected',build_refined_output_margin_graph(corrupt,ports=ports)['status']=='unresolved')
        large=build_reduced_transfer_graph(200)
        full=build_refined_output_margin_graph(large,ports=tuple((axis,k) for axis in range(2) for k in range(200)))
        check('all400 actual output ports compiled',full['status']=='ready' and full['added_variables']==400)
        check('full200 retains every physical bound',all(full['graph'].rational_bounds[j]==large.rational_bounds[j] for j in range(18)))
        check('full200 refined counts correct',len(full['graph'].equalities)==len(large.equalities)+400 and len(full['graph'].inequalities)==len(large.inequalities)+1600)

    files=('risley_lattice/output_transmission_refinement_2026_09_27.py',
        'paper/OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md',
        'experiments/output_transmission_refinement_control_2026_09_27.py',
        'risley_lattice/output_transmission_margins_2026_09_27.py',
        'paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md',
        'paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md')
    report=dict(status='PASS',checks=len(checks),check_names=checks,
        threshold=str(A),coefficient=str(C),full200_added_variables=400,
        full200_added_equalities=400,full200_added_inequalities=1600,
        second_chi_lower_at_fifty=str(at50['second_chi_lower']),
        third_chi_lower_at_fifty=str(at50['third_chi_lower']),
        optical_record_evaluations=0,physical_state_evaluations=0,
        optical_forward_calls=0,optical_contractor_visits=0,full18_recovery_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/output_transmission_refinement_control.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(output))))


if __name__=='__main__':main()
