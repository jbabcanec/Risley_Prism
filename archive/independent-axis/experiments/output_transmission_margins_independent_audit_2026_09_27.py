"""Independent source/whole-domain audit; no optical values or contractions."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_relaxation_2026_09_27 import compile_optical_relaxation
from risley_lattice.output_geometry_bridge_2026_09_27 import _fingerprint
from risley_lattice.output_transmission_margins_2026_09_27 import (
    build_output_margin_graph as build,verify_output_margin_graph as verify,
    output_margins_for_cell as attach,exit_margins_from_amplitude as margins,
    SECOND_COEFFICIENT,TERMINAL_ERROR,TERMINAL_POSITION_CAP,SECOND_SOURCE_CAP)


def main():
    checks=[]
    def check(label,result):
        assert result,label
        checks.append(label)
    c=F(237,250);g=F(11,8);nu=F(1801,1000)
    check('second root unit-direction coefficient',10*c*c<9)
    check('second small-root branch preserves direction sign',c*F(19,20)>F(1,2))
    check('third glass component bound',nu*nu-(c*F(19,20))**2<F(25,16)**2)
    L0=c-F(25,48)
    check('squared slope threshold comparison',L0>0 and L0*L0>F(17**2,9*181))
    check('slope derivative lower bound',F(181,100)**3<F(25,4))
    check('positive lower slope in whole small-root branch',F(9,10)-F(5,2)*c*F(1,20)>0)
    lcap=8*g+3*g*F(3,8)+15*F(17,10)+3*F(9,10)
    check('upstream nuisance cap',lcap==SECOND_SOURCE_CAP==F(13039,320))
    check('second transfer gain per-root bound',1/(F(9,100)*F(7,10))==F(1000,63))
    c2=125*c+g*F(1000,63)*lcap
    check('global second output-root coefficient',c2==SECOND_COEFFICIENT==F(4063517,4032))
    check('large-root branch needs no extra assumption',c2/20>45)
    pcap=8*g*g+3*g*g*F(3,8)+3*g*F(9,10)+15*(g*F(17,10)+F(166,15))+3*F(6,5)
    check('terminal upstream position cap',pcap==TERMINAL_POSITION_CAP==F(115521,512))
    check('terminal root coefficient',F(5,3)*pcap==TERMINAL_ERROR==F(192535,512))
    R,W,e2,e3,C2,M=S.symbols('R W e2 e3 C2 M',real=True)
    check('second amplitude consequence is a nonnegative combination',S.expand(
        C2*e2+R-45-(C2*e2+W-45)-(R-W))==0)
    check('third amplitude consequence is a nonnegative combination',S.expand(
        (150+3*R+4*M)*e3+R-150-((150+4*M)*e3+3*W*e3+W-150)-(R-W)*(1+3*e3))==0)
    check('terminal direction inequalities combine with correct sign',S.expand(
        (150-R)*(1-e3)-4*(R+M)*e3-150+R+(150+3*R+4*M)*e3)==0)
    for radius in (F(0),F(20),F(45),F(150),F(1000)):
        answer=margins(radius)
        check('abstract amplitude implication '+str(radius),
            answer['second_E_lower']==max(F(0),(45-radius)/c2) and
            answer['third_E_lower']==max(F(0),(150-radius)/(150+3*radius+4*TERMINAL_ERROR)) and
            answer['both_later_exit_roots_positive']==(radius<45))
    for bad in (-1,True,0.1):
        try:margins(bad);rejected=False
        except ValueError:rejected=True
        check('invalid abstract radius rejected '+repr(bad),rejected)

    graph=build_reduced_transfer_graph(1)
    before=_fingerprint(graph)
    ports=((0,0),(1,0))
    certificate=build(graph,ports=ports)
    check('both source axes accepted',certificate['status']=='ready')
    check('source content unchanged',_fingerprint(graph)==before)
    check('exact whole-source replay',verify(graph,None,certificate))
    result=certificate['graph']
    rows=lambda seq:tuple((row.label,row.relation,row.polynomial.terms) for row in seq)
    check('all eighteen original priors and bounds retained',result.priors==graph.priors and
        result.physical_names==graph.physical_names and all(result.rational_bounds[j]==graph.rational_bounds[j] for j in range(18)))
    check('all source equations and guards retained',
        rows(result.equalities[:len(graph.equalities)])==rows(graph.equalities) and
        rows(result.inequalities[:len(graph.inequalities)])==rows(graph.inequalities))
    check('one auxiliary equality and three inequalities per axis',
        len(result.variable_names)-len(graph.variable_names)==2 and
        len(result.equalities)-len(graph.equalities)==2 and
        len(result.inequalities)-len(graph.inequalities)==6)
    check('all added guard relations closed and quadratic',all(row.relation=='ge' and row.polynomial.degree<=2
        for row in result.inequalities[len(graph.inequalities):]))
    for desc in certificate['descriptors']:
        wi,yi=desc['abs_output'],desc['output']
        w,y=P.variable(wi),P.variable(yi)
        check('absolute output equation axis '+str(desc['axis']),any(
            row.polynomial.terms==(w*w-y*y).terms for row in result.equalities[len(graph.equalities):]))
        check('zero absolute output retains closed root branch axis '+str(desc['axis']),
            result.rational_bounds[wi][0]==0 and any(row.relation=='ge' and row.polynomial.terms==w.terms
                for row in result.inequalities[len(graph.inequalities):]))
    # Symbolic compilation only: no graph contractor or optical evaluation.
    composed=compile_optical_relaxation(graph,cone_port_limit=4,energy_ports=((0,0),(1,0),(2,0)))
    check('existing four-layer symbolic source compiles',composed['status']=='ready')
    added=build(composed['graph'],ports=ports)
    check('constraint-preserving source extension with tighter bounds accepted',
        added['status']=='ready' and verify(composed['graph'],None,added))
    check('all supplied composite equations and guards retained',
        rows(added['graph'].equalities[:len(composed['graph'].equalities)])==rows(composed['graph'].equalities) and
        rows(added['graph'].inequalities[:len(composed['graph'].inequalities)])==rows(composed['graph'].inequalities))

    # Source proof must recognize every original physical branch, including
    # branches not at a selected output. Bounds/metadata cannot be substituted.
    for kind in ('equation','guard','glass0','glass1','glass2','phase_name','output','sampling','prior','namespace'):
        bad=deepcopy(graph)
        if kind=='equation':
            j=next(j for j,row in enumerate(bad.equalities) if row.label=='prism_1_0_2:unit')
            row=bad.equalities[j];bad.equalities[j]=Constraint(row.label,row.polynomial+1,row.relation)
        elif kind=='guard':bad.inequalities.pop()
        elif kind.startswith('glass'):
            j=9+int(kind[-1]);bad.rational_bounds[j]=(F(13,10),bad.rational_bounds[j][1])
        elif kind=='phase_name':bad.variable_names[6]='substituted_phase'
        elif kind=='output':bad.output_indices[0]=list(reversed(bad.output_indices[0]))
        elif kind=='sampling':bad.dt=F(1,10)
        elif kind=='prior':bad.priors.pop()
        else:bad.inequalities.append(Constraint('otm_0_0:second_exit',P.constant(0),'ge'))
        check('changed source or derived namespace rejected '+kind,build(bad,ports=((0,0),))['status']=='unresolved')
    local=dict(graph.rational_bounds)
    scoped_indices=list(range(18))+[graph.output_indices[0][0]]
    for j in scoped_indices:
        lo,hi=local[j];local[j]=((3*lo+hi)/4,(lo+3*hi)/4)
    scoped=build(graph,local,ports=ports)
    check('local complete source cell accepted',verify(graph,local,scoped))
    for j in scoped_indices:
        wide=dict(local);wide[j]=graph.rational_bounds[j]
        check('source hull broadening rejected '+graph.variable_names[j],attach(graph,wide,scoped)['status']=='unresolved')
    child=dict(local)
    for j in scoped_indices:
        lo,hi=child[j];child[j]=((lo+hi)/2,(lo+hi)/2)
    check('contained singleton child accepted',attach(graph,child,scoped)['status']=='ready')
    for kind in ('definition','root_sign','margin','abs_bound','native_bound','prior'):
        bad=deepcopy(certificate);altered=bad['graph']
        if kind=='definition':
            row=altered.equalities[-1];altered.equalities[-1]=Constraint(row.label,row.polynomial+1,row.relation)
        elif kind=='root_sign':
            j=len(graph.inequalities);row=altered.inequalities[j];altered.inequalities[j]=Constraint(row.label,-row.polynomial,row.relation)
        elif kind=='margin':
            row=altered.inequalities[-1];altered.inequalities[-1]=Constraint(row.label,row.polynomial+1,row.relation)
        elif kind=='abs_bound':altered.rational_bounds[len(graph.variable_names)]=(F(0),F(0))
        elif kind=='native_bound':altered.rational_bounds[9]=(F(3,2),F(3,2))
        else:altered.priors.pop()
        bad['extended_fingerprint']=_fingerprint(altered)
        check('self-consistent forged extension rejected '+kind,not verify(graph,None,bad))
    for malformed in (None,[],{},1,{'status':'ready'}):
        check('malformed certificate rejected '+repr(malformed),not verify(graph,None,malformed))
        check('malformed attachment stays unresolved '+repr(malformed),attach(graph,None,malformed)['status']=='unresolved')
    for options in ({'ports':((False,0),)},{'ports':((0,False),)},
                    {'ports':((0,0),(0,0))},{'ports':ports,'max_ports':0}):
        answer=build(graph,**options)
        check('invalid or capped construction returns no graph '+repr(options),answer['status']=='unresolved' and answer['graph'] is None)
    paths=('risley_lattice/output_transmission_margins_2026_09_27.py',
           'paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md',
           'experiments/output_transmission_margins_independent_audit_2026_09_27.py',
           'paper/OUTPUT_TRANSMISSION_MARGINS_INDEPENDENT_AUDIT_2026_09_27.md')
    report=dict(status='PASS',independent_audit=True,check_count=len(checks),checks=checks,
        all18_prior_retention=True,zero_and_critical_branches_preserved_subject_to_necessary_output_cuts=True,
        source_checked_composed_graph_accepted=True,observations_instantiated=0,
        optical_states_evaluated=0,optical_forward_calls=0,optical_graph_contractions=0,
        abstract_radii_are_hypotheses_not_observed_records=True,full18_recovery_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/constructive_turbo_2026_09_27/output_transmission_margins_independent_audit.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent whole-domain/source checks; no optical evaluations')


if __name__=='__main__':main()
