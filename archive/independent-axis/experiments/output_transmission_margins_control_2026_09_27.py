"""Exact algebra and symbolic source controls; no optical observation/state."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.optical_relaxation_2026_09_27 import compile_optical_relaxation
from risley_lattice.output_transmission_margins_2026_09_27 import (
    GAIN,SECOND_SOURCE_CAP,SECOND_SOURCE_ERROR,SECOND_COEFFICIENT,TERMINAL_POSITION_CAP,
    TERMINAL_ERROR,exit_margins_from_amplitude,margin_constraints,
    build_output_margin_graph,verify_output_margin_graph,output_margins_for_cell,_fingerprint)


def main():
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    g=GAIN;c=F(237,250);nu=F(1801,1000)
    check('unit-direction comparison c<3/sqrt10',c*c<F(9,10))
    check('small-root branch keeps incoming sign',c*F(19,20)>F(1,2))
    check('third glass root upper from second near-criticality',nu*nu-(c*F(19,20))**2<F(25,16)**2)
    L0=c-F(25,48)
    check('f9/10 comparison has positive right side',L0>0)
    check('f9/10 strictly below L0',F(289,1629)<L0*L0)
    check('direction comparison slope exceeds2/5',F(181,100)**3<F(25,4))
    check('resulting signed air slope stays positive',F(9,10)-F(5,2)*c*F(1,20)>0)
    check('second nuisance cap reconstructed',8*g+3*g*F(3,8)+15*F(17,10)+3*F(9,10)==SECOND_SOURCE_CAP)
    check('second transfer coefficient reconstructed',g*F(1000,63)*SECOND_SOURCE_CAP==SECOND_SOURCE_ERROR)
    check('second final coefficient reconstructed',SECOND_SOURCE_ERROR+125*c==SECOND_COEFFICIENT)
    check('large-root case automatically satisfies inequality',SECOND_COEFFICIENT/20>45)
    check('terminal position cap reconstructed',8*g*g+3*g*g*F(3,8)+3*g*F(9,10)+
          15*(g*F(17,10)+F(166,15))+3*F(6,5)==TERMINAL_POSITION_CAP)
    check('terminal glass/normal ratio cap',1-F(1,3)*F(6,5)==F(3,5))
    check('second glass/normal ratio cap',1-F(1,3)*F(9,10)==F(7,10))
    check('terminal error coefficient reconstructed',F(5,3)*TERMINAL_POSITION_CAP==TERMINAL_ERROR)
    A1,A2,A3,Bg1,x1,x2,B2,B3,T1,T2,T3,d,gap,z=S.symbols('A1 A2 A3 Bg1 x1 x2 B2 B3 T1 T2 T3 d gap z')
    output=A3*A2*A1*z+3*(A3*A2*Bg1+A3*A2*x1/B2+A3*x2/B3)+gap*A3*(A2*T1+T2)+d*T3
    L=A1*z+3*Bg1+gap*T1+3*x1/B2
    check('source grouping exact for second root',S.expand(output-(A3*A2*L+A3*(gap*T2+3*x2/B3)+d*T3))==0)
    terminal=A2*A1*z+3*A2*Bg1+3*A2*x1/B2+gap*(A2*T1+T2)+3*x2/B3
    check('source grouping exact for terminal root',S.expand(output-(d*T3+A3*terminal))==0)
    w,e2,e3,r=map(P.variable,range(4))
    cuts=margin_constraints(0,1,2)
    check('second amplitude implication is exact nonnegative multiplier identity',
          not (SECOND_COEFFICIENT*e2+r-45-cuts[0].polynomial-(r-w)).terms)
    check('terminal amplitude implication is exact nonnegative multiplier identity',
          not ((150+3*r+4*TERMINAL_ERROR)*e3+r-150-cuts[1].polynomial-(r-w)*(1+3*e3)).terms)
    d0,R,E=S.symbols('d0 R E')
    check('terminal combination has correct sign',S.expand(
          (150+3*R+4*S.Rational(TERMINAL_ERROR.numerator,TERMINAL_ERROR.denominator))*E+R-150
          -(4*(R+S.Rational(TERMINAL_ERROR.numerator,TERMINAL_ERROR.denominator))*E-(150-R)*(1-E)))==0)
    # Scalar output-radius premises, never instantiated as optical records.
    at20=exit_margins_from_amplitude(20)
    check('abstract R20 second margin exact',at20['second_E_lower']==F(100800,4063517))
    check('abstract R20 terminal margin exact',at20['third_E_lower']==F(3328,43883))
    check('normalized roots converted outward',at20['second_chi_lower']==F(200,211)*at20['second_E_lower'])
    radii=(F(0),F(20),F(44),F(45),F(100),F(150),F(1000))
    margins=[exit_margins_from_amplitude(r0) for r0 in radii]
    check('larger amplitude cannot increase either margin',all(margins[j][key]>=margins[j+1][key]
        for j in range(len(radii)-1) for key in ('second_E_lower','third_E_lower')))
    check('second boundary critical branch retained',margins[3]['second_E_lower']==0 and margins[3]['third_E_lower']>0)
    check('large-output critical branches retained',margins[-1]['second_E_lower']==margins[-1]['third_E_lower']==0)
    for bad in (-1,1.0,True):
        try:exit_margins_from_amplitude(bad);refused=False
        except ValueError:refused=True
        check('invalid output-radius premise rejected:'+str(bad),refused)

    forbidden=AssertionError('Optical state/record evaluation is outside this control')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden),\
         patch.object(P,'evaluate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(3);before=_fingerprint(graph)
        ports=tuple((axis,k) for axis in range(2) for k in range(3))
        certificate=build_output_margin_graph(graph,ports=ports)
        check('actual symbolic source accepts',certificate['status']=='ready')
        check('actual source graph unchanged',_fingerprint(graph)==before)
        check('full replay accepts',verify_output_margin_graph(graph,None,certificate))
        extended=certificate['graph'];sig=lambda v:(v.label,v.relation,v.polynomial.terms)
        check('all original constraints retained',all(sig(a)==sig(b) for a,b in zip(graph.equalities,extended.equalities)) and
              all(sig(a)==sig(b) for a,b in zip(graph.inequalities,extended.inequalities)))
        check('all18 original physical priors and intervals retained',extended.priors==graph.priors and
              extended.physical_names==graph.physical_names and all(extended.rational_bounds[j]==graph.rational_bounds[j] for j in range(18)))
        check('six absolute-value roots and18 inequalities added',certificate['added_variables']==6 and
              certificate['added_equalities']==6 and certificate['added_inequalities']==18)
        check('all derived constraints degree<=2',max(v.polynomial.degree for v in extended.equalities+extended.inequalities)<=2)
        check('zero absolute outputs allowed',all(extended.rational_bounds[p['abs_output']][0]==0 for p in certificate['descriptors']))
        check('absolute root guard is closed',all(c.relation=='ge' for c in extended.inequalities if c.label.startswith('otm_')))
        local=dict(graph.rational_bounds);local[9]=(F(7,5),F(8,5))
        narrowed=build_output_margin_graph(graph,local,ports=ports)
        child=dict(local);child[9]=(F(29,20),F(31,20))
        check('full-coordinate child attachment accepts',output_margins_for_cell(graph,child,narrowed)['status']=='ready')
        check('broader hull rejects local aux bounds',output_margins_for_cell(graph,None,narrowed)['status']=='unresolved')
        check('resource cap returns unresolved with no graph',build_output_margin_graph(graph,ports=ports,max_ports=2)['status']=='unresolved')
        corrupt=deepcopy(certificate);corrupt['graph'].inequalities[-1]=Constraint(corrupt['graph'].inequalities[-1].label,P.constant(-1),'ge')
        corrupt['extended_fingerprint']=_fingerprint(corrupt['graph'])
        check('self-hashed forged root cut rejected',not verify_output_margin_graph(graph,None,corrupt))
        corrupt=deepcopy(graph);corrupt.equalities.pop()
        check('missing source output equation rejected',build_output_margin_graph(corrupt,ports=ports)['status']=='unresolved')
        corrupt=deepcopy(graph);corrupt.inequalities.pop()
        check('missing source guard rejected',build_output_margin_graph(corrupt,ports=ports)['status']=='unresolved')
        corrupt=deepcopy(graph);corrupt.output_indices[-1].reverse()
        check('changed output map rejected',build_output_margin_graph(corrupt,ports=ports)['status']=='unresolved')
        # Compose with last turn's full source-preserving layers without
        # changing their frozen modules or passing observations to them.
        composed=compile_optical_relaxation(graph,cone_port_limit=12,
            energy_ports=((0,0),(0,1)),energy_pairs=((0,0,1),),
            output_pairs=((0,0,1),(1,0,1)),output_pivots=((0,1),))
        check('prior compiler ready',composed['status']=='ready')
        mixed=build_output_margin_graph(composed['graph'],ports=ports)
        check('all earlier optical layers accepted and retained',mixed['status']=='ready' and
            len(mixed['graph'].equalities)==len(composed['graph'].equalities)+6 and
            len(mixed['graph'].inequalities)==len(composed['graph'].inequalities)+18)
        check('composed-source replay accepts',verify_output_margin_graph(composed['graph'],None,mixed))
        large=build_reduced_transfer_graph(200)
        all_ports=tuple((axis,k) for axis in range(2) for k in range(200))
        full=build_output_margin_graph(large,ports=all_ports)
        check('all400 exact output ports compiled',full['status']=='ready' and full['added_variables']==400)
        check('full200 all physical bounds unchanged',all(full['graph'].rational_bounds[j]==large.rational_bounds[j] for j in range(18)))
    files=['risley_lattice/output_transmission_margins_2026_09_27.py',
        'paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md','experiments/output_transmission_margins_control_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py','risley_lattice/algebraic_graph.py',
        'risley_lattice/optical_relaxation_2026_09_27.py','paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md']
    report=dict(status='PASS',checks=len(checks),check_names=checks,
        second_coefficient=str(SECOND_COEFFICIENT),terminal_error=str(TERMINAL_ERROR),
        abstract_amplitude20={k:str(v) for k,v in at20.items() if k.endswith('_lower')},
        full200_original_variables=len(large.variable_names),full200_extended_variables=len(full['graph'].variable_names),
        full200_added_equalities=full['added_equalities'],full200_added_inequalities=full['added_inequalities'],
        optical_record_evaluations=0,physical_state_evaluations=0,optical_forward_calls=0,optical_contractor_visits=0,
        full18_recovery_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/output_transmission_margins_control.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(out))))


if __name__=='__main__':main()
