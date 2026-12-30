"""Whole-scalar proof, generic rectangle controls and symbolic source binding."""
from fractions import Fraction as F
from math import comb
from pathlib import Path
from hashlib import sha256
from itertools import product
from copy import deepcopy
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import terminal_output_band_v16_2026_09_27 as k
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def zero(name,value):check(name,sp.cancel(value)==0)
    # No scalar point is an optical state; all ray/geometry symbols stay free.
    q,R,T,c,s,d,Y,A0,B0=sp.symbols('q R T c s d Y A0 B0',nonzero=True)
    b=q*c-R*s;v=q*s+R*c;J=c+q*R*b/T;K=s+q*R*v/T
    zero('J rotated contact expansion',J-(c*(1+q*q*R/T)-s*q*R*R/T))
    zero('K rotated contact expansion',K-(s*(1+q*q*R/T)+c*q*R*R/T))
    zero('face cosine cancels in sine derivative',
         (T-R)*(d*(c*A0-s*B0)-Y*(s*A0+c*B0))/(c*R*R*v)
         -(T-R)*A0/(R*R*v)*(d*(1-(s/c)*(B0/A0))-Y*(s/c+B0/A0)))
    n,z,r,t=sp.symbols('n z r t',real=True)
    N=sp.Rational(169,100)
    q2=(1-N*r*r)/(1-r*r);R2=(N-1)*r*r/(1-r*r)
    zero('root ratio substitution reconstructs unit relation',q2+R2-1)
    zero('root ratio substitution reconstructs glass relation',R2-r*r*(N-q2))
    denominator=1+r-r*r-N*r**3
    zero('positive denominator unsquared factor',denominator-(1-r*r)*(1+q2*r))
    theta2=q2*R2*r*r/(1+q2*r)**2
    zero('exact contact ratio square under substitution',theta2-(N-1)*r**4*(1-N*r*r)/denominator**2)
    polynomial=sp.expand(9*denominator**2-121*(N-1)*r**4*(1-N*r*r))
    displayed=sp.Rational(3,1000)*(55601*r**6+10140*r**5-34970*r**4-16140*r**3-3000*r*r+6000*r+3000)
    zero('displayed sextic is exact',polynomial-displayed)
    bernstein=[]
    for j in range(16):
        lo=sp.Rational(10*j,13*16);hi=sp.Rational(10*(j+1),13*16)
        sub=sp.Poly(polynomial.subs(r,lo+(hi-lo)*t).expand(),t)
        coefficients=tuple(sum(sub.nth(i)*sp.Rational(comb(a,i),comb(6,i)) for i in range(a+1)) for a in range(7))
        replay=sum(coefficients[a]*comb(6,a)*t**a*(1-t)**(6-a) for a in range(7))
        zero('Bernstein full polynomial replay '+str(j),replay-sub.as_expr())
        check('strictly positive complete interval '+str(j),min(coefficients)>0)
        bernstein.append(tuple(F(v) for v in coefficients))
    check('least exact coefficient bound',min(v for row in bernstein for v in row)==F(1203411567,14974189568))
    check('root-ratio interval excludes denominator zero',F(10,13)<1)
    check('native binary lower glass is above rational envelope',F(1.3)>F(13,10))
    check('native18 tangent cap from elementary trig envelopes',F(11,35)/(1-F(11,35)**2/2)<F(1,3))
    check('terminal15 tangent cap exact radical proof',F(173,100)**2<3)
    check('old unspecialized band wider than v15',F(27,19)>F(6965,5662))
    check('new native18 band exceeds old unspecialized band',F(3,2)>F(27,19))
    check('new terminal15 band exceeds native18 bound',F(1019,597)>F(3,2))
    check('old unspecialized derivative coefficient replay',F(108,425)*F(9,10)==F(486,2125))
    check('old in-distance specialization replay',F(486,2125)*(1-F(19,27))==F(144,2125))
    check('new native18 derivative distance coefficient',F(3,10)*(1-F(1,3)*F(3,11))==F(3,11))
    check('new native18 derivative output coefficient',F(3,10)*(F(1,3)+F(3,11))==F(2,11))
    check('new15 derivative distance coefficient',F(3,10)*(1-F(27,100)*F(3,11))==F(3057,11000))
    check('new15 derivative output coefficient',F(3,10)*(F(27,100)+F(3,11))==F(1791,11000))
    # Algebraic scalar-band calls are not supplied optical data.
    for name,ratio in (('native18',F(3,2)),('terminal15',F(1019,597))):
        interior=k.terminal_band_constants((1,2),(-1,1),terminal_cap=name)
        boundary=k.terminal_band_constants((1,2),(-ratio,ratio),terminal_cap=name)
        check(name+' exact open output ratio',interior['output_to_distance_band']==ratio)
        check(name+' positive conditional inverse bound',interior['status']=='conditional_inverse_interval' and interior['compatible_sine_diameter_upper']>0)
        check(name+' boundary remains unresolved',boundary['status']=='unresolved' and boundary['compatible_sine_diameter_upper'] is None)
        check(name+' no root existence center or union-diameter premise',not interior['root_existence_proved'] and not interior['center_root_required'] and interior['diameter_is_per_fixed_upstream_fiber'] and not interior['whole_upstream_union_diameter_proved'])
        check(name+' band implies positive quartic numerator',k.SLOPE_CAPS[name]*ratio<1)
        check(name+' exact scalar proof replay',k.verify_terminal_band_constants((1,2),(-1,1),interior,terminal_cap=name))
    # Exact quartic source identities retain every unknown argument.
    a,B,p,g,m=sp.symbols('a B p g m',nonzero=True)
    Wq=Y*(1-m*g)-(p+3*g);L=d-m*(p+(d+3)*g)
    zero('quartic positive-root guard identity',L-m*Wq-(d-m*Y)*(1-m*g))
    qq,GG=sp.symbols('qq GG',nonzero=True)
    gain=(1-m*qq)/(1-m*g);out=gain*(p+3*g)+d*qq
    zero('quartic rational outgoing slope identity',(Wq-qq*L).subs(Y,out))
    zero('quartic L source-gain relation',(L*gain-(d-m*Y)).subs(Y,out))
    A=sp.symbols('A',real=True)
    zero('derivative gain difference reciprocal identity',(T-R)*(T+R)-(T*T-R*R))
    # A nonempty band inverse with no center root: only a generic identity map.
    domain=(F(0),F(1,5));band=(F(1,10),F(1,2))
    inverse=(max(domain[0],band[0]),min(domain[1],band[1]))
    check('generic noisy-center trap has a nonempty preimage',inverse[0]<inverse[1])
    check('generic noisy-center trap center is unattained',sum(band)/2>domain[1])

    # Nonoptical complex rotor examples with no division by an amplitude.
    def rect(x,y,epsilon=F(0)):return ((x-epsilon,x+epsilon),(y-epsilon,y+epsilon))
    bent=(rect(F(1,10),0,F(1,1000)),rect(F(3,50),F(2,25),F(1,1000)),rect(F(1,10),0,F(1,1000)))
    defect=k.recurrence_rectangle_gate(bent)
    check('equal-amplitude bent generic sequence is rejected',defect['status']=='conditional_exclusion')
    check('bent centers have exactly equal norms',F(1,10)**2==F(3,50)**2+F(2,25)**2)
    check('generic gate exact replay',k.verify_recurrence_rectangle_gate(bent,defect))
    zeros=(rect(0,0,F(1,10)),)*4
    check('zero branch with speed phase freedom survives',k.recurrence_rectangle_gate(zeros)['status']=='unresolved')
    check('budget exhaustion cannot exclude',k.recurrence_rectangle_gate(bent,max_pairs=0)['status']=='unresolved')
    values=[];x,y=F(1,10),F(0)
    for j in range(5):
        values.append(rect(x,y,F(1,10000)));x,y=F(3,5)*x-F(4,5)*y,F(4,5)*x+F(3,5)*y
    check('true generic complex recurrence survives rectangle gate',k.recurrence_rectangle_gate(values)['status']=='unresolved')
    wrong=deepcopy(defect);wrong['rectangle_provenance_verified']=True
    check('unproved optical provenance rejected on replay',not k.verify_recurrence_rectangle_gate(bent,wrong))
    wrong=deepcopy(defect);wrong['zero_amplitude_retained']=1
    check('typed certificate corruption rejected',not k.verify_recurrence_rectangle_gate(bent,wrong))
    # Formal recurrence identity, no assigned rotor or optical state.
    x0,y0,cr,sr=sp.symbols('x0 y0 cr sr',real=True)
    zs=[x0+sp.I*y0]
    for j in range(4):zs.append(sp.expand((cr+sp.I*sr)*zs[-1]))
    for i,j in ((0,1),(0,3),(1,3)):
        zero('division-free symbolic recurrence '+str((i,j)),zs[i+1]*zs[j]-zs[i]*zs[j+1])

    forbidden=AssertionError('Optical numerical operation forbidden')
    patches=[patch.object(ReducedTransferGraph,name,side_effect=forbidden) for name in ('evaluate','witness_from_theta','observation_constraints')]
    patches.append(patch.object(Polynomial,'evaluate',side_effect=forbidden))
    for pch in patches:pch.start()
    try:
        graph=build_reduced_transfer_graph(4);before=tuple(graph.equalities)
        symbolic=k.compile_terminal_recurrence_constraints(graph)
        check('actual original terminal identities source compile',symbolic['status']=='ready')
        check('source compiler adds no constraints or observations',tuple(graph.equalities)==before and not symbolic['source_constraints_replaced'])
        check('original physical ordering and18 parameters retained',symbolic['physical_order_preserved'] and symbolic['all18_coordinates_retained'] and tuple(graph.physical_names)==tuple(graph.variable_names[:18]))
        check('actual four-sample ports give four quadratic constraints',len(symbolic['constraints'])==4 and all(c.polynomial.degree<=2 for c in symbolic['constraints']))
        check('original source replay verifies',k.verify_terminal_recurrence_constraints(graph,symbolic))
        altered=deepcopy(graph);index=next(i for i,c0 in enumerate(altered.equalities) if c0.label=='U_2_1:value')
        old=altered.equalities[index];altered.equalities[index]=Constraint(old.label,old.polynomial+1,'eq')
        check('corrupted actual rotor recurrence refused',k.compile_terminal_recurrence_constraints(altered)['status']=='unresolved')
        added=deepcopy(graph);added.inequalities.append(Constraint('v16extra',Polynomial.variable(16),'ge'))
        check('added source restriction cannot replay foreign binding',not k.verify_terminal_recurrence_constraints(added,symbolic))
        cap=k.compile_terminal_recurrence_constraints(graph,max_pairs=0)
        check('source cap retains original graph with no emitted constraints',cap['status']=='unresolved' and not cap['constraints'])
        full=k.compile_terminal_recurrence_constraints(build_reduced_transfer_graph(200))
        check('full200 source compiles198 complex necessities',full['status']=='ready' and len(full['constraints'])==396)
        check('native phase speed and zero stratum explicitly preserved',full['original_native_phase_speed_constraints_required'] and full['zero_wedge_branch_preserved'])
        check('source compilation does not manufacture inverse rectangles',not full['implicit_inverse_rectangles_verified'])
    finally:
        for pch in reversed(patches):pch.stop()
    paths=('risley_lattice/terminal_output_band_v16_2026_09_27.py',
        'paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md','experiments/terminal_output_band_v16_2026_09_27.py',
        'paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md','paper/T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md',
        'paper/LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md','paper/STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md',
        'paper/INVERSE_GRAPH_ATTACK_2026_09_27.md','paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'risley_lattice/reduced_rotor_ports.py','risley_lattice/reduced_transfer_graph.py',
        'risley_lattice/model.py','reverse_problem_v2/core.py')
    result=dict(status='PASS',check_count=len(checks),checks=checks,
        bernstein_coefficients=[[str(v) for v in row] for row in bernstein],
        bernstein_minimum='1203411567/14974189568',contact_ratio_strict_upper='3/11',
        old_unspecialized_output_band='27/19',native18_output_band='3/2',terminal15_output_band='1019/597',
        native18_sine_derivative_lower='(3*d-2*W)/11',terminal15_sine_derivative_lower='(3057*d-1791*W)/11000',
        all15_other_coordinates_retained=True,center_root_required=False,
        actual_terminal_rotor_elimination_new=False,full15_outer_confinement_proved=False,
        full200_symbolic_constraints=396,physical_parameters_retained=18,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        full18_inverse_proved=False,source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/terminal_output_band_v16.json'
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),native18_band='3/2',terminal15_band='1019/597',source_constraints=396)))


if __name__=='__main__':main()
