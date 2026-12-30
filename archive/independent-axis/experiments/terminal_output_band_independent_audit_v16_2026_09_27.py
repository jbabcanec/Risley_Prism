"""Independent scalar/source audit; all numerical fixtures are nonoptical."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
from unittest.mock import patch
import json
import sys
import sympy as s

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import terminal_output_band_v16_2026_09_27 as k
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def multiply(z,w):return (z[0]*w[0]-z[1]*w[1],z[0]*w[1]+z[1]*w[0])
def subtract(z,w):return (z[0]-w[0],z[1]-w[1])
def rectangle(z,radius=F(0)):return tuple((a-radius,a+radius) for a in z)


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def zero(name,value):check(name,s.cancel(value)==0)
    def refuses(action):
        try:action();return False
        except (ValueError,TypeError):return True
    r=s.symbols('r',real=True);N=s.Rational(169,100)
    x=(1-N*r**2)/(1-r**2);y=(N-1)*r**2/(1-r**2)
    ratio2=s.factor(x*y*r**2/(1+x*r)**2)
    denominator=(1+r-r*r-N*r**3)**2
    raw=s.Poly(s.cancel(9*denominator-121*ratio2*denominator),r,domain=s.QQ)
    displayed=s.Rational(3,1000)*(55601*r**6+10140*r**5-34970*r**4-16140*r**3-3000*r*r+6000*r+3000)
    zero('contact polynomial rebuilt from ratio definition',raw.as_expr()-displayed)
    zero('root quotient identities rebuilt',x+y-1)
    zero('glass root relation rebuilt',y-r*r*(N-x))
    # Independent exact Sturm division, not the author Bernstein partition.
    chain=[raw,raw.diff()]
    while chain[-1].degree()>0:chain.append(-chain[-2].rem(chain[-1]))
    check('Sturm chain reaches a nonzero constant',[p.degree() for p in chain]==[6,5,4,3,2,1,0])
    for j in range(2,len(chain)):
        zero('exact Sturm remainder '+str(j),chain[j].as_expr()+chain[j-2].rem(chain[j-1]).as_expr())
    signs=[];variations=[]
    for endpoint in (s.Rational(0),s.Rational(10,13)):
        row=tuple(int(s.sign(p.eval(endpoint))) for p in chain)
        check('Sturm endpoint has no zeros '+str(endpoint),all(row))
        signs.append(row);variations.append(sum(a!=b for a,b in zip(row,row[1:])))
    check('equal Sturm variations prove no interior roots',variations==[2,2])
    check('positive polynomial at both closed endpoints',raw.eval(0)==9 and raw.eval(s.Rational(10,13))==s.Rational(42849,28561))
    check('r denominator remains positive on closed domain',F(10,13)<1)
    check('native glass uses outward rational lower endpoint',F(1.3)>F(13,10))
    check('native18 tangent outer cap exact',(F(11,35)/(1-F(11,35)**2/2))<F(1,3))
    check('fifteen tangent outer cap exact',F(173,100)**2<3)
    check('new native band exceeds old unspecialized band',F(3,2)>F(27,19)>F(6965,5662))
    check('old derivative coefficients independently reconstructed',F(24,85)*F(9,10)*F(9,10)==F(486,2125)
          and F(486,2125)*(1-F(19,27))==F(144,2125))
    corners=0
    for cap,ratio,ad,ay in [('native18',F(3,2),F(3,11),F(2,11)),
                           ('terminal15',F(1019,597),F(3057,11000),F(1791,11000))]:
        M=k.SLOPE_CAPS[cap];rr=F(3,11)
        check(cap+' exact derivative coefficients',F(3,10)*(1-M*rr)==ad and F(3,10)*(M+rr)==ay)
        check(cap+' enlarged band preserves quartic sign reserve',M*ratio<1)
        for d in (F(3),F(7)):
            W=ratio*d*F(3,4);bound=(1-M*rr)*d-(M+rr)*W
            for m,b,Y in product((-M,M),(-rr,rr),(-W,W)):
                assert d*(1-m*b)-Y*(m+b)>=bound;corners+=1
        check(cap+' independent multiaffine corner lower bound',True)
        interval=(F(-1,7),F(5,6));proof=k.terminal_band_constants((3,5),interval,terminal_cap=cap)
        expected=ad*3-ay*F(5,6)
        check(cap+' asymmetric scalar band uses worst endpoint',proof['effective_sine_derivative_lower']==expected)
        check(cap+' conditional diameter arithmetic',proof['compatible_sine_diameter_upper']==(interval[1]-interval[0])/expected)
        check(cap+' positive L arithmetic',proof['quartic_L_lower']==F(8,11)*(3-M*F(5,6)))
        check(cap+' fresh scalar replay',k.verify_terminal_band_constants((3,5),interval,proof,terminal_cap=cap))
        boundary=k.terminal_band_constants((3,5),(-3*ratio,3*ratio),terminal_cap=cap)
        check(cap+' exact boundary remains unresolved',boundary['status']=='unresolved' and boundary['compatible_sine_diameter_upper'] is None)
        check(cap+' no center or existence assertion',proof['center_root_required'] is False and proof['root_existence_proved'] is False)
        check(cap+' machine-readable fixed-fiber scope',proof['diameter_is_per_fixed_upstream_fiber'] is True
              and proof['whole_upstream_union_diameter_proved'] is False)
        for field,value in [('compatible_sine_diameter_upper',F(0)),('source_binding_verified',True),('root_existence_proved',1)]:
            bad=deepcopy(proof);bad[field]=value
            check(cap+' rejects corrupted '+field,not k.verify_terminal_band_constants((3,5),interval,bad,terminal_cap=cap))
        check(cap+' caller distance changes invalidate proof',not k.verify_terminal_band_constants((4,5),interval,proof,terminal_cap=cap))
    a,B,m,p,d,Y,q=s.symbols('a B m p d Y q',nonzero=True);g=a/B
    W=Y*(1-m*g)-(p+3*g);L=d-m*(p+(d+3)*g)
    gain=(1-m*q)/(1-m*g);out=gain*(p+3*g)+d*q
    zero('guarded quartic outgoing ratio reconstructed',(W-q*L).subs(Y,out))
    zero('guarded quartic gain relation reconstructed',(gain*L-(d-m*Y)).subs(Y,out))
    zero('guarded quartic positive root factor reconstructed',L-m*W-(d-m*Y)*(1-m*g))
    check('incoming slope denominator has prior-wide positive reserve',1-F(1,3)*F(5,4)==F(7,12)>0)
    # Distinct generic recurrence fixtures; these are not optical normals.
    squares=(rectangle((F(1),F(0))),((-1,1),(0,0)),rectangle((F(-1,2),F(0))))
    proof=k.recurrence_rectangle_gate(squares)
    check('collected repeated square gives strict generic exclusion',proof['status']=='conditional_exclusion'
          and proof['checks'][0]['real_interval']==(F(1,2),F(3,2)))
    square_probes=0
    for t in (F(-1),F(-2,3),F(0),F(3,5),F(1)):
        assert F(1,2)<=t*t+F(1,2)<=F(3,2);square_probes+=1
    check('independent scalar square witnesses lie in enclosure',True)
    check('generic strict rectangle proof replays',k.verify_recurrence_rectangle_gate(squares,proof))
    unit=(F(5,13),F(12,13));seed=(F(2,7),F(-3,11));powers=[];z=seed
    for _ in range(6):powers.append(z);z=multiply(z,unit)
    identity_checks=0
    for sign in (-1,1):
        values=tuple((sign*a,sign*b) for a,b in powers)
        rects=tuple(rectangle(z,F(1,10000)) for z in values)
        cert=k.recurrence_rectangle_gate(rects,pairs=((0,2),(1,4),(0,4)))
        check('different unit character survives sign '+str(sign),cert['status']=='unresolved')
        for i,j in ((0,2),(1,4),(0,4)):
            assert subtract(multiply(values[i+1],values[j]),multiply(values[i],values[j+1]))==(0,0);identity_checks+=1
    check('independent complex multiplication identities',True)
    doubling=tuple(rectangle((F(2**j,7),F(0))) for j in range(4))
    check('nonunit geometric sequence remains unresolved rather than feasible',k.recurrence_rectangle_gate(doubling)['status']=='unresolved')
    late=(rectangle((0,0)),rectangle((0,0)),rectangle((1,0)))
    check('homogeneous short-minor zero-prefix incompleteness explicit',k.recurrence_rectangle_gate(late)['status']=='unresolved')
    check('zero-containing boxes retain amplitude-zero branch',k.recurrence_rectangle_gate((rectangle((0,0),F(2,3)),)*4)['status']=='unresolved')
    check('pair cap never manufactures exclusion',k.recurrence_rectangle_gate(squares,max_pairs=0)['status']=='unresolved')
    for field,value in [('rectangle_provenance_verified',True),('zero_amplitude_retained',1),('checks',())]:
        bad=deepcopy(proof);bad[field]=value
        check('rectangle corruption '+field+' rejected',not k.verify_recurrence_rectangle_gate(squares,bad))
    check('changed caller rectangle invalidates replay',not k.verify_recurrence_rectangle_gate((rectangle((2,0)),)+squares[1:],proof))
    check('repeated pair selections refused',refuses(lambda:k.recurrence_rectangle_gate(squares,pairs=((0,1),(0,1)))))
    check('Boolean pair index refused',refuses(lambda:k.recurrence_rectangle_gate(squares,pairs=((False,1),))))
    check('Boolean budget refused',refuses(lambda:k.recurrence_rectangle_gate(squares,max_pairs=True)))
    check('float rectangle refused',refuses(lambda:k.recurrence_rectangle_gate((rectangle((1.0,0)),)*3)))
    check('negative distance refused',refuses(lambda:k.terminal_band_constants((-1,2),(-1,1))))
    check('unknown terminal cap refused',refuses(lambda:k.terminal_band_constants((1,2),(-1,1),terminal_cap='unknown')))
    # A small source-only graph audit; never duplicate the full200 compilation.
    forbidden=AssertionError('No numerical optical or polynomial evaluation')
    patches=[patch.object(ReducedTransferGraph,name,side_effect=forbidden) for name in
             ('evaluate','witness_from_theta','observation_constraints')]
    patches.append(patch.object(Polynomial,'evaluate',side_effect=forbidden))
    for pch in patches:pch.start()
    try:
        graph=build_reduced_transfer_graph(3);before=(tuple(graph.equalities),tuple(graph.inequalities),tuple(graph.priors))
        cert=k.compile_terminal_recurrence_constraints(graph)
        check('three-symbolic-sample source compilation',cert['status']=='ready' and len(cert['constraints'])==2)
        check('source constraints and priors not changed',before==(tuple(graph.equalities),tuple(graph.inequalities),tuple(graph.priors)))
        check('homogeneous tangent source identity scope retained',cert['representation']=='homogeneous tangent normals; common sine scale cancels'
              and cert['original_native_phase_speed_constraints_required'] and not cert['implicit_inverse_rectangles_verified'])
        check('small graph replay',k.verify_terminal_recurrence_constraints(graph,cert))
        different=deepcopy(graph);different.dt=F(1,21)
        check('wrong original time contract refused',k.compile_terminal_recurrence_constraints(different)['status']=='unresolved')
        different=deepcopy(graph);different.inequalities.append(Constraint('audit_extra',Polynomial.variable(0),'ge'))
        check('source restriction changes fingerprint',not k.verify_terminal_recurrence_constraints(different,cert))
        different=deepcopy(graph);idx=next(i for i,c in enumerate(different.equalities) if c.label=='rotor_norm_2_1')
        old=different.equalities[idx];different.equalities[idx]=Constraint(old.label,old.polynomial+1,'eq')
        check('changed terminal source identity refused',k.compile_terminal_recurrence_constraints(different)['status']=='unresolved')
        check('source cap preserves unresolved no-constraint result',k.compile_terminal_recurrence_constraints(graph,max_pairs=0)['constraints']==())
    finally:
        for pch in reversed(patches):pch.stop()
    paths=(Path(__file__).relative_to(ROOT).as_posix(),
        'paper/TERMINAL_OUTPUT_BAND_INDEPENDENT_AUDIT_V16_2026_09_27.md',
        'risley_lattice/terminal_output_band_v16_2026_09_27.py',
        'paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md',
        'experiments/terminal_output_band_v16_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/terminal_output_band_v16.json',
        'paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md',
        'paper/T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md',
        'risley_lattice/reduced_rotor_ports.py','risley_lattice/output_geometry_bridge_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_sturm_degrees=[p.degree() for p in chain],sturm_endpoint_signs=signs,
        sturm_endpoint_variations=variations,independent_contact_corner_checks=corners,
        independent_square_probes=square_probes,independent_complex_identities=identity_checks,
        old_band='27/19',native18_band='3/2',terminal15_band='1019/597',
        diameter_is_per_fixed_upstream_fiber=True,whole_upstream_union_diameter_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        full18_recovery_proved=False,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/terminal_output_band_independent_audit_v16.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report=dest.relative_to(ROOT).as_posix())))


if __name__=='__main__':main()
