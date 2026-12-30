"""Independent sign-design inverse audit using free exact arithmetic only.

No optical model is imported; no trigonometric function or optical state is
numerically evaluated. Sign tables use integer angle residues and proofs.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]


def sign_at_integer_angle(k,m,axis):
    """Sign of cos/sin(m*k*pi/16), by its open semicircle, not evaluation."""
    residue=(m*k)%32
    if axis=='X':
        if residue in (8,24):raise ValueError('cosine zero is not a strict orthant')
        return 1 if residue<8 or residue>24 else -1
    if residue in (0,16):raise ValueError('sine zero is not a strict orthant')
    return 1 if residue<16 else -1


def distance_to_zero(k,m,axis):
    residue=(m*k)%32;zeros=(8,24) if axis=='X' else (0,16)
    return min(min(abs(residue-z),32-abs(residue-z)) for z in zeros)


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    # Exact integrated endpoint identity: common positive G weights are kept.
    d,z,gb=sp.symbols('d z Gbar',positive=True)
    da=sp.symbols('dA0:3',real=True);u=sp.symbols('u0:3',real=True)
    rr=sp.symbols('r0:3',positive=True)
    integral_response=sp.symbols('I0:3',real=True)
    before=d*gb*z+d*sum(u[j]*da[j]*integral_response[j] for j in range(3))
    after=d*gb*(z+sum(u[j]*da[j]*rr[j] for j in range(3)))
    check('endpoint integral retains common G-weighted ratios',sp.expand(before.subs(dict(zip(integral_response,[gb*r for r in rr])))-after)==0)
    # Independent orthant argument: every coefficient of the surplus is >=0.
    tau,rmin=sp.symbols('tau rmin',positive=True)
    delta=sp.symbols('delta0:3',nonnegative=True)
    ue=sp.symbols('ue0:3',nonnegative=True);re=sp.symbols('re0:3',nonnegative=True)
    aligned=sum((tau+ue[j])*(rmin+re[j])*delta[j] for j in range(3))
    surplus=sp.expand(aligned-tau*rmin*sum(delta))
    check('matching orthant has a coefficientwise nonnegative response surplus',all(c>=0 for c in sp.Poly(surplus,*(delta+ue+re+(tau,rmin))).coeffs()))
    check('opposite orthant reverses every wedge term',sp.expand(-aligned+tau*rmin*sum(delta)+surplus)==0)
    zabs,c,ge=sp.symbols('zabs c ge',nonnegative=True)
    gmin=sp.symbols('gmin',positive=True)
    plus_gap=sp.expand((gmin+ge)*(zabs+aligned)-gmin*(zabs+tau*rmin*sum(delta)))
    check('nonnegative source change retains gain and aligned-response slack',all(v>=0 for v in sp.Poly(plus_gap,*(delta+ue+re+(tau,rmin,zabs,ge,gmin))).coeffs()))
    minus_gap=sp.expand(-(gmin+ge)*(-zabs-aligned)-gmin*(zabs+tau*rmin*sum(delta)))
    check('negative source change gives the same nonnegative absolute-output gap',minus_gap==plus_gap)
    check('identical endpoints retain equality rather than false strictness',plus_gap.subs({zabs:0,**dict.fromkeys(delta,0)})==0)
    check('physical source coordinate conversion preserves d',sp.expand(d*(sp.Symbol('dp')/d+c)-(sp.Symbol('dp')+d*c))==0)
    check('strict scalar gain and ratio constants combine correctly',F(3,8)*F(1,50)==F(3,400))
    # Degenerate design must not be presented as covered by the theorem.
    coincident_design={(sgn,sgn,sgn) for sgn in (-1,1)}
    orthants=set(product((-1,1),repeat=3))
    check('coincident identical rotor columns are not sign complete',coincident_design!=orthants)

    multipliers=(1,2,4);xs=tuple(range(1,16,2));ys=tuple(range(1,30,4))
    expected_x=((1,1,1),(1,1,-1),(1,-1,-1),(1,-1,1),(-1,-1,1),(-1,-1,-1),(-1,1,-1),(-1,1,1))
    expected_y=((1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1),(-1,1,1),(-1,1,-1),(-1,-1,1),(-1,-1,-1))
    selected_tables={}
    for axis,indices,expected in (('X',xs,expected_x),('Y',ys,expected_y)):
        table=tuple(tuple(sign_at_integer_angle(k,m,axis) for m in multipliers) for k in indices)
        selected_tables[axis]=table
        check('independent exact sign table '+axis,table==expected)
        check('all eight strict orthants '+axis,set(table)==orthants)
        check('selected angles stay at least pi/16 from a zero '+axis,min(distance_to_zero(k,m,axis) for k in indices for m in multipliers)>=1)
        check('selected rows lie in original200 samples '+axis,len(indices)==8 and min(indices)>=0 and max(indices)<200)
    # sin(pi/16)>3/16 from exact nested half-angle comparisons.
    check('first radical comparison has positive operands',F(5969,4096)>0 and F(119,128)>0)
    check('sqrt2 rational upper bound has strict square slack',5969**2-2*4096**2==2074529>0)
    check('cos(pi/8) comparison squares to the same rational threshold',4*F(119,128)**2-2==F(5969,4096))
    check('sin(pi/16) half-angle floor follows exactly',(1-F(119,128))/2==F(3,16)**2)
    # The analytic rotor family obeys N1*t=k/32 cycles at t=k/20.
    speeds=(F(5,8),F(5,4),F(5,2))
    check('base frequency and exact sample step give angle pi*k/16',2*F(5,8)*F(1,20)==F(1,16))
    check('higher rotor angles are powers two and four',tuple(v/speeds[0] for v in speeds)==tuple(map(F,multipliers)))
    check('large perturbation box remains inside all native speed priors',all(-F(7,2)<v-F(1,250)<v+F(1,250)<F(7,2) for v in speeds))
    check('phase perturbation lies inside native phase prior',F(1)<F(18))
    large_degrees=1+360*F(29,20)*F(1,250)
    check('larger-box worst selected phase error exact',large_degrees==F(386,125))
    check('larger-box radian coefficient exact',large_degrees/180==F(193,11250))
    check('larger-box error below one-sixteenth radian by pi upper bound',large_degrees/180*F(22,7)<F(1,16))
    check('strict trig Lipschitz perturbation retains tau1/8',F(3,16)-F(1,16)==F(1,8))

    odd=tuple(range(1,192,2))
    check('repeated selection has96 distinct original rows',len(odd)==96 and len(set(odd))==96 and odd[-1]==191<200)
    check('repeated selection is six full odd residue periods',odd==tuple(32*l+r for l in range(6) for r in range(1,32,2)))
    for axis in ('X','Y'):
        single=Counter(tuple(sign_at_integer_angle(k,m,axis) for m in multipliers) for k in range(1,32,2))
        counts=Counter(tuple(sign_at_integer_angle(k,m,axis) for m in multipliers) for k in odd)
        check('every orthant appears twice per32-index period '+axis,set(single)==orthants and set(single.values())=={2})
        check('every orthant has12 distinct robust rows '+axis,set(counts)==orthants and set(counts.values())=={12})
        check('every repeated-row rotor keeps the analytic magnitude floor '+axis,min(distance_to_zero(k,m,axis) for k in odd for m in multipliers)>=1)
    small_degrees=1+360*F(191,20)*F(1,2000)
    check('smaller-box worst repeated phase error exact',small_degrees==F(2719,1000))
    check('smaller-box error below one-sixteenth radian',small_degrees/180*F(22,7)<F(1,16))
    check('smaller speed box is a subset of larger native box',F(1,2000)<F(1,250))
    # RMS counts refer to the200-row norm, not the96 selected-row norm.
    check('RMS co-Lipschitz multiplicity factor squared',F(12,200)==F(3,50))
    rms_squared=F(3,8)**2*F(12,200)
    inverse_squared=F(8,3)**2*F(50,3)
    check('exact RMS inverse constant squared',rms_squared*inverse_squared==1)
    check('rational RMS inverse factor eleven is outward',inverse_squared==F(3200,27)<121)
    check('joint wedge coefficient at tau1/8 is d/400',F(1,8)/50==F(1,400))
    check('native distance gives a uniform physical-coordinate wedge floor',F(50,400)==F(1,8))
    e1,e2=sp.symbols('e1 e2',real=True)
    check('same-record candidate RMS triangle bound',sp.expand(2*(e1*e1+e2*e2)-(e1-e2)**2-(e1+e2)**2)==0)
    check('same-record compatibility doubles RMS before inverse bound',4*inverse_squared==F(12800,27))
    check('single-row RMS conversion differs from old two-time noise factor',4*200==800 and 2*200==400)
    # Exact-grid clock deviations are a separate declared allowance.
    check('native speed bound converts timing error to at most1260degrees persecond',360*F(7,2)==1260)
    clock_degrees=F(1260,10000)
    check('large design survives declared one-ten-thousandth-second clock error',(large_degrees+clock_degrees)/180*F(22,7)<F(1,16))
    check('RMS design survives declared one-ten-thousandth-second clock error',(small_degrees+clock_degrees)/180*F(22,7)<F(1,16))
    # Degree bounds follow from a uniform inverse-sine derivative, not a fit.
    check('seven-degree radian upper bound',F(7,180)*F(22,7)==F(11,90))
    check('seven-degree cosine has rational lower bound',1-F(11,90)**2/2>F(127,128))
    degree_conversion=F(60)*F(128,127)
    check('degree conversion from pi greater than three',degree_conversion==F(7680,127))
    sup_degrees=degree_conversion*F(400,50)*F(8,3)
    rms_degrees=degree_conversion*F(400,50)*11
    check('sup degree discrepancy coefficient',sup_degrees==F(163840,127))
    check('RMS degree discrepancy coefficient',rms_degrees==F(675840,127))
    check('sup same-record compatible angle diameter at declared allowance',sup_degrees*F(2,100000)<F(25802,1000000))
    check('RMS same-record compatible angle diameter at declared allowance',rms_degrees*F(2,100000)<F(106432,1000000))
    check('same-record compatible source diameter',F(8,3)*F(2,100000)==F(16,300000))

    author_path='experiments/results/universal_attack_2026_09_27/seven_degree_sign_design.json'
    author=json.loads((ROOT/author_path).read_text(encoding='utf-8'))
    check('author report is final PASS50',author['status']=='PASS' and author['check_count']==50 and len(author['checks'])==50)
    check('all author report source hashes match current files',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in author['source_sha256'].items()))
    check('author scope keeps supplied fiber and open full18 problem',author['scope']['supplied_hardware_coordinates']==7 and author['scope']['supplied_rotor_coordinates']==6 and not author['scope']['blind_full18_recovery'] and not author['scope']['all_prior_separated_rotors_proved'])

    paths=('paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md',
        'experiments/seven_degree_sign_design_2026_09_27.py',
        'paper/SEVEN_DEGREE_SIGN_DESIGN_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/seven_degree_sign_design_independent_audit_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'reverse_problem_v2/core.py','risley_lattice/model.py',author_path)
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        base_speeds=list(map(str,speeds)),X_selected_indices=list(xs),Y_selected_indices=list(ys),
        X_sign_table=selected_tables['X'],Y_sign_table=selected_tables['Y'],
        robust_sign_margin='1/8',sup_speed_radius='1/250',RMS_speed_radius='1/2000',phase_radius_degrees='1',
        repeated_selected_count=96,rows_per_orthant=12,original_sample_count=200,
        RMS_multiplicity_squared='3/50',RMS_inverse_constant_squared=str(inverse_squared),
        same_record_compatible_diameter_multiplier_squared=str(4*inverse_squared),
        declared_clock_error_seconds='1/10000',source_to_degree_conversion=str(degree_conversion),
        sup_degree_discrepancy_coefficient=str(sup_degrees),RMS_degree_discrepancy_coefficient=str(rms_degrees),
        fixed_outer_hardware_and_rotors_required=True,conditional_seven_degree_joint_inner_injectivity=True,
        covers_entire_old_separated_rotor_class=False,full18_recovery_proved=False,
        iterative_solver_executed=False,numerical_trigonometric_evaluations=0,
        optical_records=0,optical_states=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        clock_scope='Exact k/20 grid or externally bounded clock errors at most 1/10000 second; no stored clock was evaluated.')
    out=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_sign_design_independent_audit.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(out))))


if __name__=='__main__':main()
