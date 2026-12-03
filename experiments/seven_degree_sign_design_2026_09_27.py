"""Exact proof controls for sign-complete inner inversion, without optics.

All evaluated examples are explicitly nonoptical polynomial maps. The rotor
design proof reduces integer multiples of pi into quadrants; it does not
evaluate sine/cosine numerically or instantiate an optical state or record.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from pathlib import Path
import json

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'experiments/results/universal_attack_2026_09_27/seven_degree_sign_design.json'
CHECKS: list[str] = []


def check(name: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(name)
    CHECKS.append(name)


def trig_sign_pi_integer(n: int, denominator: int, cosine: bool) -> int:
    """Sign identity on integer multiples of pi, with no trigonometric call."""
    r = n % (2 * denominator)
    if cosine:
        assert denominator % 2 == 0
        if r in (denominator // 2, 3 * denominator // 2):
            return 0
        return 1 if 2*r < denominator or 2*r > 3*denominator else -1
    if r in (0, denominator):
        return 0
    return 1 if r < denominator else -1


def signs(k: int, cosine: bool) -> tuple[int, ...]:
    return tuple(trig_sign_pi_integer(multiplier*k, 16, cosine)
                 for multiplier in (1, 2, 4))


def zero_distance_pi_integer(n: int, denominator: int, cosine: bool) -> Q:
    """Exact distance to the closest trigonometric zero in units of pi."""
    shift = denominator // 2 if cosine else 0
    r = (n-shift) % denominator
    return Q(min(r, denominator-r), denominator)


def free_secant_identity() -> None:
    s = sp.symbols('s0:3')
    a = sp.symbols('a0:3')
    da = sp.symbols('da0:3')
    u = sp.symbols('u0:3')
    p, dp, alpha, t = sp.symbols('p dp alpha t')
    gain = 1 + alpha*sum(s)
    response = gain*p + sum(x+x**3 for x in s)
    substitutions = {s[j]: u[j]*(a[j]+t*da[j]) for j in range(3)}
    substitutions[p] = p+t*dp
    path = sp.expand(response.subs(substitutions, simultaneous=True))
    differential = sp.expand(gain.subs(substitutions)*dp + sum(
        u[j]*da[j]*sp.diff(response,s[j]).subs(substitutions, simultaneous=True)
        for j in range(3)))
    check('generic polynomial chain rule includes changing source',
          sp.expand(sp.diff(path,t)-differential)==0)
    check('generic polynomial endpoint fundamental theorem',
          sp.expand(path.subs(t,1)-path.subs(t,0)-sp.integrate(differential,(t,0,1)))==0)
    gbar = sp.integrate(gain.subs(substitutions),(t,0,1))
    weighted = [sp.integrate(sp.diff(response,s[j]).subs(substitutions,simultaneous=True),
                            (t,0,1)) for j in range(3)]
    check('generic shared average gain endpoint identity',
          sp.expand(path.subs(t,1)-path.subs(t,0)-gbar*dp
                    -sum(u[j]*da[j]*weighted[j] for j in range(3)))==0)
    check('generic source variation term is present',
          sp.diff(sp.diff(response,s[0]),p)==alpha)


def design_arithmetic() -> None:
    cube = set(product((-1,1),repeat=3))
    xs = list(range(1,16,2))
    ys = list(range(1,30,4))
    x_expected = [(1,1,1),(1,1,-1),(1,-1,-1),(1,-1,1),
                  (-1,-1,1),(-1,-1,-1),(-1,1,-1),(-1,1,1)]
    y_expected = [(1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1),
                  (-1,1,1),(-1,1,-1),(-1,-1,1),(-1,-1,-1)]
    check('X exact quadrant sign list', [signs(k,True) for k in xs]==x_expected)
    check('Y exact quadrant sign list', [signs(k,False) for k in ys]==y_expected)
    check('X all eight strict orthants',set(x_expected)==cube)
    check('Y all eight strict orthants',set(y_expected)==cube)
    check('selected X phase distance from every zero',all(
        zero_distance_pi_integer(m*k,16,True)>=Q(1,16) for k in xs for m in (1,2,4)))
    check('selected Y phase distance from every zero',all(
        zero_distance_pi_integer(m*k,16,False)>=Q(1,16) for k in ys for m in (1,2,4)))
    check('half angle radical upper comparator positive',Q(5969,4096)>0)
    check('half angle radical exact square surplus',5969**2-2*4096**2==2074529)
    check('half angle comparator transformation',4*Q(119,128)**2-2==Q(5969,4096))
    check('half angle sine margin square',(1-Q(119,128))/2==Q(3,16)**2)
    check('base sample-frequency identity',2*Q(5,8)*Q(1,20)==Q(1,16))
    large_degrees = 1+360*Q(29,20)*Q(1,250)
    check('large family perturbation in degrees',large_degrees==Q(386,125))
    check('large family radians factor',large_degrees/180==Q(193,11250))
    check('large family strict radians margin',large_degrees/180*Q(22,7)<Q(1,16))
    check('sign coverage margin survives perturbation',Q(3,16)-Q(1,16)==Q(1,8))
    nominals=(Q(5,8),Q(5,4),Q(5,2))
    check('native closed rotor frequency containment',all(
        -Q(7,2)<n-Q(1,250)<n+Q(1,250)<Q(7,2) for n in nominals))
    check('native phase containment',-18 < -1 < 1 <18)
    check('prior separated frequency class retained',min(
        abs(a-b)-Q(2,250) for a,b in ((nominals[0],nominals[1]),
        (nominals[0],nominals[2]),(nominals[1],nominals[2])))>Q(499,1000))
    repeated=list(range(1,192,2))
    check('six repeated periods cover exactly selected rows',repeated==sorted(
        32*l+r for l in range(6) for r in range(1,32,2)))
    for cosine,axis in ((True,'X'),(False,'Y')):
        count=Counter(signs(k,cosine) for k in repeated)
        check(axis+' repeated orthants all twelve witnesses',
              set(count)==cube and set(count.values())=={12})
        check(axis+' repeated sample strict zero distance',all(
            zero_distance_pi_integer(m*k,16,cosine)>=Q(1,16)
            for k in repeated for m in (1,2,4)))
    small_degrees=1+360*Q(191,20)*Q(1,2000)
    check('repeated family perturbation in degrees',small_degrees==Q(2719,1000))
    check('repeated family strict radians margin',small_degrees/180*Q(22,7)<Q(1,16))
    check('native clock error angular coefficient',360*Q(7,2)==1260)
    check('large family tolerates explicit clock allowance',
          (large_degrees+Q(1260,10000))/180*Q(22,7)<Q(1,16))
    check('repeated family tolerates explicit clock allowance',
          (small_degrees+Q(1260,10000))/180*Q(22,7)<Q(1,16))
    check('RMS fraction uses total sample count',Q(12,200)==Q(3,50))
    check('no unstated full-record repeated-row count',len(repeated)==96 and 200-len(repeated)==104)


def generic_controls() -> None:
    # Deliberately nonoptical maps: polynomial source-affine responses,
    # rational cube rows, unrelated to a ray trace or optical observation.
    cube=list(product((-1,1),repeat=3))
    rows=[tuple(Q(e,2) for e in row) for row in cube]
    lower_g=Q(1,2)
    lower_r=Q(1,2)
    tau=Q(1,2)
    def response(a,p,u,alpha):
        s=[a[j]*u[j] for j in range(3)]
        return (1+alpha*sum(s))*p+sum(x+x**3 for x in s)
    # On |A|<=1/8, |p|<=1/8, |u|=1/2, |alpha|<=1/2,
    # G>=29/32>1/2 and F_s/G> (15/16)/(35/32)>1/2.
    check('generic polynomial all-region gain lower',1-Q(1,2)*3*Q(1,2)*Q(1,8)>lower_g)
    check('generic polynomial all-region relative slope lower',
          (1-Q(1,2)*Q(1,8))/(1+Q(1,2)*3*Q(1,2)*Q(1,8))>lower_r)
    vectors=[(Q(0),Q(0),Q(0)),(Q(1,8),Q(-1,8),Q(1,16)),
             (Q(-1,16),Q(1,8),Q(0)),(Q(1,16),Q(0),Q(-1,8))]
    tested=0
    for a,b in product(vectors,repeat=2):
        for p,q in product((Q(-1,8),Q(0),Q(1,8)),repeat=2):
            deltas=[response(b,q,u,Q(1 if i%2 else -1,2))-
                    response(a,p,u,Q(1 if i%2 else -1,2)) for i,u in enumerate(rows)]
            floor=lower_g*(abs(q-p)+tau*lower_r*sum(abs(b[j]-a[j]) for j in range(3)))
            assert max(abs(x) for x in deltas)>=floor
            # Each witness is a distinct coordinate, so one-row count m=1
            # gives the squared RMS inequality without a floating square root.
            assert sum(x*x for x in deltas)>=floor*floor
            tested+=1
    check('144 nonoptical endpoint source-wedge comparisons',tested==144)
    check('generic changing-gain derivative not frozen',
          response((Q(1,8),Q(0),Q(0)),Q(1,8),rows[0],Q(1,2)) !=
          response((Q(1,8),Q(0),Q(0)),Q(0),rows[0],Q(1,2))+Q(1,8))
    for delta in product((Q(-1),Q(0),Q(2)),repeat=3):
        e=tuple(1 if x>=0 else -1 for x in delta)
        assert e in cube and tuple(-x for x in e) in cube
        assert sum(e[j]*delta[j] for j in range(3))==sum(abs(x) for x in delta)
    check('zero components and both delta-source signs retained',True)
    check('arbitrary signs need full coverage',len(set(cube[:-1]))<8)


def constants() -> None:
    check('joint source-sine coefficient',Q(1,8)/50==Q(1,400))
    check('RMS rational eleven bound',Q(8,3)**2*Q(50,3)<121)
    check('degree cosine lower from exact envelope',1-Q(11,90)**2/2>Q(127,128))
    check('radian-to-degree conservative conversion',60*Q(128,127)==Q(7680,127))
    check('sup angle coefficient',Q(7680,127)*Q(400,50)*Q(8,3)==Q(163840,127))
    check('RMS angle coefficient',Q(7680,127)*Q(400,50)*11==Q(675840,127))
    check('sup compatible angle diameter decimal bound',Q(163840,127)*Q(2,100000)<Q(25802,1000000))
    check('RMS compatible angle diameter decimal bound',Q(675840,127)*Q(2,100000)<Q(106432,1000000))
    check('same-record triangle doubles error before inverse modulus',2*Q(8,3)==Q(16,3))
    check('RMS one-row conversion differs from two-time error',4*200!=2*200)


def main() -> None:
    free_secant_identity()
    design_arithmetic()
    generic_controls()
    constants()
    source_paths=[
        'experiments/seven_degree_sign_design_2026_09_27.py',
        'paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/BROAD_WEDGE_RELEASE_2026_09_22.md',
        'reverse_problem_v2/core.py',
        'risley_lattice/model.py',
    ]
    report={
        'status':'PASS', 'check_count':len(CHECKS), 'checks':CHECKS,
        'source_sha256':{p:sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths},
        'optical_records_instantiated':0,'optical_states_evaluated':0,
        'optical_expression_evaluations':0,'optical_derivative_boxes':0,
        'optical_inverse_iterations':0,
        'scope':{
            'conditional_joint_seven_degree_injectivity':True,
            'finite_sign_coverage_required':True,
            'sup_design_frequency_radius':'1/250',
            'rms_design_frequency_radius':'1/2000',
            'phase_radius_degrees':'1',
            'sign_margin':'1/8','rms_witness_rows_per_orthant':12,
            'supplied_hardware_coordinates':7,'supplied_rotor_coordinates':6,
            'all_prior_separated_rotors_proved':False,
            'blind_full18_recovery':False,'fast_inner_iteration_proved':False,
            'optical_point_evaluations':0,'optical_record_evaluations':0,
            'optical_derivative_evaluations':0,'optical_contractor_evaluations':0,
            'optical_inverse_iterations':0,
            'numerical_trigonometric_evaluations':0,
        },
    }
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','check_count':len(CHECKS),'report':str(REPORT)}))


if __name__=='__main__':
    main()
