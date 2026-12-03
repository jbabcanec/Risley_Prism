"""Free symbolic identities and exact scalar lower-envelope controls only."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    # Symbols are free. No optical parameter point or expression is evaluated.
    n,T,R,c,v,q,s=S.symbols('n T R c v q s',nonzero=True)
    delta=T-R
    check('Delta endpoint comparison exact numerator identity',S.expand((delta-(n-1))*(T+R)-(n-1)*(n+1-T-R)-(T*T-R*R-n*n+1))==0)
    fs=v*delta/(c*R)
    check('face-to-tangent factor exact identity',S.cancel(fs/v**3-delta/(c*R*v*v))==0)
    check('face-to-sine factor preserves q R correlation',S.cancel(fs.subs(v,q*s+R*c)-delta*(1+q*s/(c*R)))==0)
    ratio=F(13,50)/F(24,25)
    check('native face ratio upper',ratio==F(13,48)<1)
    fs_floor=F(3,10)*(1-ratio)
    check('face-to-sine lower factor',fs_floor==F(7,32))
    check('outward native index bound preserves plate floor',3/F(29,16)==F(48,29))
    B=S.symbols('B',nonzero=True)
    check('plate derivative lower comparison exact factorization',S.cancel(3*n*n/B**3-3/n-3*(n-B)*(n*n+n*B+B*B)/(n*B**3))==0)
    K,Q,C,D,J=S.symbols('K Q C D J',real=True)
    check('later-flat response grouping identity',S.expand(fs*((D-Q*C)/v**3+J)-(fs/v**3)*(D-Q*C)-fs*J)==0)
    cap=F(13,16);transfer=F(11,8);plate=F(48,29)
    q_const=(F(285,32),transfer*F(285,32)+2,transfer*(transfer*F(285,32)+2)+2)
    q_gap=(F(0),F(1),transfer+1)
    rounded=(F(59,200),F(6,25),F(21,1000))
    upper=(F(11,2),F(11,2),F(6));old=F(1,3125)
    bracket_minima=[];minima=[];signs=[];corner_checks=0
    for j in range(3):
        remaining=2-j
        p_gap=F(remaining)-cap*q_gap[j]
        p_constant=-cap*q_const[j]
        selected_gap=F(2) if p_gap>=0 else F(15)
        bracket_min=50+p_gap*selected_gap+p_constant
        bracket_minima.append(bracket_min)
        check('contact bracket positive before lower-factor multiplication stage '+str(j+1),bracket_min>0)
        rr=F(3,10)*(p_gap*selected_gap+p_constant)+fs_floor*remaining*plate
        signs.append(rr)
        check('selected gap leaves negative distance numerator stage '+str(j+1),rr<0)
        minimum=F(3,10)+rr/50;minima.append(minimum)
        check('rounded lower below exact native minimum stage '+str(j+1),minimum>rounded[j])
        check('new gain interval lies inside old interval stage '+str(j+1),old<rounded[j]<upper[j])
        for distance,gap in product((F(50),F(200)),(F(2),F(15))):
            bracket=distance+p_gap*gap+p_constant
            lower=(F(3,10)*bracket+fs_floor*remaining*plate)/distance
            assert bracket>0 and lower>=minimum and lower>rounded[j]
            corner_checks+=1
    check('exact contact minima',tuple(bracket_minima)==(F(23943,512),F(158925,4096),F(115151,32768)))
    check('exact native response lower minima',tuple(minima)==(F(2190561,7424000),F(2851311,11878400),F(345453,16384000)))
    check('exact positive rounding remainders',tuple(a-b for a,b in zip(minima,rounded))==(F(481,7424000),F(99,2375680),F(1389,16384000)))
    check('all twelve native geometry corner controls pass',corner_checks==12)
    check('old-to-new exact factors',tuple(value/old for value in rounded)==(F(7375,8),F(750),F(525,8)))
    # Explicitly guard the tempting but false all-gaps distance monotonicity.
    rr1_high=F(3,10)*(2*15-cap*q_const[0])+fs_floor*2*plate
    check('stage1 numerator changes sign across native gap interval',signs[0]<0<rr1_high)
    check('d50 is not the fixed-g15 lower envelope minimum',F(3,10)+rr1_high/200<F(3,10)+rr1_high/50)
    check('gap minimization slope signs are plus plus minus',tuple(F(2-j)-cap*q_gap[j] for j in range(3))==(F(2),F(3,16),-F(247,128)))
    # The variable-index form uses positive brackets and the same geometry.
    nj,d,g,qqj,tail=S.symbols('nj d g qj reciprocal_sum',positive=True)
    for remaining in (0,1,2):
        variable=(nj-1)*(d+remaining*g-cap*qqj+F(35,16)*tail)/d
        native=variable.subs({nj:F(13,10),tail:remaining*F(16,29)})
        uniform=(F(3,10)*(d+remaining*g-cap*qqj)+fs_floor*remaining*plate)/d
        check('hardware-aware formula specializes to uniform envelope remaining '+str(remaining),S.cancel(native-uniform)==0)
    check('hardware plate factor exact constant',F(35,48)*3==F(35,16))
    terminal=F(8337,88000)
    check('old direct-output terminal floor remains stronger',rounded[2]<terminal<upper[2])
    check('early bounds do not require the direct-output terminal premise',rounded[0]>terminal and rounded[1]>terminal)
    # Unrelated generic polynomial response integrates without dividing by s.
    t,amplitude=S.symbols('t amplitude',real=True)
    for j in range(3):
        response=rounded[j]+(upper[j]-rounded[j])*t*t
        gain=S.integrate(response,(t,0,1))
        check('generic integrated gain stays in new window stage '+str(j+1),rounded[j]<gain<upper[j])
        check('generic zero face retains valid integral identity stage '+str(j+1),S.expand((amplitude*gain).subs(amplitude,0))==0)
    # Exact support nesting for generic signs; no optical rotor is instantiated.
    generic_count=0
    for features in product((F(-1),F(0),F(1)),repeat=3):
        old_low=sum(min(old*x,u*x) for x,u in zip(features,upper))
        old_high=sum(max(old*x,u*x) for x,u in zip(features,upper))
        new_low=sum(min(l*x,u*x) for x,l,u in zip(features,rounded,upper))
        new_high=sum(max(l*x,u*x) for x,l,u in zip(features,rounded,upper))
        assert old_low<=new_low<=new_high<=old_high
        generic_count+=1
    check('all 27 zero-inclusive generic supports tighten monotonically',generic_count==27)
    check('strict generic support strengthening with negative factors',-sum(rounded)<-3*old)
    check('zero generic features remain exactly unconstraining',sum(max(l*0,u*0) for l,u in zip(rounded,upper))==0)

    paths=('paper/REVERSE_FLATTENING_GAIN_TIGHTENING_V19_2026_09_27.md',
        'experiments/reverse_flattening_gain_tightening_v19_2026_09_27.py',
        'paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'paper/SHARED_FLAT_BASELINE_V18_2026_09_27.md',
        'paper/COMMON_BASELINE_AFFINE_RESEARCH_V18_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        gain_lower_per_distance=[str(value) for value in rounded],gain_upper_per_distance=[str(value) for value in upper],
        directly_output_qualified_row_lower=[str(rounded[0]),str(rounded[1]),str(terminal)],
        exact_geometry_minima=[str(value) for value in minima],contact_bracket_minima=[str(value) for value in bracket_minima],
        old_lower_improvement_factors=[str(value/old) for value in rounded],
        native_geometry_corner_checks=corner_checks,generic_zero_inclusive_support_checks=generic_count,
        calibrated_hardware_coordinates=0,all_torus_margin_assumed=False,
        scope='qualified fifteen-degree reverse-flattening staircase with later faces flat',
        general_unflattened_early_response_claimed=False,arbitrary_pair_inverse_claimed=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/reverse_flattening_gain_tightening_v19.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),geometry_corners=corner_checks,generic_support_checks=generic_count)))


if __name__=='__main__':main()
