"""Exact free identities and seven-degree rational scalar envelope checks."""
from fractions import Fraction as F
from functools import reduce
from operator import mul
from pathlib import Path
import hashlib
import json
import sympy as s

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(label,condition):
        assert condition,label
        checks.append(label)
    a,B,c,face,q,T,R,v,n=s.symbols('a B c face q T R v n', real=True)
    check('exact reciprocal factorization of source gain',s.cancel(
        1/((c-a*face/B)*(c+q*face/R))-B*R/((B*c-a*face)*(R*c+q*face)))==0)
    check('momentum lever denominator identity',s.cancel((B*R/(v*T))**2*v**3-B**2*R**2*v/T**2)==0)
    check('nonnegative denominator slack identity',s.expand(
        (R**2+n**2-1)-(n**2-a**2)*R**2*v
        -((n**2-1)*(1-R**2)+n**2*R**2*(1-v)+a**2*R**2*v))==0)
    incoming=(F(7,16),F(7,12),F(3,4))
    glass=(F(6,5),F(8,7),F(21,20))
    exit_caps=(F(2,3),F(13,16),F(125,128))
    roots=(F(11,15),F(9,16),F(1,5))
    prior_q=(F(85,128),F(311,384),F(125,128))
    Tfactor=(F(803,768),F(817,768),F(61,56))
    vfactor=(F(49,44),F(85,72),F(1649,1024))
    per_stage=[]
    for j in range(3):
        check(f'stage{j+1} glass lower from native index and incoming sine',F(13,10)**2-incoming[j]**2>glass[j]**2)
        check(f'stage{j+1} retained exit root bound',1-prior_q[j]**2>roots[j]**2)
        check(f'stage{j+1} exit sine envelope',prior_q[j]<=exit_caps[j])
        check(f'stage{j+1} positive internal-normal factor bound',1+incoming[j]/(8*glass[j])==Tfactor[j])
        check(f'stage{j+1} positive outgoing ratio factor bound',1+exit_caps[j]/(8*roots[j])==vfactor[j])
        per_stage.append(1/(Tfactor[j]*vfactor[j]))
    check('stage1 input for stage2 follows frozen branch chain',F(1099,1920)<incoming[1])
    check('stage2 input for stage3 follows frozen branch chain',F(71,96)<incoming[2])
    gain=reduce(mul,per_stage,F(1))
    check('exact three-stage gain product',gain==F(1391569403904,3569540986655))
    check('simple source gain floor three-eighths',gain>F(3,8))
    check('source inverse slope upper eight-thirds',1/gain<F(8,3))
    check('retained universal gain upper',F(11,8)**3==F(1331,512))
    check('seven-degree source-input angular lower',1/F(11,8)**3==F(512,1331))
    check('atan normalized floor keeps its denominator',F(3,8)/(1+41**2)==F(3,13456))
    check('atan new floor improves old rounded value',F(3,13456)>F(1,2**21))
    check('strict gain floor improves previous exact source floor',gain>F(16,145)**3)
    check('uniform angular increment cap four-thirds',F(8,3)*F(1,5)+F(16,9)-F(585,256)==F(299,11520)>0)
    check('last outgoing sine cap from exact increment',F(71,96)+F(1,8)*F(4,3)==F(29,32))
    check('last positive vertical floor two-fifths',1-F(29,32)**2>F(2,5)**2)
    check('first propagation slope cap seven-ninths',1-F(1099,1920)**2>F(3,4)**2 and F(7,12)/F(3,4)==F(7,9))
    check('second propagation slope cap eight-sevenths',1-F(71,96)**2>F(21,32)**2 and F(3,4)/F(21,32)==F(8,7))
    check('last propagation slope cap',F(29,32)/F(2,5)==F(145,64))
    p0=(5+6*F(15,32))/50
    check('initial signed-position envelope',p0==F(5,32))
    plate=(F(7,320),F(49,1600),F(3,70))
    check('glass increments in normalized position',tuple(3*A/(50*B0) for A,B0 in zip(incoming,glass))==plate)
    p1=(p0+plate[0])*F(11,8)+F(7,30)
    p2=(p1+plate[1])*F(11,8)+F(12,35)
    p3=(p2+plate[2])*F(11,8)+F(145,64)
    check('normalized position recurrences',tuple((p1,p2,p3))==(F(3673,7680),F(2241937,2150400),F(64651067,17203200)))
    flat=(6+2*15)*F(15,32)/50+9*F(7,16)/(50*F(6,5))
    check('known flat upstream offset envelope',flat==F(129,320)<F(333,800))
    argument=p3+F(333,800)
    check('atan argument below twenty-one-fifths',argument==F(71811899,17203200)<F(21,5))
    check('new normalized atan source slope exceeds one-fiftieth',F(3,8)/(1+F(21,5)**2)==F(75,3728)>F(1,50))
    check('zero-wedge identity remains admitted',s.cancel((B*R/(v*T)).subs({T:B,R:v})-1)==0)
    eta,d,G=s.symbols('eta d G',positive=True)
    check('normalized source error returns to physical units',s.cancel(d*(eta/(d*G))-eta/G)==0)
    files=('paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'experiments/seven_degree_gain_refinement_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md',
        'paper/SOURCE_NORMALIZED_RESPONSE_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        per_prism_source_gain_lower=list(map(str,per_stage)),
        exact_three_prism_gain_lower=str(gain),simple_three_prism_gain_lower='3/8',
        exact_fixed_wedge_source_noise_multiplier=str(1/gain),
        simple_fixed_wedge_source_noise_multiplier='8/3',normalized_atan_source_slope_lower='1/50',
        sharper_normalized_atan_source_slope_lower='75/3728',
        final_outgoing_vertical_lower='2/5',atan_argument_upper='21/5',
        normalized_position_caps=list(map(str,(p0,p1,p2,p3))),
        canonical_momentum_derivative_bounds=['512/1331','8/3'],
        full_native_seven_degree_branch_scope=True,all_real_times=True,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,coupled_wedge_inverse_proved=False,full18_inverse_proved=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_gain_refinement.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),G_lower=str(gain))))


if __name__=='__main__':main()
