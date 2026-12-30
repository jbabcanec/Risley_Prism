"""Exact scalar/sign audit of the stronger separator; no optical values."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    c=F(237,250);umin=c*F(18,19);source=F(3585725,4032)
    anew=51+48*c/25;coefficient=F(4063517,4032)+18/umin+48*c/25
    check('retained horizontal lower bound',umin==F(2133,2375))
    glass_slack=F(25,16)**2-(F(1801,1000)**2-umin**2)
    check('glass cap still valid at larger cutoff',glass_slack==F(1270233,288800000) and glass_slack>0)
    check('outgoing minus glass slope sign premise',umin-F(25,48)>0)
    check('final slope lower bound positive',F(9,10)-F(5,2)*c*F(1,19)>0)
    check('incoming slope lower bound positive',3-F(9,19)/umin>0)
    check('new intercept exact',anew==F(165063,3125))
    check('new coefficient exact',coefficient==F(1024942546639,995400000))
    e,U=S.symbols('e U',positive=True)
    check('second slope secant remainder identity',S.simplify(
        U/(U/3+e)-(3-9*e/U)-27*e**2/(U*(U+3*e)))==0)
    m,C,B,t,u,x=S.symbols('m C B t u x',real=True)
    check('third air minus glass slope numerator identity',S.expand(
        (B*u-x*t-C*(x+m*B)).subs({u:x+m*C,B:t+C}))==0)
    check('gain comparison identity',S.simplify(
        (1-m*u)/(1-m*x)-1-m*(x-u)/(1-m*x))==0)
    for endpoint in (F(0),F(1,19)):
        difference=150-anew+(coefficient-F(450)/umin-source)*endpoint
        check('positive-face branch dominates at '+str(endpoint),difference>0)
    slack=coefficient/19-anew
    check('large-root branch automatic',slack==F(25975988623,18912600000) and slack>0)
    second=F(200,211)*(anew-50)/coefficient
    third=F(200,211)*100/(300+4*F(192535,512))
    check('second-root margin at fifty exact',second==F(561437452800,216262877340829))
    check('second-root margin improves September17 bound',second>F(3,3250))
    check('terminal margin improves September17 bound',third>F(1,25))
    check('threshold extends above fifty',anew>50 and anew<53)
    paths=('paper/OUTPUT_MARGIN_REFINEMENT_INDEPENDENT_AUDIT_2026_09_27.md',
           'experiments/output_margin_refinement_independent_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        intercept=str(anew),coefficient=str(coefficient),cutoff='1/19',
        normalized_second_root_at_fifty=str(second),normalized_third_root_at_fifty=str(third),
        optical_states_evaluated=0,optical_observations_instantiated=0,optical_forward_calls=0,
        actual_graph_contracted=False,source_binding_code_audited=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/constructive_turbo_2026_09_27/output_margin_refinement_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'exact scalar/sign checks; no optical values')


if __name__=='__main__':
    main()
