"""Pure algebra/constant checks for gain and Holder proposals; no optics."""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import hashlib
import json
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,result):
        assert result,name
        checks.append(name)
    Q,B,V,C,D,E,t,u,x=S.symbols('Q B V C D E t u x',real=True)
    target=Q*(B*E-t*D)+V*C*(Q*u+V*t)
    er=E-Q*t+V*u;dr=D-Q*B+V*x;cr=C-B+t;tr=Q*(u-x)-V*C
    check('gain numerator has exact source-ideal identity',S.expand(
        target-(Q*B*er-Q*t*dr-V*t*tr+Q*V*u*cr))==0)
    y,z=S.symbols('y z',real=True)
    p=32*y**3-32*y**2+3*y+3
    coefficients=[]
    for a,b in ((F(0),F(1,2)),(F(1,2),F(3,4)),(F(3,4),F(1))):
        power=S.Poly(S.expand(p.subs(y,a+(b-a)*z)),z)
        bern=tuple(sum(power.nth(k)*S.Rational(comb(i,k),comb(3,k)) for k in range(i+1))
                   for i in range(4))
        coefficients.append((str(a),str(b),tuple(map(str,bern))))
        check('gain Bernstein nonnegativity '+str((a,b)),all(v>=0 for v in bern))
    check('gain square bound strictly below nine sixty-fourths',F(25,184)<F(9,64))
    check('all-prism product bound',F(11,8)**3==F(1331,512))

    check('exact-grid rotor change cap',F(5+2*199,3)<135)
    check('normalized face cosine cap',45+F(211,600)<46)
    check('normalized face sine cap',135+F(1,9)<136)
    check('first exit square-root derivative cap',F(1000,213)<5)
    q1=F(2)+320;r1=5*q1
    check('first horizontal direction modulus',q1+r1/3+182<1200)
    check('first vertical direction modulus',q1/3+r1+182<2200)
    q2=2*1200+320
    check('second root Holder cap',2*q2<74**2)
    check('second horizontal direction modulus',q2+F(74,3)+182<3000)
    check('second vertical direction modulus',F(q2,3)+74+182<1200)
    q3=2*3000+320
    check('third root Holder cap',2*q3<113**2)
    check('third horizontal direction modulus',q3+F(113,3)+182<6600)
    check('third vertical direction modulus',F(q3,3)+113+182<2500)
    minimum_den=F(27,10000)*F(83,100)
    check('uniform transfer denominator',minimum_den==F(2241,1000000))
    anum=7*2500+6600+9*3000+824
    check('clipped transfer gain modulus',anum/minimum_den<24000000)
    check('clipped glass offset modulus',F(5,4)*24000000+2*(5*3000+5)<32000000)
    check('clipped slope modulus',(6600+F(10000,27)*2500)/F(27,10000)<350000000)
    check('composed K modulus',3*2**2*24000000<300000000)
    check('composed H modulus',(4+2+1)*32000000+(2*2+1)*F(12,5)*24000000<520000000)
    check('composed J modulus',(4+2)*350000000+
          (4*F(17,10)+F(166,15))*24000000<2600000000)
    output_modulus=8*300000000+F(11,2)*7+3*520000000+15*2600000000+F(434,15)+200*350000000+F(10000,27)
    check('full output Holder constant',output_modulus<120000000000)
    paths=('experiments/composed_optical_modulus_algebra_2026_09_27.py',
           'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
           'paper/COMPOSED_OPTICAL_PROGRESS_RECOMMENDATION_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        gain_bernstein_coefficients=coefficients,gain_squared_slack=str(F(9,64)-F(25,184)),
        holder_exponent='1/4',output_holder_constant=120000000000,
        actual_optical_map_evaluated=False,clipped_extension_evaluated=False,
        optical_observations_instantiated=0,optical_states_evaluated=0,
        mathematical_derivation_not_a_software_enclosure_implementation=True,
        inverse_separation_or_uniqueness_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/constructive_turbo_2026_09_27/composed_optical_modulus_algebra.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'pure algebra/constant checks; no optical evaluations')


if __name__=='__main__':
    main()
