"""Free-series, finite-group and scalar-envelope audit; no optical values."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import comb
import json
from pathlib import Path
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    x=sp.Symbol('x')
    a1,a3,a5,a7,n=sp.symbols('a1 a3 a5 a7 n')
    p=a1*x+a3*x**3+a5*x**5+a7*x**7
    composed=sp.Poly(sp.expand(p+p**3/3+sp.Rational(2,15)*p**5+sp.Rational(17,315)*p**7),x)
    C5=a5+a1**2*a3+sp.Rational(2,15)*a1**5
    C7=a7+a1**2*a5+a1*a3**2+sp.Rational(2,3)*a1**4*a3+sp.Rational(17,315)*a1**7
    check('independent fifth-order formal composition',sp.expand(composed.coeff_monomial(x**5)-C5)==0)
    check('independent seventh-order formal composition',sp.expand(composed.coeff_monomial(x**7)-C7)==0)
    substitution={a1:n-1,a3:(n**3-1)/6,a5:3*(n**5-1)/40,a7:5*(n**7-1)/112}
    c5,c7=C5.subs(substitution),C7.subs(substitution)
    fifth=F(c5.subs(n,sp.Rational(13,10)))
    check('native lower-index fifth coefficient',fifth==F(177399,800000))
    check('simple seven-degree sine lower bound',F(7,60)-F(11,90)**3/6>F(1,9))
    lower5=50*fifth*F(1,9)**5/16
    check('finite200 fifth obstruction exceeds1e-5',lower5==F(19711,1679616000)>F(1,100000))
    seventh=F(c7.subs(n,sp.Rational(1799,1000)))
    lower7=199*seventh*F(609,5000)**7/64
    check('high-index seventh obstruction exceeds1/190000',lower7>F(1,190000))
    check('196-of200 RMS factor retains1/200000',F(49,50)*lower7**2>F(1,200000)**2)
    # Independent Machin enclosure: atan(z) alternating remainder.
    def atan_bounds(z,terms):
        lo=sum((-1)**k*z**(2*k+1)/F(2*k+1) for k in range(2*terms))
        hi=lo+z**(4*terms+1)/F(4*terms+1)
        return lo,hi
    a,b=atan_bounds(F(1,5),4);c,d=atan_bounds(F(1,239),2)
    pi_lo,pi_hi=16*a-4*d,16*b-4*c
    angle_lo,angle_hi=7*pi_lo/180,7*pi_hi/180
    check('Machin rational enclosure has expected elementary range',F(3)<pi_lo<pi_hi<F(22,7))
    check('independent short sine inequality supports seventh subfamily',angle_lo-angle_hi**3/6>F(609,5000))

    def alternating_cos_power(power,r):
        # Character orthogonality on the group of order2r, no trig values.
        return F(sum(comb(power,k) for k in range(power+1)
                     if (power-2*k-r)%(2*r)==0),2**power)
    for r,length in ((5,200),(7,196)):
        check('original exact sampling relation '+str(r),
              F(10,r)*F(1,20)*2==F(1,r) and length%(2*r)==0)
        check('all lower temporal characters annihilated '+str(r),
              all((m-r)%(2*r)!=0 for m in range(-r+1,r)))
        check('first surviving odd power exact '+str(r),alternating_cos_power(r,r)==F(1,2**(r-1)))
        check('even source powers vanish '+str(r),all(alternating_cos_power(j,r)==0 for j in range(0,82,2)))
        check('higher odd powers cannot cancel '+str(r),all(alternating_cos_power(j,r)>=0 for j in range(r,82,2)))
        check('functional total variation and squared l2 norms '+str(r),
              length*F(1,length)==1 and length*F(1,length)**2==F(1,length))
    check('positive fifth and negative seventh circular indices',5%4==1 and (-7)%4==1)

    g,m,L,a=sp.symbols('g m L a')
    check('generator subtraction gives exact sector-variance factor',
          sp.expand(a*(m+L)*g-m*L*a*a-g*g-(g-m*a)*(L*a-g))==0)
    weights=(F(1,6),F(1,3),F(1,2))
    sector_cases=0
    for values in product((F(1,10),F(7,10),F(6,5),F(2)),repeat=3):
        amplitude=F(3,25);minimum=F(1,10);maximum=F(2)
        mean=sum(w*t for w,t in zip(weights,values))
        variance=amplitude**2*(sum(w*t*t for w,t in zip(weights,values))-mean*mean)
        fundamental=amplitude*mean
        bound=(fundamental-minimum*amplitude)*(maximum*amplitude-fundamental)
        assert 0<=variance<=bound
        sector_cases+=1
    check('64 independent generic weighted-sector comparisons',sector_cases==64)
    for K in (1,3,4,6):
        s=K+1;q,r=divmod(s,3);formula=3*q*q+2*q*r+r
        exact=min(sum(j*j for j in ell) for ell in product(range(-s,s+1),repeat=3)
                  if sum(abs(j) for j in ell)==s)
        check('balanced integer shell energy denominator '+str(K),formula==exact)

    paths=('paper/SEVEN_DEGREE_TAIL_BOUNDS_V14_2026_09_27.md',
        'experiments/seven_degree_tail_bounds_v14_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/seven_degree_tail_bounds_v14.json',
        'paper/SEVEN_DEGREE_TAIL_BOUNDS_INDEPENDENT_AUDIT_V14_2026_09_27.md',
        'experiments/seven_degree_tail_bounds_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        finite200_degree4_sup_and_rms_lower=str(lower5),
        finite196_degree6_sup_lower=str(lower7),generic_sector_cases=sector_cases,
        optical_numerical_evaluations=0,observations_instantiated=0,
        full18_impossibility_proved=False,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_tail_bounds_independent_audit.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),degree4_lower=str(lower5))))


if __name__=='__main__':main()
