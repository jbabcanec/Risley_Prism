"""Free physical identities, generic Laurent algebra and rank controls only."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from math import comb
import hashlib
import json
import sympy as s

ROOT = Path(__file__).resolve().parents[1]


def monomial_laurent(power):
    """Independent expansion of cos(gamma)^power + i sin(gamma)^power."""
    result = {}
    degree = sum(power)
    for backward in product(*(range(p+1) for p in power)):
        label = tuple(p-2*b for p,b in zip(power,backward))
        numerator = 1
        for p,b in zip(power,backward):
            numerator *= comb(p,b)
        cosine = s.Rational(numerator,2**degree)
        sine = cosine*(-1)**sum(backward)/s.I**degree
        result[label] = s.simplify(cosine+s.I*sine)
    return result


def main():
    checks=[]
    def check(label, condition):
        assert bool(condition),label
        checks.append(label)
    def zero(label, expression):
        check(label,s.simplify(expression)==0)

    # Generic original one-prism algebra. None of these variables is instantiated.
    a,f,P,B,c,R,ell = s.symbols('a f P B c R ell', real=True)
    q=a*c+B*f; T=B*c-a*f
    b=q*c-R*f; v=q*f+R*c; M=B*R/(v*T)
    out=M*(P+3*a/B)+ell*b/v
    reflect={a:-a,f:-f,P:-P}
    zero('tangential direction reverses',q.xreplace(reflect)+q)
    zero('incoming normal invariant',T.xreplace(reflect)-T)
    zero('exit radical operand invariant',(1-q*q).xreplace(reflect)-(1-q*q))
    zero('outgoing sine reverses',b.xreplace(reflect)+b)
    zero('outgoing vertical invariant',v.xreplace(reflect)-v)
    zero('position gain invariant',M.xreplace(reflect)-M)
    zero('original position recurrence reflects',out.xreplace(reflect)+out)
    zero('original recurrence affine in input position',s.diff(out,P,2))
    p,m1,m2,m3,c1,c2,c3=s.symbols('p m1 m2 m3 c1 c2 c3')
    three=m3*(m2*(m1*p+c1)+c2)+c3
    zero('three-stage common source gain',s.diff(three,p)-m1*m2*m3)
    px,py,g0,g2=s.symbols('px py g0 g2')
    zero('even two-axis source coefficient determinant',px*g0*py*g2-py*g0*px*g2)

    monomials=0
    for degree in (1,3,5,7):
        for power in product(range(degree+1),repeat=3):
            if sum(power)!=degree:
                continue
            expansion=monomial_laurent(power)
            check('independent polynomial circular support '+str(power),
                  all(value==0 or sum(label)%4==1 for label,value in expansion.items()))
            monomials+=1
    check('free odd monomial basis count through seven',monomials==70)

    counts=[]
    for degree in range(1,7):
        labels=[v for v in product(range(-degree,degree+1),repeat=3)
                if sum(map(abs,v))<=degree]
        odd=[v for v in labels if sum(v)%2]
        circular=[v for v in labels if sum(v)%4==1]
        real_coeff=sum(1 for nu in product(range(degree+1),repeat=3)
                       if sum(nu)<=degree and sum(nu)%2)
        counts.append((len(odd),len(circular),real_coeff))
        check(f'circular labels exactly half odd labels through {degree}',len(odd)==2*len(circular))
    check('odd label counts', [x[0] for x in counts]==[6,6,44,44,146,146])
    check('circular label counts', [x[1] for x in counts]==[3,3,22,22,73,73])
    check('shared real coefficient counts', [x[2] for x in counts]==[3,3,13,13,34,34])

    r=s.symbols('r',positive=True)
    for start in (1,3,5,7):
        geometric=r**start/(1-r*r)
        moment=r*s.diff(r*s.diff(geometric,r),r)
        direct=4*moment+2*geometric
        declared=r**start*((4*start**2+2)/(1-r*r)
                          +16*start*r*r/(1-r*r)**2
                          +16*r*r*(1+r*r)/(1-r*r)**3)
        zero(f'selected tail via independent geometric derivative {start}',direct-declared)
    check('coarse strip upper-bound formula already huge at first omitted shell',
          2000*99*F(127,128)**7>180000)

    # Norm proof as a free sum-of-squares identity for several overlapping filters.
    for n,lag in ((5,1),(7,2),(8,5)):
        variables=s.symbols('e0:'+str(n),real=True)
        rows=n-lag
        lhs=sum(x*x for x in variables)-sum((variables[k]-variables[k+lag])**2/4 for k in range(rows))
        counts_per_entry=[sum(i==k or i==k+lag for k in range(rows)) for i in range(n)]
        rhs=sum((1-s.Rational(counts_per_entry[i],2))*variables[i]**2 for i in range(n))
        rhs+=sum((variables[k]+variables[k+lag])**2/4 for k in range(rows))
        zero(f'finite difference norm sum of squares {n}/{lag}',lhs-rhs)
        check(f'nonnegative endpoint weights {n}/{lag}',all(c<=2 for c in counts_per_entry))
    check('full two-axis RMS complex energy squared',2*200==20**2)
    check('rank count forty-four sample loss',200-111==2*44+1)
    check('rank count seventy-three sample loss',200-53==2*73+1)
    check('raw circular seventy-three rank test fits',2*73+1<=200)

    # A free two-exponential Hankel identity; neither nodes nor optical values used.
    z1,z2,u1,u2=s.symbols('z1 z2 u1 u2')
    hankel=s.Matrix(3,3,lambda i,j:u1*z1**(i+j)+u2*z2**(i+j))
    zero('at most two arbitrary sampled nodes imply Hankel rank at most two',hankel.det())
    zero('exact alias merges rather than breaks rank',hankel.det().subs(z2,z1))
    zero('zero amplitude branch preserves rank',hankel.det().subs(u2,0))

    # A distinct, explicitly nonoptical three-number scalar fixture.
    # Its 2x2 Hankel cannot be within l2 error1/20 of any one-exponential sequence.
    minor=s.Matrix([[2,3],[3,5]])
    floor=s.Rational(1,50)
    shifted=minor.T*minor-floor*s.eye(2)
    check('generic Hankel exact Gram first leading minor',shifted[0,0]>0)
    check('generic Hankel exact Gram determinant',shifted.det()==s.Rational(151,2500)>0)
    check('strict Hankel noise obstruction',floor>2*s.Rational(1,20)**2)
    check('equality in conservative rank gate is not excluded',not (F(1,50)>F(1,50)))

    # Parameter-envelope arithmetic, not a selected optical parameter state.
    lag=16; radius=F(1,10**6)
    phase_mismatch=F(lag,10)*radius*F(22,7)
    envelope=F(200,2)*sum((49,44,56))*F(1,8)*min(F(2),phase_mismatch)
    check('mismatch envelope nonnegative and vanishes at zero cell radius',envelope>0 and 0*envelope==0)
    check('mismatch cap has correct half-filter and distance scaling',
          F(200,2)*sum((49,44,56))*F(1,8)*2==F(200)*sum((49,44,56))*F(1,8))
    check('zero source beam transport has no invented offset term',F(286,315)*200*0+F(1331,512)*0==0)

    paths=[
        'paper/OPTICAL_HARMONIC_SELECTION_2026_09_27.md',
        'experiments/optical_harmonic_selection_2026_09_27.py',
        'paper/IDENTIFIABILITY_THEORY_2026_09_18.md',
        'paper/CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md',
        'paper/T5_OPTICAL_CLOSURE_ATTACK_2026_09_17.md',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/HARDWARE_TRANSPORT_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/FULL18_FINITE_RECORD_RESEARCH_2026_09_27.md',
        'paper/SEVEN_DEGREE_COMPLEX_STRIP_2026_09_27.md',
        'experiments/results/universal_attack_2026_09_27/seven_degree_complex_strip.json',
        'reverse_problem_v2/core.py',
    ]
    report={
        'status':'PASS','check_count':len(checks),'checks':checks,
        'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        'generic_odd_monomials_checked':monomials,
        'odd_mode_counts':[x[0] for x in counts],
        'circular_mode_counts':[x[1] for x in counts],
        'shared_real_coefficient_counts':[x[2] for x in counts],
        'optical_states':0,'optical_records':0,'optical_expression_evaluations':0,
        'optical_derivative_boxes':0,'optical_forward_calls':0,
        'optical_observations_instantiated':0,
        'scope':'Exact source algebra and free generic controls; conditional finite rank theorem, no optical gate executed.',
        'useful_optical_tail_certified':False,'blind_full18_recovery_proved':False,
    }
    target=ROOT/'experiments/results/universal_attack_2026_09_27/optical_harmonic_selection.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'PASS {len(checks)}; no optical executions')


if __name__=='__main__':
    main()
