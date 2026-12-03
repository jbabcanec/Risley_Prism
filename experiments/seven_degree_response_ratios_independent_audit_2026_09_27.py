"""Independent free-identity and scalar-envelope audit; no optical evaluations."""
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import hashlib
import json
import sympy as s

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    def zero(name,value):check(name,s.simplify(value)==0)
    a,B,c,t,q,T,R,b,v=s.symbols('a B c t q T R b v')
    M=B*R/(v*T);fs=v*(T-R)/(c*R)
    da={B:-a/B,R:-q*T/(B*R),v:-b*T/(B*R),T:-q/B}
    ds={B:0,R:-q*T/(c*R),v:-(T-R)*b/(c*R),T:-q/c}
    Ma=sum(s.diff(M,x)*dx for x,dx in da.items())
    Ms=sum(s.diff(M,x)*dx for x,dx in ds.items())
    C=-Ms*v**3/fs;D=-M*Ma*v**3
    targetC=B/T*(t+q*R*v/T)
    targetD=t*(T-R)*(c/T+q*q*v*(T+R)/T**3)
    substitute={a:q*c-T*t,B:q*t+T*c,b:q*c-R*t,v:q*t+R*c}
    ideal=s.groebner([q*q+R*R-1,c*c+t*t-1],R,c,q,t,T)
    for label,expression in (('wedge contact C',C-targetC),('incoming-angle contact D',D-targetD)):
        numerator=s.together(expression.subs(substitute,simultaneous=True)).as_numer_denom()[0]
        check('independent derivative/unit-circle reduction '+label,ideal.reduce(s.expand(numerator))[1]==0)
    zero('source-angular reciprocity',(M*(T/B)*(c+q*t/R)-1).subs(v,q*t+R*c))
    alternative=t*(c*(1-(T*T+q*q)*(R/T)**3)+t*(T*T-R*R)*(q/T)**3)
    numerator=s.together((targetD-alternative).subs(v,q*t+R*c)).as_numer_denom()[0]
    check('independent simpler incoming-contact identity',ideal.reduce(s.expand(numerator))[1]==0)
    check('simpler incoming-contact absolute upper bound',F(1,8)*(1+F(1,8)*F(5,4))==F(37,256)<F(1,5))

    x=s.symbols('x');p1=s.Rational(121,1024)*(s.Rational(69,100)+x)-(1-x)*x*x
    p2=s.Rational(4,25)*(s.Rational(69,100)+x)-x*(1-x)**2
    def coefficients(p,lo,hi):
        z=s.symbols('z');poly=s.Poly(s.expand(p.subs(x,lo+(hi-lo)*z)),z)
        return tuple(sum(poly.nth(j)*s.Rational(comb(k,j),comb(3,j)) for j in range(k+1)) for k in range(4))
    all_coefficients=[]
    for label,p in (('p1',p1),('p2',p2)):
        values=[]
        for j in range(4):
            coeff=coefficients(p,s.Rational(j,4),s.Rational(j+1,4));values.extend(coeff)
            check('strict Bernstein positivity '+label+' quarter'+str(j),min(coeff)>0)
        all_coefficients.append(values)
    check('independent first Bernstein minimum',min(all_coefficients[0])==s.Rational(1247,307200))
    check('independent second Bernstein minimum',min(all_coefficients[1])==s.Rational(449,60000))
    check('glass excess implies T>4/5',F(69,100)>F(4,5)**2)
    check('root-correlated contact C bound',F(37,32)*(F(1,8)+F(11,32)+F(1,20))==F(3071,5120)<F(3,5))
    check('root-correlated contact D bound',F(1,8)*(1+F(2,5)+F(5,32))==F(249,1280)<F(1,5))

    n=s.symbols('n');T2=R*R+n*n-1;B2=n*n-a*a
    zero('root-free H upper bound is an exact nonnegative decomposition',
        T2-B2*R*R*v-((n*n-1)*(1-R*R)+n*n*R*R*(1-v)+a*a*R*R*v))
    for label,cap,lower in (('first',F(7,16),F(6,5)),('second',F(7,12),F(8,7)),('third',F(3,4),F(21,20))):
        check('strict glass-root floor '+label,F(13,10)**2-cap*cap>lower*lower)
    check('first vertical floor uses the stronger saved outgoing sine',F(1099,1920)**2+F(13,16)**2<1)
    check('second vertical floor uses the stronger saved outgoing sine',F(71,96)**2+F(2,3)**2<1)
    check('first coarse slope upper bound',F(7,12)/F(13,16)<F(7,9))
    check('second coarse slope upper bound',F(3,4)/F(2,3)<F(8,7))

    # Independently reconstruct backward recurrences from P'=M Q+ell*b/v.
    Q,ell,Lam,shear,hP=s.symbols('Q ell Lambda shear hP')
    fa=1/M;Pa=Ma*Q+M*hP+ell*fa/v**3
    zero('backward lever recurrence directly from chain rule',
        (Pa+fa*Lam)/M-(hP+(ell-Q*(-M*Ma*v**3)+v**3*Lam)/(M*M*v**3)))
    Ps=Ms*Q+ell*fs/v**3;Gprev=s.symbols('Gprev',positive=True)
    zero('own-wedge lever and upstream gain from chain rule',
        (Ps+fs*Lam)/(M*Gprev)-(M*fs)*(ell+v**3*Lam-Q*C)/(Gprev*M*M*v**3))
    zero('angular product removes singular denominators',M*fs-B*(T-R)/(c*T))

    # Every position expression is an affine all-domain bound, not a ray state.
    distance,gap=s.symbols('distance gap')
    q1=s.Rational(285,32)
    q2=s.Rational(3527,256)+s.Rational(7,9)*gap
    q3=s.Rational(302299,14336)+s.Rational(1115,504)*gap
    zero('first position majorant includes both native source endpoints',q1-(s.Rational(5)+6*s.Rational(15,32)+3*s.Rational(7,16)/s.Rational(6,5)))
    zero('second position majorant retains signed propagation safely',q2-(s.Rational(11,8)*q1+s.Rational(7,9)*gap+3*s.Rational(7,12)/s.Rational(8,7)))
    zero('third position majorant retains shared unknown gap',q3-(s.Rational(11,8)*q2+s.Rational(8,7)*gap+3*s.Rational(3,4)/s.Rational(21,20)))
    h=s.Rational(48,29);A2=h+distance-q3/5
    B2=gap+s.Rational(8,27)*A2-q2/5;A1=h+B2
    envelopes=(gap+s.Rational(2197,4096)*A1-3*q1/5,
               gap+s.Rational(8,27)*A2-3*q2/5,distance-3*q3/5)
    corners=({distance:d,gap:g} for d,g in product((50,200),(2,15)))
    corners=tuple(corners)
    minimum=lambda p:min(p.subs(point) for point in corners)
    check('third-stage backward numerator strictly positive before H division',minimum(A2)>40)
    check('second-stage backward numerator strictly positive before H division',minimum(B2)>12)
    exact_minima=(s.Rational(565155915749,129313013760),s.Rational(20816729,3157056),s.Rational(1249903,71680))
    floors=(s.Rational(2,25),s.Rational(3,25),s.Rational(17,50))
    for i,(p,mn,floor,absolute) in enumerate(zip(envelopes,exact_minima,floors,(4,6,17))):
        check('independent full-rectangle lever minimum '+str(i+1),minimum(p)==mn>absolute)
        check('independent normalized lever floor '+str(i+1),minimum(p-floor*distance)>0)
    check('angular/source ratio product lower with closed index endpoint',F(32,35)*F(3,10)==F(48,175))
    for i,(lever,answer) in enumerate(zip(floors,(s.Rational(96,4375),s.Rational(1152,48125),s.Rational(26112,529375)))):
        check('actual response ratio floor '+str(i+1),s.Rational(48,175)*lever*(s.Rational(8,11)**i)==answer>s.Rational(1,50))

    # Three-stage angular and log-gain chain: independent formal symbols.
    ms=s.symbols('m0:3',positive=True);etas=s.symbols('eta0:3');Cs=s.symbols('C0:3');Ds=s.symbols('D0:3');Hs=s.symbols('H0:3',positive=True)
    for j in range(3):
        fsj=etas[j]/ms[j]
        angular=fsj*s.prod(1/ms[i] for i in range(j+1,3))
        zero('total angular ratio chain '+str(j),angular/s.prod(1/mm for mm in ms)-s.prod(ms[:j])*etas[j])
        logchain=-etas[j]*Cs[j]/Hs[j]
        for i in range(j+1,3):logchain+=(-Ds[i]/Hs[i])*fsj*s.prod(1/ms[r] for r in range(j+1,i))
        formula=-etas[j]*(Cs[j]/Hs[j]+sum(Ds[i]/(Hs[i]*s.prod(ms[j:i])) for i in range(j+1,3)))
        zero('total log-source-gain chain '+str(j),logchain-formula)

    # Conditional finite-lag consequence: no observation or optical endpoint.
    check('new gain and response floors imply quantitative tilt monotonicity',F(3,8)*F(1,50)==F(3,400))
    check('unknown native distance may be replaced by its lower bound',50*F(3,400)==F(3,8))
    check('mixed-sign increments cannot be justified from their positive sum',
          -F(1,8)+F(1,4)>0 and 100*(-F(1,8))+F(1,4)<0)
    e0,e1=s.symbols('e0 e1',real=True)
    zero('deterministic pair RMS conversion is exact Cauchy algebra',
         2*(e0*e0+e1*e1)-(e0-e1)**2-(e0+e1)**2)
    check('two-hundred-sample RMS pair factor is20',2*200==20**2)

    paths=('paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'experiments/seven_degree_response_ratios_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/seven_degree_response_ratios_independent_audit_2026_09_27.py',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md',
        'paper/ATTACK_CONTINUATION_2026_09_17.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        actual_effective_sine_response_ratio_lower='1/50',
        effective_sine_response_over_distance_lower='3/400',
        contact_absolute_upper={'C':'3/5','D':'1/5'},
        normalized_lever_lower=['2/25','3/25','17/50'],
        finite_lag_requires_componentwise_order=True,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        optical_inverse_or_covariance_proved=False,full18_recovery_proved=False,
        scope='Original seven-degree response scalar proof and conditional ordered finite-lag consequence.')
    path=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_response_ratios_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','check_count':len(checks)}))


if __name__=='__main__':main()
