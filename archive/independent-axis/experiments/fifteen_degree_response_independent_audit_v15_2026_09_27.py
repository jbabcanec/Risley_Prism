"""Free symbolic identities and scalar envelope audit; no optical API imports."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):assert value,name;checks.append(name)
    def zero(name,value):check(name,sp.cancel(value)==0)
    q,T,R,c,s=sp.symbols('q T R c s',nonzero=True)
    Q,d,Y=sp.symbols('Q d Y')
    a=q*c-T*s;B=q*s+T*c;b=q*c-R*s;v=q*s+R*c
    Delta=T-R;M=B*R/(v*T);fs=v*Delta/(c*R)
    relations=sp.groebner([c*c+s*s-1,q*q+R*R-1],c,q,s,R,T,domain=sp.QQ.frac_field(Q,d))
    def circle(name,expression):
        numerator=sp.cancel(expression).as_numer_denom()[0]
        check(name,relations.reduce(sp.expand(numerator))[1]==0)
    # Derive the transfer derivative by its logarithmic factors, with B_s=0.
    R_s=-q*T/(c*R);T_s=-q/c;v_s=-b*fs/v
    Ms=M*(R_s/R-v_s/v-T_s/T)
    K=s+q*R*v/T;J=c+q*R*b/T
    direct=Ms*Q+d*fs/v**3
    claimed=Delta*(d*J-(M*Q+d*b/v)*K)/(c*R**2*v)
    circle('output-eliminated derivative independently reconstructed',direct-claimed)
    circle('last-prism contact K bound identity',K-(s*(1+q*q*R/T)+c*q*R*R/T))
    circle('last-prism J bound identity',J-(c*(1+q*q*R/T)-s*q*R*R/T))
    Dold=s*Delta*(c/T+q*q*v*(T+R)/T**3)
    Dnew=s*(c*(1-(T*T+q*q)*(R/T)**3)+s*(T*T+q*q-1)*(q/T)**3)
    circle('new incoming-contact identity without point substitution',Dold-Dnew)
    circle('ordered-rectangle outgoing vertical identity',c*v-s*b-R)
    circle('ordered derivative q_a',c-a*s/B-T/B)
    circle('ordered derivative q_s',B-a*s/c-T/c)
    # Rational inequalities use only global scalar endpoints, not optical states.
    j0=F(24,25)-F(13,50)*F(11,32)
    k0=F(13,50)*(1+F(2,5))+F(11,32)
    check('independent output-band constants',j0==F(1393,1600) and k0==F(2831,4000))
    check('distance-specific and native bands',j0/k0==F(6965,5662) and 50*j0/k0==F(174125,2831))
    check('fifteen-degree sine cap by half-angle exact radical comparison',0<1-2*F(13,50)**2 and (1-2*F(13,50)**2)**2<F(3,4))
    check('fifteen-degree cosine rational floor',1-F(13,50)**2>F(24,25)**2)
    check('native binary endpoints lie inside exact index envelope',F(1.3)>F(13,10) and F(1.8)<F(29,16))
    check('native input beam remains inside half margin',F(7,16)**2<F(1,2))
    check('half-margin sine coarsening',F(1,2)<F(5,7)**2)
    check('half-margin glass/face floors',F(13,10)**2-F(1,2)>F(109,100)**2)
    check('half-margin vertical cube bound by squaring',F(1,8)>F(7,20)**2)
    check('positive T on full pretransmission rectangle',F(13,10)**2-1>F(4,5)**2 and F(4,5)*F(24,25)-F(13,50)==F(127,250)>0)
    x,t=sp.symbols('x t')
    for label,poly in (
        ('qR2',sp.Rational(121,1024)*(sp.Rational(69,100)+x)-(1-x)*x*x),
        ('q2R',sp.Rational(4,25)*(sp.Rational(69,100)+x)-x*(1-x)**2)):
        # Independent partition into eighths instead of the author's quarters.
        all_coeff=[]
        for i in range(8):
            p=sp.Poly(poly.subs(x,(i+t)/8),t)
            bc=[sum(p.nth(k)*sp.binomial(j,k)/sp.binomial(3,k) for k in range(j+1)) for j in range(4)]
            zero(label+' eighth Bernstein reconstruction '+str(i),sum(bc[j]*sp.binomial(3,j)*t**j*(1-t)**(3-j) for j in range(4))-p.as_expr())
            all_coeff.extend(bc)
        check(label+' independent eight-piece positivity',min(all_coeff)>0)
    poly=sp.Rational(169,100)-x-9*x*x*(1-x)
    # Its derivative is -1-18x+27x² <= -1-(9/2)x <0 on[0,1/2].
    zero('restricted q2R monotone polynomial derivative',sp.diff(poly,x)-(-1-18*x+27*x*x))
    check('restricted q2R positive endpoint',poly.subs(x,sp.Rational(1,2))==sp.Rational(13,200)>0)
    y=sp.symbols('y',positive=True)
    log_dx=-sp.Rational(3,2)/(1-x)+sp.Rational(3,2)/(y-x)
    log_dy=1/y-sp.Rational(3,2)/(y-x)
    zero('incoming contact ratio decreasing in x',log_dx-sp.Rational(3,2)*(1-y)/((1-x)*(y-x)))
    zero('incoming contact ratio decreasing in y',log_dy+(y+2*x)/(2*y*(y-x)))
    check('incoming contact ratio lower corner exceeds6/25',F(32*841**2,713**3)>F(36,625))
    check('remaining incoming contact factor bounded by1/T',F(100,109)<F(5,4))
    Ccap=F(893,763)*(F(13,50)*F(4,3)+F(11,32))
    Dcap=F(13,50)*F(19,25)+F(13,50)**2*F(5,4)*F(5,7)**3
    check('wedge contact cap independent fraction',Ccap==F(1479701,1831200)<F(13,16))
    check('incoming contact cap independent fraction',Dcap==F(783393,3430000)<F(23,100))
    check('first contact position includes signed source and beam',5+6*F(15,32)+3*F(7,16)/F(6,5)==F(285,32))
    check('later plate position allowance',3*F(5,7)/F(109,100)<2)
    minima={key:None for key in ('last_positive','middle_positive','l1','l2','l3')}
    for distance,gap in product((F(50),F(200)),(F(2),F(15))):
        q1=F(285,32);q2=F(11,8)*q1+gap+2;q3=F(11,8)*q2+gap+2
        a2=F(48,29)+distance-F(23,100)*q3
        b2=gap+F(7,20)*a2-F(23,100)*q2;a1=F(48,29)+b2
        values=dict(last_positive=distance-F(23,100)*q3,middle_positive=b2,
            l1=gap+F(7,20)*a1-F(13,16)*q1-distance/F(160),
            l2=gap+F(7,20)*a2-F(13,16)*q2-F(9,100)*distance,
            l3=distance-F(13,16)*q3-F(7,100)*distance)
        for key,value in values.items():minima[key]=value if minima[key] is None else min(value,minima[key])
    check('all intermediate backward signs verified before division',minima['last_positive']>0 and minima['middle_positive']>0)
    check('all three precise affine remainder minima',tuple(minima[k] for k in ('l1','l2','l3'))==(F(19828537,2375680000),F(25085063,118784000),F(463,32768)))
    ratios=tuple(F(2289,8930)*f*F(8,11)**i for i,f in enumerate((F(1,160),F(9,100),F(7,100))))
    check('three normalized response floors exceed1/625',min(ratios)>F(1,625))
    check('source gain exceeds1/5',F(5341,8930)**3==F(152358866821,712121957000)>F(1,5))
    check('fifteen-degree nonempty subfamily inclusion is symbolic bound',F(29,16)*F(13,50)<F(7,10) and F(7,10)**2<F(1,2))
    # Witness selection is checked for all zero/nonzero sign patterns and
    # unequal positive magnitudes; these generic numbers are not optics.
    witnesses=0
    for direction in product((-1,0,1),repeat=4):
        pdir=F(direction[3],7);dA=tuple(F(sign,i+2) for i,sign in enumerate(direction[:3]))
        orientation=1 if pdir>=0 else -1
        u=tuple(F(orientation*(1 if x>=0 else -1),8) for x in dA)
        derivatives=(F(1,600),F(1,500),F(1,400));gain=F(1,4);distance=F(50)
        secant=gain*(pdir+distance*sum(ui*x*r for ui,x,r in zip(u,dA,derivatives)))
        bound=F(1,5)*(abs(pdir)+distance*F(1,8)*F(1,625)*sum(abs(x) for x in dA))
        assert abs(secant)>=bound
        witnesses+=1
    check('81 generic sign-witness patterns include every zero stratum',witnesses==81)
    check('native noisy wedge diameter arithmetic',F(125,2)*2*5/(F(50)*F(1,8)/625)==62500)
    paths=('paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'experiments/fifteen_degree_response_v15_2026_09_27.py',
        'paper/FIFTEEN_DEGREE_RESPONSE_INDEPENDENT_AUDIT_V15_2026_09_27.md',
        'experiments/fifteen_degree_response_independent_audit_v15_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,generic_sign_comparisons=witnesses,
        common_transmission_margin='1/2',conditional_known13_inverse_proved=True,
        all_transmitted15_inverse_proved=False,full18_recovery_proved=False,
        optical_numerical_evaluations=0,observations_instantiated=0,
        independent_affine_minima={k:str(v) for k,v in minima.items()},
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/fifteen_degree_response_independent_audit_v15.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),known13_margin_inverse=True)))


if __name__=='__main__':main()
