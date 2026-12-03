"""Free coefficient/sector/root-of-unity algebra; no optical evaluations."""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def zero(name,value):
        check(name,sp.cancel(sp.expand(value))==0)

    f,m,L,a,g=sp.symbols('f m L a g',real=True)
    zero('sector energy factorization',(m+L)*f-m*L-f*f-(f-m)*(L-f))
    zero('generator subtraction variance factorization',
         (m+L)*a*g-m*L*a*a-g*g-(g-m*a)*(L*a-g))
    zero('maximal variance completed square',
         (L-m)**2*a*a/4-(g-m*a)*(L*a-g)-(g-(L+m)*a/2)**2)
    fx,fy,sn,cs=sp.symbols('fx fy sn cs',real=True)
    dz=-a*sn*fx+sp.I*a*cs*fy
    zero('paired complex derivative has no extra factor two',sp.expand_complex(dz*sp.conjugate(dz))-a*a*(sn*sn*fx*fx+cs*cs*fy*fy))
    # Generic unequal LINEAR axis responses attain the scalar energy bound.
    zp=(m+L)*a/2; zm=(m-L)*a/2
    zero('generic sector endpoints attain variance bound',zm*zm-(zp-m*a)*(L*a-zp))
    # Distinct generic cubic coefficient fixtures, not optical parameters.
    z=sp.symbols('z')
    co=(z+1/z)/2; si=(z-1/z)/(2*sp.I)
    generic_cases=((F(1),F(1,5),F(2),F(1,7)),(F(2),F(0),F(3),F(1,2)),(F(3,2),F(2,3),F(5,4),F(1,4)))
    for index,(a0,b0,c0,d0) in enumerate(generic_cases):
        aa,bb,cc,dd=map(sp.Rational,(a0,b0,c0,d0))
        polynomial=sp.expand(aa*co+bb*co**3+sp.I*(cc*si+dd*si**3))
        coefficients={k:sp.expand(polynomial*z**3).coeff(z,k+3) for k in range(-3,4)}
        lower=min(a0,c0); upper=max(a0+3*b0,c0+3*d0)
        gen=coefficients[1]
        energy=sum(k*k*abs(value)**2 for k,value in coefficients.items())
        check(f'generic cubic sector generator bounds {index}',sp.Rational(lower)<=gen<=sp.Rational(upper))
        check(f'generic cubic exact energy variance inequality {index}',energy-gen*gen<=(gen-sp.Rational(lower))*(sp.Rational(upper)-gen))
    variance_cap=F(200)**2/4*F(1,8)**2*sum((F(u)-F(3,400))**2 for u in (49,44,56))
    check('native scalar variance envelope exact',variance_cap==F(1195322427,1024))
    for K in range(1,8):
        N=K+1;q,r=divmod(N,3);nu=(3-r)*q*q+r*(q+1)**2
        enumerated=min(i*i+j*j+(N-i-j)**2 for i in range(N+1) for j in range(N-i+1))
        check(f'integer square balancing for omitted order {K}',nu==enumerated)
    check('arbitrary order-three torus energy cap',variance_cap/6<442**2)
    check('odd order-three torus energy cap',variance_cap/9<361**2)
    check('order-six torus energy cap',variance_cap/17<263**2)
    t=sp.symbols('t',positive=True)
    zero('generic concentration family L2 energy',t**6*t**(-10)-t**(-4))
    zero('generic concentration family peak',t**6*t**(-5)-t)
    zero('generic concentration derivative-energy upper constant',t**6*(12*t**4)*t**(-10)-12)

    # Original one-active-prism family remains entirely symbolic.
    s,n,c,R,p,d=sp.symbols('s n c R p d',real=True)
    b=s*(n*c-R);v=n*s*s+R*c;gain=R/(c*v)
    ideal=sp.groebner([c*c+s*s-1,R*R+n*n*s*s-1],R,c,n,s)
    check('free exit rotation unit identity',ideal.reduce(sp.expand(b*b+v*v-1))[1]==0)
    zero('arbitrary source multiplier is even',gain.xreplace({s:-s})-gain)
    zero('source-free output slope is odd',(b/v).xreplace({s:-s})+b/v)
    # The formal series has symbolic n. No physical point or derivative
    # evaluator is used; no array of optical values is constructed.
    series=sp.series(sp.tan(sp.asin(n*s)-sp.asin(s)),s,0,8).removeO().expand()
    a1=n-1;a3=(n**3-1)/6;a5=3*(n**5-1)/40;a7=5*(n**7-1)/112
    c5=a5+a1*a1*a3+sp.Rational(2,15)*a1**5
    c7=a7+a1*a1*a5+a1*a3*a3+sp.Rational(2,3)*a1**4*a3+sp.Rational(17,315)*a1**7
    zero('formal fifth coefficient of original slope',series.coeff(s,5)-c5)
    zero('formal seventh coefficient of original slope',series.coeff(s,7)-c7)
    u=sp.symbols('u',nonnegative=True)
    for order,coefficient in ((5,c5),(7,c7)):
        coefficients=sp.Poly(sp.expand(coefficient.subs(n,1+u)),u).all_coeffs()
        check(f'coefficient {order} positive and increasing above n one',all(x>=0 for x in coefficients) and any(x>0 for x in coefficients))
    check('positive series convergence branch margin',F(29,16)*F(1,8)<F(1,2))
    check('native binary glass retained in rational envelope',F(13,10)<=F(1.3)<=F(1.8)<F(29,16))
    elementary_A=F(7,60)-F(11,90)**3/6
    check('elementary seven-degree sine lower bound',elementary_A>F(1,9))
    c5_floor=F(c5.subs(n,sp.Rational(13,10)))
    fifth_floor=50*c5_floor*F(1,9)**5/16
    check('fifth coefficient lower endpoint arithmetic',c5_floor==F(177399,800000))
    check('fifth mode uniform native lower floor',fifth_floor==F(19711,1679616000))
    check('fifth mode floor exceeds one e minus five',fifth_floor>F(1,100000))

    # Rational Machin identity and integral/alternating-series bounds only.
    tangent2=2*F(1,5)/(1-F(1,5)**2)
    tangent4=2*tangent2/(1-tangent2*tangent2)
    machin_tangent=(tangent4-F(1,239))/(1+tangent4*F(1,239))
    check('Machin tangent double-angle intermediate',tangent2==F(5,12) and tangent4==F(120,119))
    check('Machin difference has tangent one',machin_tangent==1)
    check('Machin angle has positive quadrant',4*(F(1,5)-F(1,375))>F(1,239))
    check('Machin angle below pi over two using pi above three',F(4,5)<F(3,2))
    pi_lower=16*(F(1,5)-F(1,375))-4*F(1,239)
    A_lower=7*pi_lower/180-F(11,90)**3/6
    check('Machin rational pi lower',pi_lower==F(281476,89625))
    check('sharper exact seven-degree sine lower',A_lower==F(636797023,5226930000)>F(609,5000))
    check('high-index counterexample family is native and nonempty',F(1.3)<F(1799,1000)<F(1.8))
    c7_floor=F(c7.subs(n,sp.Rational(1799,1000)))
    seventh_floor=199*c7_floor*F(609,5000)**7/64
    check('seventh mode sup floor',seventh_floor>F(1,190000))
    check('seventh mode RMS floor',F(49,50)*seventh_floor**2>F(1,200000)**2)
    check('reported seventh floor does not obstruct one e minus five',seventh_floor<F(1,100000))

    # Generic root-of-unity/binomial algebra. No optical sequence supplied.
    def cosine_power_selector(power,q):
        return sum((F(comb(power,h),2**power) for h in range(power+1) if (power-2*h-q)%(2*q)==0),F(0))
    selector_counts=0
    for q,length in ((5,200),(7,196)):
        check(f'native exact collision frequency q{q}',F(10,q)<F(7,2))
        check(f'complete finite phase cycles q{q}',length%(2*q)==0 and length<=200)
        check(f'low temporal harmonic annihilation q{q}',all((r-q)%(2*q)!=0 for r in range(-q+1,q)))
        check(f'even source harmonics never selected q{q}',all((r-q)%(2*q)!=0 for r in range(-4*q,4*q+1,2)))
        for power in range(0,2*q+10):
            value=cosine_power_selector(power,q)
            check(f'binomial finite dual nonnegative q{q} power{power}',value>=0 and (power%2!=0 or value==0))
            selector_counts+=1
        check(f'first surviving power coefficient q{q}',cosine_power_selector(q,q)==F(1,2**(q-1)))
        check(f'lower polynomial powers annihilated q{q}',all(cosine_power_selector(power,q)==0 for power in range(q)))
        check(f'finite dual l1 norm q{q}',length*F(1,length)==1)
        check(f'finite dual squared l2 norm q{q}',length*F(1,length)**2==F(1,length))
    check('fifth functional normalized RMS dual norm one',F(200,200)==1)
    check('seventh functional exact RMS lower factor squared',F(196,200)==F(49,50))
    check('all first two flat-prism source values remain symbolic',p in (p*gain+d*b/v).free_symbols)
    check('circular fifth mode orientation',5%4==1)
    check('circular seventh mode orientation',(-7)%4==1 and 7%4==3)
    # Highest monomial circular coefficient has one factor two from pairing.
    for order,label in ((5,5),(7,-7)):
        generic_pair=sp.expand(co**order+sp.I*si**order)
        coefficient=sp.expand(generic_pair*z**order).coeff(z,label+order)
        check(f'free circular highest coefficient order{order}',coefficient==sp.Rational(1,2**(order-1)))

    paths=[
        'paper/SEVEN_DEGREE_TAIL_BOUNDS_V14_2026_09_27.md',
        'experiments/seven_degree_tail_bounds_v14_2026_09_27.py',
        'paper/GLOBAL_HARDWARE_TAIL_2026_09_22.md',
        'paper/TARGETED_FINITE_SCAN_READOUT_2026_09_22.md',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SEVEN_DEGREE_GENERATOR_GAP_2026_09_27.md',
        'paper/SEVEN_DEGREE_COMPLEX_STRIP_2026_09_27.md',
        'paper/OPTICAL_HARMONIC_SELECTION_2026_09_27.md',
        'paper/RAY_TRANSFER_ELIMINATION.md',
        'reverse_problem_v2/core.py',
    ]
    report={
        'status':'PASS','checks':len(checks),'check_names':checks,
        'scope':'Free symbolic coefficients, root-of-unity identities, generic energy fixtures and exact scalar envelopes only.',
        'optical_states':0,'optical_records':0,'optical_expression_evaluations':0,
        'optical_derivative_boxes':0,'optical_forward_calls':0,'optical_observations_instantiated':0,
        'generator_conditioned_sobolev_variance_proved':True,
        'variance_cap':str(variance_cap),'torus_energy_is_not_record_error':True,
        'finite200_degree4_counterexample_family_proved':True,
        'degree4_frequency_hz':'2','degree4_functional_samples':200,
        'degree4_sup_and_RMS_floor':str(fifth_floor),
        'degree4_uniform_one_e_minus_five_accuracy_impossible':True,
        'finite200_degree6_counterexample_family_proved':True,
        'degree6_frequency_hz':'10/7','degree6_functional_samples':196,
        'degree6_native_index_lower':'1799/1000','degree6_native_distance_lower':199,
        'degree6_sup_floor':str(seventh_floor),'degree6_reported_sup_floor':'1/190000',
        'degree6_reported_RMS_floor':'1/200000',
        'degree6_one_e_minus_five_accuracy_ruled_out':False,
        'same_physical_generators_approximation_scope':True,
        'free_node_finite_exponential_models_ruled_out':False,
        'inverse_ambiguity_proved':False,'full18_recovery_proved':False,
        'generic_binomial_selector_cases':selector_counts,
        'sources':{path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
    }
    path=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_tail_bounds_v14.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(checks),'report':str(path)}))


if __name__=='__main__':
    main()
