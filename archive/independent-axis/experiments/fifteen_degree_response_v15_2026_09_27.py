"""v15 free algebra / all-domain scalar envelopes; ZERO optical evaluations.

Only Fraction arithmetic, formal SymPy algebra and explicitly generic signed
secant controls are used. No optical package or source graph is imported.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []

    def check(name, condition):
        assert bool(condition), name
        checks.append(name)

    def zero(name, expression):
        check(name, sp.cancel(expression) == 0)

    # Free rotations and exact cancellation identities: no assigned ray values.
    q, T, R, c, s = sp.symbols('q T R c s', nonzero=True)
    a, B = q*c-T*s, q*s+T*c
    b, v = q*c-R*s, q*s+R*c
    Delta = T-R
    M = B*R/(v*T)
    fs = v*Delta/(c*R)
    C = B/T*(s+q*R*v/T)
    D = s*Delta*(c/T+q*q*v*(T+R)/T**3)
    circles = sp.groebner([c*c+s*s-1, q*q+R*R-1], c, q, s, R, T, domain=sp.EX)

    def circle_zero(name, expression):
        numerator = sp.cancel(expression).as_numer_denom()[0]
        check(name, circles.reduce(sp.expand(numerator))[1] == 0)

    circle_zero('incoming rotation identity', a*c+B*s-q)
    circle_zero('positive-normal rotation identity', B*c-a*s-T)
    circle_zero('outgoing unit-circle identity', b*b+v*v-1)
    circle_zero('difference of incoming and outgoing sines', b-a-s*Delta)
    circle_zero('first ray-face identity', R*v+q*b-c)
    circle_zero('second ray-face identity', q*v-R*b-s)
    circle_zero('forward-vertical squared comparison', (R*c)**2-(q*s)**2-(c*c-q*q))
    Ma = M*(-a/B**2-q*T/(B*R**2)+b*T/(B*R*v)+q/(B*T))
    Ms = M*(-q*T/(c*R**2)+b*Delta/(c*R*v)+q/(c*T))
    circle_zero('wedge contact equals derivative expression', -Ms*v**3/fs-C)
    circle_zero('incoming contact equals derivative expression', -M*Ma*v**3-D)
    alternative_D = s*(c*(1-(q*q+T*T)*(R/T)**3)
                       +s*(q*q+T*T-1)*(q/T)**3)
    circle_zero('cancellation-preserving alternative contact D', D-alternative_D)
    aa, ss, nn, BB, cc = sp.symbols('a s n B c', nonzero=True)
    qq, TT = aa*cc+BB*ss, BB*cc-aa*ss
    zero('q incoming derivative positive through T/B', cc-aa*ss/BB-TT/BB)
    zero('q wedge derivative positive through T/c', BB-aa*ss/cc-TT/cc)
    circle_zero('air derivative source reciprocity', M*(c+s*q/R)*T/B-1)
    zero('root-free eta', M*fs-B*Delta/(c*T))
    ax, nx, qx = sp.symbols('ax nx qx')
    zero('correlated H denominator SOS', nx**2-qx**2-(nx**2-ax**2)*(1-qx**2)
         -((nx**2-1)*qx**2+ax**2*(1-qx**2)))

    d, g, Q, output = sp.symbols('d g Q output')
    K, J = s+q*R*v/T, c+q*R*b/T
    circle_zero('output-eliminated last-wedge derivative',
                (Ms*Q+d*fs/v**3)
                -Delta*(d*J-(M*Q+d*b/v)*K)/(c*R**2*v))
    circle_zero('contact ratio in output elimination', C/M-v*K/R)
    circle_zero('output geometric coefficient J', M+C*b/v-B*J/T)
    zero('J correlation expansion', J-(c*(1+q*q*R/T)-s*q*R*R/T))
    zero('K correlation expansion', K-(s*(1+q*q*R/T)+c*q*R*R/T))
    ww = (R+v)/(1+c)
    circle_zero('old convex combination identity without division',
                (ww+Delta)*b-ww*a-Delta*q)

    # Replay prior global polynomial proof exactly on complete scalar intervals.
    x, t, y = sp.symbols('x t y')
    polys = {
        'qR2_over_T': sp.Rational(121,1024)*(sp.Rational(69,100)+x)-(1-x)*x*x,
        'q2R_over_T': sp.Rational(4,25)*(sp.Rational(69,100)+x)-x*(1-x)**2,
    }
    bernstein = {}
    for name, poly in polys.items():
        rows = []
        for k in range(4):
            p = sp.Poly(poly.subs(x,(k+t)/4).expand(),t)
            coeff = [sum(p.nth(j)*sp.binomial(i,j)/sp.binomial(3,j)
                         for j in range(i+1)) for i in range(4)]
            replay = sum(coeff[i]*sp.binomial(3,i)*t**i*(1-t)**(3-i)
                         for i in range(4))
            zero(f'{name} exact Bernstein reconstruction {k}', replay-p.as_expr())
            check(f'{name} positive Bernstein row {k}', min(coeff)>0)
            rows.append([str(z) for z in coeff])
        bernstein[name] = rows

    check('native binary64 lower index inside proof range', F(1.3)>F(13,10))
    check('native binary64 upper index inside proof range', F(1.8)<F(29,16))
    check('exact radical sine fifteen cap', 1081**2<3*625**2)
    check('face cosine fifteen lower cap', 1-F(13,50)**2>F(24,25)**2)
    check('glass root all incoming rays', F(13,10)**2-1>F(4,5)**2)
    check('q monotonicity before assuming transmission',
          F(4,5)*F(24,25)-F(13,50)==F(127,250)>0)
    check('native initial margin exceeds one half', 1-F(7,16)**2>F(1,2))
    check('half-margin air and q cap', F(1,2)<F(5,7)**2)
    check('half-margin glass and T floor', F(13,10)**2-F(1,2)>F(109,100)**2)
    check('half-margin cubic vertical floor', F(1,2)**3>F(7,20)**2)
    check('half-margin R lower comparison', F(1,2)>F(7,10)**2)
    check('first glass-root lower comparison', F(13,10)**2-F(7,16)**2>F(6,5)**2)
    check('symbolic fifteen-degree nonempty subfamily margin',
          (F(29,16)*F(13,50))**2<F(1,2))

    j0, k0 = F(1393,1600), F(2831,4000)
    check('last-wedge J floor arithmetic', F(24,25)-F(13,50)*F(11,32)==j0)
    check('last-wedge K cap arithmetic', F(13,50)*F(7,5)+F(11,32)==k0)
    check('distance-specific output band', j0/k0==F(6965,5662))
    check('native absolute output band', 50*j0/k0==F(174125,2831))

    p_half = sp.Rational(169,100)-x-9*x*x*(1-x)
    zero('half-margin cubic decreasing derivative',
         sp.diff(p_half,x)-(-1-18*x+27*x*x))
    zero('half-margin derivative upper comparison',
         (-1-sp.Rational(9,2)*x)-sp.diff(p_half,x)
         -27*x*(sp.Rational(1,2)-x))
    check('half-margin cubic right endpoint positive', p_half.subs(x,sp.Rational(1,2))==sp.Rational(13,200)>0)
    ratio_squared = y*y*(1-x)**3/(y-x)**3
    zero('contact ratio decreases with q squared',
         sp.diff(ratio_squared,x)-3*y*y*(1-x)**2*(1-y)/(y-x)**4)
    zero('contact ratio decreases with n squared',
         sp.diff(ratio_squared,y)+y*(1-x)**3*(y+2*x)/(y-x)**4)
    zero('uniform T at least n R identity',
         (y-x)-y*(1-x)-x*(y-1))
    endpoint_ratio = F(32*841**2,713**3)
    check('contact ratio exact outer corner',
          ratio_squared.subs({x:sp.Rational(1,2),y:sp.Rational(841,256)})==sp.Rational(endpoint_ratio.numerator,endpoint_ratio.denominator))
    check('contact ratio lower floor squared', endpoint_ratio>F(6,25)**2)
    check('index excess reciprocal square-root bound', F(69,100)>F(4,5)**2)
    btcap=1+F(5,7)*F(13,50)/F(109,100)
    check('correlated B over T cap',btcap==F(893,763))
    ccap=btcap*(F(13,50)*F(4,3)+F(11,32))
    check('contact C bound',ccap==F(1479701,1831200)<F(13,16))
    dcap=F(13,50)*F(19,25)+F(13,50)**2*F(5,4)*F(5,7)**3
    check('contact D bound',dcap==F(783393,3430000)<F(23,100))

    # Whole native geometry rectangle, never optical positions or samples.
    q1=sp.Rational(285,32)
    q2=sp.Rational(11,8)*q1+g+2
    q3=sp.Rational(11,8)*q2+g+2
    check('initial full signed-source position cap',5+6*F(15,32)==F(125,16))
    zero('first contact position majorant',q1-sp.Rational(125,16)-3*sp.Rational(7,16)/sp.Rational(6,5))
    check('later plate displacement cap',3*F(5,7)/F(109,100)==F(1500,763)<2)
    h,V,Dcap,Ccap=sp.Rational(48,29),sp.Rational(7,20),sp.Rational(23,100),sp.Rational(13,16)
    A2=h+d-Dcap*q3
    B2=g+V*A2-Dcap*q2
    A1=h+B2
    levers=[g+V*A1-Ccap*q1,g+V*A2-Ccap*q2,d-Ccap*q3]
    floors=[sp.Rational(1,160),sp.Rational(9,100),sp.Rational(7,100)]
    corners=list(product((50,200),(2,15)))
    corner_values={}
    for name,expression in [('third backward numerator',d-Dcap*q3),('second backward numerator',B2)]:
        check(f'{name} affine geometry dependence',sp.Poly(expression,d,g).total_degree()<=1)
        values=[expression.subs({d:dd,g:gg}) for dd,gg in corners]
        check(f'{name} positive before dividing by H',min(values)>0)
        corner_values[name]=[str(z) for z in values]
    minima=[]
    for i,(ell,floor) in enumerate(zip(levers,floors)):
        check(f'lever {i+1} affine geometry dependence',sp.Poly(ell,d,g).total_degree()<=1)
        values=[(ell-d*floor).subs({d:dd,g:gg}) for dd,gg in corners]
        for k,value in enumerate(values):
            check(f'lever {i+1} normalized positive remainder corner {k}',value>0)
        minima.append(str(min(values)))
    check('reported lever minima exact',minima==['19828537/2375680000','25085063/118784000','463/32768'])
    eta=F(3,10)/btcap
    check('root-free eta floor',eta==F(2289,8930))
    ratios=[eta*F(int(f.p),int(f.q))*F(8,11)**i for i,f in enumerate(floors)]
    for i,ratio in enumerate(ratios):
        check(f'wedge response ratio {i+1} exceeds common floor',ratio>F(1,625))
    check('reported individual response floors',list(map(str,ratios))==['2289/1428800','20601/1227875','128184/13506625'])
    m_floor=F(7,10)/btcap
    check('single-prism source gain floor',m_floor==F(5341,8930))
    check('three-prism source gain floor',m_floor**3==F(152358866821,712121957000)>F(1,5))

    # Reconstruct generic chain-rule lever identities, all arguments free.
    mm,vv,ell,pos,dc,cc,lam,gp,et,plate=sp.symbols('M v ell pos D C Lambda G eta plate',nonzero=True)
    H=mm**2*vv**3
    ma,ms,fsym=-dc/(mm*vv**3),-cc*et/(mm*vv**3),et/mm
    pa=ma*pos+mm*plate+ell/(mm*vv**3)
    zero('backward lever chain rule',(pa+lam/mm)/mm-(plate+(ell-pos*dc+vv**3*lam)/H))
    ps=ms*pos+ell*fsym/vv**3
    zero('normalized wedge response chain rule',(ps+lam*fsym)/(gp*mm)-et*(ell+vv**3*lam-pos*cc)/(gp*H))

    # Explicitly nonoptical secant algebra: no source observations are assigned.
    # Arbitrary positive quadrature factors model only the exact weighted-average
    # algebra in (14), not values or numerical approximations of an optical map.
    tau=F(1,8)
    weights=[F(1,5),F(3,10),F(1,2)]
    gains=[F(1,4),F(2,5),F(3,7)]
    rrows=[[F(1,500),F(1,300),F(1,200)],
           [F(1,400),F(1,350),F(1,180)],
           [F(1,600),F(1,250),F(1,150)]]
    gainbar=sum(w*gg for w,gg in zip(weights,gains))
    rbar=[sum(weights[k]*gains[k]*rrows[k][j] for k in range(3))/gainbar for j in range(3)]
    check('generic quadrature normalized weights',sum(weights)==1)
    check('generic weighted gain keeps floor',gainbar>F(1,5))
    check('generic weighted ratios keep floor',min(rbar)>F(1,625))
    for signs in product((-1,1),repeat=3):
        inc=[F(signs[j]*(j+1),9) for j in range(3)]
        for p_inc in (-F(1,7),F(0),F(2,9)):
            orientation=1 if p_inc>=0 else -1
            rotor=[orientation*signs[j]*tau for j in range(3)]
            bracket=p_inc+sum(rotor[j]*inc[j]*rbar[j] for j in range(3))
            direct=sum(weights[k]*gains[k]*(p_inc+sum(rotor[j]*inc[j]*rrows[k][j] for j in range(3))) for k in range(3))
            check(f'generic exact shared-gain endpoint {signs} {p_inc}',direct==gainbar*bracket)
            check(f'generic orthant lower inequality {signs} {p_inc}',
                  abs(direct)>=F(1,5)*(abs(p_inc)+tau*sum(map(abs,inc))/625))
    check('zero wedge increment retains source comparison',gainbar*F(2,9)>=F(1,5)*F(2,9))

    # A free nonoptical polynomial can turn outside the band while satisfying
    # the band-only derivative premise; the theorem must not require global F'>0.
    generic=t*(3-t*t)
    zero('generic output-band derivative',sp.diff(generic,t)-3*(1-t*t))
    check('generic outside-band negative derivative exists',sp.diff(generic,t).subs(t,sp.Rational(3,2))<0)
    check('generic outer positive-side minimum stays outside band',generic.subs(t,sp.Rational(3,2))==sp.Rational(9,8)>1)
    check('generic odd band handles both signs',sp.expand(generic.subs(t,-t)+generic)==0)
    check('degree inverse sine conversion constant',F(180,1)/3/F(24,25)==F(125,2))
    check('sign-design native distance noise conversion',F(125,2)*625*5*2/(50*F(1,8))==62500)

    paths=[
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'experiments/fifteen_degree_response_v15_2026_09_27.py',
        'paper/QUANTITATIVE_ADMISSIBILITY_CHART_2026_09_23.md',
        'paper/WIDE_ANGLE_OPERATOR_ATTACK_2026_09_27.md',
        'paper/EXACT_PRISM_INVERSE_2026_09_23.md',
        'paper/EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
    ]
    report={
        'status':'PASS','checks':len(checks),'check_names':checks,
        'scope':'Free identities, native-domain rational envelopes and generic secant algebra only.',
        'optical_states':0,'optical_records':0,'optical_expression_evaluations':0,
        'optical_derivative_boxes':0,'optical_forward_calls':0,'optical_observations_instantiated':0,
        'native_wedge_cap_degrees':15,'all_three_common_root_square_margin':'1/2',
        'last_wedge_band_ratio':'6965/5662','last_wedge_all_strict_transmission_scope':True,
        'last_wedge_exact_sign_criterion':'d*J-F*K>0',
        'contact_C_cap':'13/16','contact_D_cap':'23/100',
        'normalized_lever_floors':['1/160','9/100','7/100'],
        'lever_positive_remainder_minima':minima,
        'response_ratio_floors':list(map(str,ratios)),'common_response_ratio_floor':'1/625',
        'source_gain_floor':'1/5','exact_source_gain_floor':str(m_floor**3),
        'ordered_row_common_margin_preserved':True,
        'sign_coverage_conditional_inner_injectivity_proved':True,
        'supplied_outer_coordinate_count':13,'all_transmitted_fifteen_degree_inverse_proved':False,
        'full18_identifiability_or_recovery_proved':False,'algorithm_executed':False,
        'bernstein_coefficients':bernstein,'backward_corner_values':corner_values,
        'sources':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
    }
    destination=ROOT/'experiments/results/universal_attack_2026_09_27/fifteen_degree_response_v15.json'
    destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(checks),'report':str(destination)}))


if __name__=='__main__':
    main()
