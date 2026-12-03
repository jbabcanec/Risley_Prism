"""Free symbolic identities and exact scalar envelopes; no optical API imports.

No optical state, record, rotor, numerical expression or derivative box is run.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def zero(name, expression):
        check(name, sp.cancel(expression) == 0)

    # Free rotated coordinates, constrained only by two unit-circle identities.
    c, q, s, R, T = sp.symbols('c q s R T')
    circles = sp.groebner([c*c+s*s-1, q*q+R*R-1], c, q, s, R, T)

    def circle_zero(name, expression):
        numerator = sp.fraction(sp.cancel(expression))[0]
        check(name, circles.reduce(sp.expand(numerator))[1] == 0)

    a, B = q*c-T*s, q*s+T*c
    b, v = q*c-R*s, q*s+R*c
    delta, n2 = T-R, T*T+q*q
    M, fs = B*R/(v*T), v*delta/(c*R)
    K = s+q*R*v/T
    Jc = c+q*R*b/T
    Jd = c-b*s*n2*R*R/(B*T*T)
    La = s*(n2/(B*B*T)-T/(B*R*R*v))
    Ls = -delta*K/(c*R*R*v)
    D = s*delta*(c/T+q*q*v*(T+R)/T**3)
    C = B*K/T
    ga, gs = T*Jd/(B*v*R*R), delta*Jc/(c*R*R*v)
    circle_zero('entry rotation preserves glass energy', a*a+B*B-n2)
    circle_zero('exit rotation preserves unit direction', b*b+v*v-1)
    circle_zero('direction increment identity', b-a-s*delta)
    circle_zero('convex direction identity', (q-b)*(1+c)-s*(R+v))
    circle_zero('reciprocal gain positive-factor identity', 1/M-(c-a*s/B)*(c+q*s/R))
    old_La = -a/(B*B)-q*T/(B*R*R)+b*T/(B*R*v)+q/(B*T)
    old_Ls = -q*T/(c*R*R)+b*delta/(c*R*v)+q/(c*T)
    circle_zero('incoming logarithmic gain identity', old_La-La)
    circle_zero('wedge logarithmic gain identity', old_Ls-Ls)
    circle_zero('incoming contact logarithmic identity', La+D/(M*M*v**3))
    circle_zero('wedge contact logarithmic identity', Ls+fs*C/(M*v**3))
    circle_zero('incoming output cancellation', 1+(b/v)*D/M-v*Jd/R)
    circle_zero('wedge output cancellation', 1+(b/v)*C/M-v*Jc/R)
    circle_zero('incoming source-free intercept', ga-(1+(b/v)*D/M)/(M*v**3))
    circle_zero('wedge source-free intercept', gs-fs*(1+(b/v)*C/M)/v**3)
    circle_zero('wedge response correlated vertical denominator', fs-delta*(1+q*s/(c*R)))

    # Eliminate a free contact position before taking any absolute values.
    Z, mm, Q, ell, tt, out, W, vv, cc, dd, ff, ll, ww, J = sp.symbols(
        'Z M Q ell tangent F W v C D fs l w J', nonzero=True)
    Fexpr = Z*(mm*Q+ell*tt)+W
    la, ls = -dd/(mm*mm*vv**3), -ff*cc/(mm*vv**3)
    gamma_a = (1+tt*dd/mm)/(mm*vv**3)
    gamma_s = ff*(1+tt*cc/mm)/vv**3
    original_a = Z*mm*J+Z*(ell-Q*dd)/(mm*vv**3)+(ll*Fexpr+ww)/mm
    affine_a = (la+ll/mm)*Fexpr+Z*mm*J+Z*ell*gamma_a-la*W+ww/mm
    zero('complete backward adjoint affine recurrence', original_a-affine_a)
    original_s = ff*(Z*(ell-Q*cc)/vv**3+ll*Fexpr+ww)
    affine_s = (ls+ff*ll)*Fexpr+Z*ell*gamma_s-ls*W+ff*ww
    zero('complete wedge output-affine recurrence', original_s-affine_s)
    zero('exact contact recovery', (out-Z*ell*tt-W)/(Z*mm)-Q - (out-Fexpr)/(Z*mm))
    p0 = sp.symbols('source_position')
    zero('intercept contains no free source position', sp.diff(Z*ell*gamma_s-ls*W+ff*ww, p0))

    check('native binary64 glass retained by outward constants', F(1.3) >= F(13, 10) and F(1.8) < F(29, 16))
    check('native face cosine lower bound', 1-F(13,50)**2 > F(24,25)**2)
    check('glass and rotated longitudinal roots exceed24/25', F(13,10)**2-F(3,4) > F(24,25)**2)
    check('sqrt3over2 below7over8', F(3,4) < F(7,8)**2)
    check('positive forward factor prior to transmission', F(24,25)*F(4,5)-F(13,50) == F(127,250) > 0)
    check('Delta eleven tenths comparison', F(11,10)**2+F(11,10) > F(585,256))
    check('index square difference cap', F(29,16)**2-1 == F(585,256))
    factor = F(475,384)
    check('incoming reciprocal factor', 1+F(7,8)*F(13,50)/F(24,25) == factor)
    check('outgoing reciprocal factor', 1+F(7,8)*F(13,50)/F(1,2) == F(291,200))
    check('full reciprocal gain cap', factor*F(291,200) == F(1843,1024) < F(9,5))
    check('glass plate derivative cap', F(25,8)*(1+F(175,192)**2) < 6)
    check('incoming logarithmic gain cap keeps subtraction', F(13,50)*(F(475,48)-F(16,29)) < F(49,20))
    check('positive incoming cancellation coefficient', F(24,25)-F(7,8)*F(13,50)/F(24,25) > 0)
    check('incoming cancellation upper coefficient', 1+F(7,8)*F(13,50)/F(24,25) == factor)
    x = sp.symbols('x')
    zero('ratio square completion', sp.Rational(2209,10000)*(sp.Rational(69,100)+x)-x*(1-x)
         -(x-sp.Rational(7791,20000))**2-sp.Rational(268719,400000000))
    check('ratio square remainder positive', F(268719,400000000) > 0)
    check('first output direction cap', F(7,16)+F(13,50)*F(11,10) == F(1447,2000))
    check('first vertical cap', 1-F(1447,2000)**2 > F(69,100)**2)

    U, u, l = F(11,8), F(9,5), F(49,20)
    f = F(11,10)*(1+F(91,192))
    pref = F(11,10)/(F(24,25)*F(1,4)*F(1,2))
    pref1 = F(11,10)/(F(24,25)*F(1,4)*F(69,100))
    k, j = F(2831,4000), F(1129,800)
    aa, hh, ha = pref*k, pref*j, 8*factor**2
    a1, h1 = pref1*k, pref1*(1+F(47,100)*F(1447,2000))
    check('correlated wedge derivative cap', f == F(3113,1920))
    check('common prefactor', pref == F(55,6))
    check('first prefactor', pref1 == F(1375,207))
    check('Jc coefficient', j == 1+F(47,100)*F(7,8))
    check('local loggain coefficient', aa == F(31141,4800))
    check('local wedge intercept coefficient', hh == F(12419,960))
    check('local direction intercept coefficient', ha == F(225625,18432))
    check('first loggain coefficient', a1 == F(31141,6624))
    check('first Jc coefficient', h1 == pref1*F(268009,200000))
    check('normalized plate offset', 3*F(7,8)/(F(24,25)*50) == F(7,128))
    check('slope upper root comparison', 3 < F(7,4)**2)
    check('native shared-gap ratio', F(15,50) == F(3,10))
    W2 = U*F(7,128)+F(7,4)
    W1 = U**2*F(7,128)+U*F(21,40)+W2
    e2 = F(33,200)+ha
    e1 = U*(F(33,200)+F(3,10)*ha)+l*W2+u*e2
    check('second downstream offset', W2 == F(1869,1024))
    check('first downstream offset', W1 == F(108563,40960))
    check('normalized plate derivative', U*6/50 == F(33,200))
    check('second angular intercept', e2 == F(5716657,460800))
    check('first angular intercept', e1 == F(394182851,12288000))
    A = (a1+f*l*(1+u), aa+f*l, aa)
    Bcap = (U**2*F(3,10)*h1+a1*W1+f*e1, U*F(3,10)*hh+aa*W2+f*e2, hh)
    Aexact = (F(104816371,6624000),F(80333,7680),F(31141,4800))
    Bexact = (F(4191580905941,60293120000),F(32993615501,884736000),F(12419,960))
    Ar, Br = (F(16),F(21,2),F(13,2)),(F(70),F(75,2),F(13))
    small = (F(498,7),F(153,4),F(377,28))
    for i in range(3):
        check(f'coefficient {i+1} exact A envelope', A[i] == Aexact[i])
        check(f'coefficient {i+1} exact B envelope', Bcap[i] == Bexact[i])
        check(f'coefficient {i+1} strict rounded A', A[i] < Ar[i])
        check(f'coefficient {i+1} strict rounded B', Bcap[i] < Br[i])
        check(f'coefficient {i+1} small output specialization', Ar[i]/14+Br[i] == small[i])
        check(f'coefficient {i+1} improves new unconditional small-band bound', small[i] < (93,50,24)[i])

    # The suffix bounds are affine in 1/d and g/d with nonnegative coefficients.
    # This free symbolic check justifies a common complete native geometry box.
    rd, rg = sp.symbols('inverse_distance gap_over_distance', nonnegative=True)
    rat = lambda z: sp.Rational(z.numerator,z.denominator)
    plate = sp.Rational(175,64)*rd
    w2poly = rat(U)*plate+sp.Rational(7,4)
    w1poly = rat(U)**2*plate+rat(U)*sp.Rational(7,4)*rg+w2poly
    e2poly = rat(U)*6*rd+rat(ha)
    e1poly = rat(U)*(rat(U)*6*rd+rg*rat(ha))+rat(l)*w2poly+rat(u)*e2poly
    for name, expr, cap in [('W2',w2poly,W2),('W1',w1poly,W1),('e2',e2poly,e2),('e1',e1poly,e1)]:
        check(name+' nonnegative complete geometry coefficients', all(z>=0 for z in sp.Poly(expr,rd,rg).coeffs()))
        zero(name+' complete geometry maximum', expr.subs({rd:sp.Rational(1,50),rg:sp.Rational(3,10)})-rat(cap))

    paths = [
        'paper/OUTPUT_CONDITIONED_RESPONSE_V21_2026_09_27.md',
        'experiments/output_conditioned_response_v21_2026_09_27.py',
        'paper/QUARTER_MARGIN_TRANSPORT_V21_2026_09_27.md',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
        'paper/ROW_COUPLING_V20_2026_09_27.md',
    ]
    report = {
        'status':'PASS', 'checks':len(checks), 'check_names':checks,
        'scope':'free symbolic identities and rational all-domain envelopes only',
        'optical_states':0,'optical_records':0,'optical_expression_evaluations':0,
        'optical_derivative_boxes':0,'optical_forward_calls':0,
        'optical_rotor_evaluations':0,'physical_rotor_numerical_evaluations':0,'optical_contractor_calls':0,
        'A':[str(z) for z in Ar], 'B':[str(z) for z in Br],
        'exact_A':[str(z) for z in A], 'exact_B':[str(z) for z in Bcap],
        'small_output_caps':[str(z) for z in small],
        'source_position_eliminated':True,'joint_inverse_proved':False,
        'actual_optical_exclusion_proved':False,'physical_existence_proved':False,'full18_recovery_proved':False,
        'all18_native_unknowns_retained':True,'connecting_quarter_path_required':True,
        'sources':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
    }
    target = ROOT/'experiments/results/universal_attack_2026_09_27/output_conditioned_response_v21.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'checks':len(checks),'report':str(target)},indent=2))


if __name__ == '__main__':
    main()
