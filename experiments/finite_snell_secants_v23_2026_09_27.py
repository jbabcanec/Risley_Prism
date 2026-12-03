"""Free identities and unrelated affine-transfer controls; no optical APIs."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sympy as S

ROOT = Path(__file__).resolve().parents[1]
NAMES = []


def check(name, condition):
    assert name not in NAMES and condition, name
    NAMES.append(name)


def zero(name, expression):
    check(name, S.cancel(expression) == 0)


def add(x, y):
    return tuple(a+b for a, b in zip(x, y))


def scale(c, x):
    return tuple(c*a for a in x)


def affine_step(x, gain, glass_shift, slope, axis_column):
    y = list(scale(gain, x))
    y[0] += gain*glass_shift
    y[axis_column] += slope
    return tuple(y)


def paired_step(mean, diff, gm, gd, hm, hd, tm, td, column):
    a = list(mean); a[0] += hm
    b = list(diff); b[0] += hd
    newmean = list(add(scale(gm, a), scale(gd/4, b)))
    newdiff = list(add(scale(gm, b), scale(gd, a)))
    newmean[column] += tm
    newdiff[column] += td
    return tuple(newmean), tuple(newdiff)


def main():
    # All symbols below are free algebraic variables, never optical values.
    a, B, s, c, q, R, T, b, v, da, ds = S.symbols(
        'a B s c q R T b v da ds', nonzero=True)
    alpha, sigma = a/B, s/c
    dB, dc = -alpha*da, -sigma*ds
    tstar, vstar = B*c-a*s, R*c+q*s
    dq = S.expand(c*da+a*dc+s*dB+B*ds)
    qa, qs = tstar/B, tstar/c
    zero('shared-root-sum Snell secant', dq-qa*da-qs*ds)
    dR = -q*dq/R
    db = S.expand(c*dq+q*dc-s*dR-R*ds)
    U, V = vstar*tstar/(R*B), vstar*(tstar-R)/(R*c)
    zero('outgoing angular secant', db-U*da-V*ds)
    zero('common Snell coefficient factor', qa*B-qs*c)
    # Direct endpoint product expansion proves the finite correction.
    meanT = ((B+dB/2)*(c+dc/2)-(a+da/2)*(s+ds/2)
             +(B-dB/2)*(c-dc/2)-(a-da/2)*(s-ds/2))/2
    zero('mean T versus Tstar correction',
         tstar-meanT-(1-alpha*sigma)*da*ds/4)
    # Difference of equal squared radii, independently of any root evaluator.
    zero('glass root squared-radius cancellation', 2*B*dB+2*a*da)
    zero('face root squared-radius cancellation', 2*c*dc+2*s*ds)
    zero('exit root squared-radius cancellation', 2*R*dR+2*q*dq)
    dT = -q*dq/T
    zero('internal root squared-radius cancellation', 2*T*dT+2*q*dq)
    dbfree = S.symbols('dbfree')
    dvfree = -b*dbfree/v
    zero('air root squared-radius cancellation', 2*v*dvfree+2*b*dbfree)

    # Inverse rotation identities do not require a physical numerical state.
    aa, BB = q*c-T*s, q*s+T*c
    bb, vv = q*c-R*s, q*s+R*c
    zero('inverse rotation glass-to-air vertical change', BB-vv-c*(T-R))
    zero('inverse rotation deflection factor', bb-aa-s*(T-R))
    zero('source gain-deflection identity', vv*T-BB*R-q*(bb-aa))

    # Symmetric quotient rule in independent endpoint variables.
    mm, dm, DD, dD, nn, dn = S.symbols('mm dm DD dD nn dn')
    zero('symmetric product difference',
         (mm+dm/2)*(DD+dD/2)-(mm-dm/2)*(DD-dD/2)
         -DD*dm-mm*dD)
    zero('symmetric product mean correction',
         ((mm+dm/2)*(DD+dD/2)+(mm-dm/2)*(DD-dD/2))/2
         -mm*DD-dm*dD/4)
    e = S.symbols('e')
    gammaq = e+(1-mm)*v*q/T
    gammab = q+(1-mm)*T*b/v
    dqfree = S.symbols('dqfree')
    dden = -v*q*dqfree/T+T*dvfree
    ddef = q*(dbfree-da)+e*dqfree
    zero('gain quotient rationalization',
         -ddef+(1-mm)*dden-(q*da-gammaq*dqfree-gammab*dbfree))
    ma = (q-gammaq*qa-gammab*U)/DD
    ms = -(gammaq*qs+gammab*V)/DD
    zero('gain two-input secant',
         ma*da+ms*ds-(q*da-gammaq*dq-gammab*db)/DD)

    H = (B*B+a*a)/(B*(B+dB/2)*(B-dB/2))
    zero('glass slope rationalized difference',
         (a+da/2)/(B+dB/2)-(a-da/2)/(B-dB/2)-H*da)
    L = (v*v+b*b)/(v*(v+dvfree/2)*(v-dvfree/2))
    zero('air slope rationalized difference',
         (b+dbfree/2)/(v+dvfree/2)-(b-dbfree/2)/(v-dvfree/2)-L*dbfree)
    PP, dP, QQ, ell, HH, LL = S.symbols('PP dP QQ ell HH LL')
    maf,msf,Uf,Vf=S.symbols('maf msf Uf Vf')
    Ea = 3*mm*HH+QQ*maf+ell*LL*Uf
    Es = QQ*msf+ell*LL*Vf
    zero('complete local position secant',
         mm*(dP+3*HH*da)+QQ*(maf*da+msf*ds)+ell*LL*(Uf*da+Vf*ds)
         -mm*dP-Ea*da-Es*ds)

    # Three independent abstract triangular maps: no optical assignments.
    M = S.symbols('M1:4'); A = S.symbols('E1:4'); C = S.symbols('H1:4')
    Uv = S.symbols('U1:4'); Vv = S.symbols('V1:4'); ds3 = S.symbols('z1:4')
    dp, dx = S.Integer(0), S.Integer(0)
    for i in range(3):
        dp, dx = M[i]*dp+A[i]*dx+C[i]*ds3[i], Uv[i]*dx+Vv[i]*ds3[i]
    Z, E = S.Integer(1), S.Integer(0); coeff = [None]*3
    for i in reversed(range(3)):
        coeff[i] = Z*C[i]+E*Vv[i]
        Z, E = Z*M[i], Z*A[i]+E*Uv[i]
    zero('three-stage adjoint coefficient identity', dp-sum(coeff[i]*ds3[i] for i in range(3)))
    zero('three-stage positive angular expansion',
         dx-Vv[0]*Uv[1]*Uv[2]*ds3[0]-Vv[1]*Uv[2]*ds3[1]-Vv[2]*ds3[2])
    zero('duplicate faces yield exact position equality', dp.subs(dict.fromkeys(ds3, 0)))

    # Exact scalar inequalities, not evaluations of an optical expression.
    correction = (1+F(13,20)*F(13,48))*F(71,100)*F(13,50)
    check('finite T correction exact fraction', correction == F(1042067,4800000))
    check('finite T correction below eleven fiftieths', correction < F(11,50))
    check('mean material contrast lower includes closed glass endpoint', F(13,10)-1 == F(3,10))
    check('half-margin Delta upper via positive-square comparison', 1+2*F(70,99) > F(585,256))
    check('Tstar contrast lower', F(3,10)-F(11,50) == F(2,25))
    check('Tstar contrast upper', 1+F(11,50) == F(61,50))
    check('vstar lower reserve', F(24,25)*F(70,99)-F(71,100)*F(13,50)>F(49,100))
    check('glass root lower native half margin', F(13,10)**2-F(1,2)>F(109,100)**2)
    check('sine glass ratio half margin', F(1,2)<F(13,20)**2*(F(13,10)**2-F(1,2)))
    check('face sine over cosine', F(13,50)/F(24,25)==F(13,48))
    check('angular U lower', F(49,100)*F(16,29)*F(27,25)>F(29,100))
    check('angular U upper', F(99,70)*F(1169,1000)<F(5,3))
    check('angular V lower', F(49,100)*F(2,25)>F(3,80))
    check('angular V upper', F(61,50)*F(165,112)==F(2013,1120)<F(9,5))

    # General-beam, baseline-compensated formal jet: no slice is observed.
    ng, rootB, vv0, aa0, Q0, Aj, dg, Lj = S.symbols('n rootB v0 a0 Q0 Aj dg Lj', positive=True)
    jet = (rootB-vv0)*(Aj-aa0*Q0/(vv0*rootB))
    zero('own-glass derivative along fixed baseline',
         S.diff(jet,rootB)*ng/rootB-(ng/rootB)*(Aj-aa0*Q0/rootB**2))
    t, B0, downstream, downstream_plate = S.symbols('t B0 downstream downstream_plate')
    distance, gap, jfactor = S.symbols('distance gap jfactor')
    lever = distance+jfactor*gap
    Qj = B0-lever*aa0/vv0-downstream_plate
    Ajj = lever/vv0**3+downstream
    jetj = (rootB-vv0)*(Ajj-aa0*Qj/(vv0*rootB))
    zero('gap derivative along fixed baseline',
         S.diff(jetj,gap)-jfactor*(rootB-vv0)*(1/vv0**3+aa0**2/(vv0**2*rootB)))
    zero('terminal gap independence after source compensation',S.diff(jetj,gap).subs(jfactor,0))
    check('flat contact bound retains signed source',
          5+36*F(15,32)+9*F(7,16)*F(5,6)==F(805,32))
    check('flat contact normalized bound',F(805,32)/50==F(161,320))
    own = 1-F(7,16)*F(161,320)*F(25,36)
    check('own-material derivative lower exact fraction', own==F(156145,184320))
    check('own-material derivative uniform floor',own>F(4,5))
    check('native flat glass lower',F(13,10)**2-F(7,16)**2>F(6,5)**2)
    zero('flat normal-incidence predecessor retained',jetj.subs({aa0:0,vv0:1})-(rootB-1)*(lever+downstream))

    # Rational, unrelated affine-transfer algebra. These triples have no
    # optical interpretation, and no targets or observations are constructed.
    cases = (
        ((F(2),F(3),F(5)),(F(7),F(11),F(13))),
        ((F(2,3),F(-4),F(1,5)),(F(3,2),F(7,3),F(-2))),
        ((F(1),F(0),F(-3)),(F(1),F(0),F(-3))),
        ((F(4,7),F(5,9),F(6,11)),(F(9,4),F(-7,5),F(2,3))),
    )
    generic_comparisons = 0
    for case_id, endpoints in enumerate(cases):
        for reverse in (False,True):
            for source_col in (3,4):
                p0=[F(3,7),F(0),F(0),F(0),F(0)];p0[source_col]=F(1)
                lo=hi=tuple(p0); mean=tuple(p0);diff=(F(0),)*5
                for i in range(3):
                    left,right=endpoints if not reverse else endpoints[::-1]
                    gm0,hm0,tm0=left;gp,hp,tp=right
                    # Distinct shared-stage multipliers are generic rationals.
                    gm0+=F(i,11);gp+=F(i,11)
                    hm0+=F(i,13);hp+=F(i,13)
                    tm0-=F(i,17);tp-=F(i,17)
                    col=2 if i<2 else 1
                    lo=affine_step(lo,gm0,hm0,tm0,col)
                    hi=affine_step(hi,gp,hp,tp,col)
                    mean,diff=paired_step(mean,diff,(gp+gm0)/2,gp-gm0,
                                          (hp+hm0)/2,hp-hm0,(tp+tm0)/2,tp-tm0,col)
                    assert mean==scale(F(1,2),add(lo,hi))
                    assert diff==add(hi,scale(F(-1),lo))
                    generic_comparisons+=2
                check(f'generic complete affine pair {case_id}/{int(reverse)}/{source_col}',
                      mean==scale(F(1,2),add(lo,hi)) and diff==add(hi,scale(F(-1),lo)))
    check('generic comparisons inventory',generic_comparisons==96)
    # A product with nonzero changes shows why the mean correction is needed.
    check('discarded mean product correction changes generic result',
          (F(1)*F(2)+F(3)*F(4))/2 != ((F(1)+3)/2)*((F(2)+4)/2))
    # Original-row incidence combines shared error before any norm charge.
    edge_weights=(F(2),F(-1),F(3))
    edges=((0,1),(1,2),(0,2))
    noise=(F(1,3),F(-2,5),F(4,7))  # Explicitly unrelated generic error vector.
    incidence=[F(0)]*3
    for (i,j),weight in zip(edges,edge_weights):
        incidence[i]-=weight;incidence[j]+=weight
    check('generic original-row error identity',
          sum(w*(noise[j]-noise[i]) for (i,j),w in zip(edges,edge_weights))
          ==sum(w*e for w,e in zip(incidence,noise)))
    check('generic deterministic Cauchy support',
          sum(w*e for w,e in zip(incidence,noise))**2
          <=sum(w*w for w in incidence)*sum(e*e for e in noise))

    paths=(
        'paper/FINITE_SNELL_SECANTS_V23_2026_09_27.md',
        'experiments/finite_snell_secants_v23_2026_09_27.py',
        'paper/RAY_TRANSFER_ELIMINATION.md',
        'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md',
        'paper/GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27.md',
        'paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md',
        'paper/CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md',
        'paper/STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md',
        'paper/SOURCE_NORMALIZED_RESPONSE_2026_09_27.md',
        'paper/SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md',
    )
    report=dict(status='PASS',check_count=len(NAMES),check_names=NAMES,
        generic_affine_comparisons=generic_comparisons,
        angular_U_bounds=['29/100','5/3'],angular_V_bounds=['3/80','9/5'],
        own_glass_baseline_compensated_jet_floor_per_distance='4/5',
        both_original_half_margin_rows_required=True,
        intermediate_path_required=False,all18_native_unknowns_retained=True,
        source_compiler_implemented=False,source_binding_verified=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,
        full18_recovery_proved=False,finite_record_jet_readout_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        sources={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/finite_snell_secants_v23.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(NAMES),'generic_affine_comparisons':generic_comparisons,
                      'report':output.relative_to(ROOT).as_posix(),'sha256':sha256(output.read_bytes()).hexdigest()}))


if __name__=='__main__':
    main()
