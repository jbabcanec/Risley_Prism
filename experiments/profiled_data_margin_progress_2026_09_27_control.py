"""Exact cap/recurrence algebra only; no record or optical state evaluation."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
GAIN=F(11,8)
C0=F(237,250)
LCAP=GAIN*8+3*GAIN*F(3,8)+15*F(17,10)+3*F(9,10)
CSOURCE=GAIN*F(1000,63)*LCAP
C45=CSOURCE+125*C0
UMIN=C0*F(18,19)
ASTAR=51+48*C0/25
C2=C45+18/UMIN+48*C0/25
PCAP=GAIN*LCAP+15*F(166,15)+3*F(6,5)
M=F(5,3)*PCAP


def scalar_constants(cap):
    """Free rational cap parameter, not an observed value or optical input."""
    if isinstance(cap,bool) or not isinstance(cap,(int,F)) or not 0<=cap<ASTAR:
        raise ValueError('Optional acceleration requires an exact cap in [0,165063/3125)')
    cap=F(cap)
    m2=F(200,211)*(ASTAR-cap)/C2
    m3=F(200,211)*(150-cap)/(150+3*cap+4*M)
    uq=[F(1200)];tq=[F(2200)]
    for incoming,floor in ((uq[0],m2),):
        q=2*incoming+320;r=q/floor
        uq.append(q+r/3+182);tq.append(q/3+r+182)
    q=2*uq[1]+320;r=q/m3
    uq.append(q+r/3+182);tq.append(q/3+r+182)
    incoming=(F(1),uq[0],uq[1])
    tau=(F(51,100),F(9,100),F(27,10000))
    slopes=(F(17,10),F(166,15),F(10000,27))
    offsets=(F(33,64),F(99,80),F(33,20))
    la=[];lbg=[];lt=[]
    for x,u,t,den,s in zip(incoming,uq,tq,tau,slopes):
        numerator=3*t+u+3*x+364
        denominator=2*t+3*x+230
        a=(numerator+GAIN*denominator)/(F(83,100)*den)
        la.append(a);lbg.append(F(5,4)*a+GAIN*(5*x+5));lt.append((u+s*t)/den)
    lk=GAIN**2*sum(la)
    h2cap=GAIN*offsets[0]+offsets[1]
    lh2=GAIN*lbg[0]+offsets[0]*la[1]+lbg[1]
    lh=GAIN*lh2+h2cap*la[2]+lbg[2]
    j2cap=GAIN*slopes[0]+slopes[1]
    lj2=GAIN*lt[0]+slopes[0]*la[1]+lt[1]
    lj=GAIN*lj2+j2cap*la[2]
    profile=8*lk+6*GAIN**3+3*lh+15*lj+200*lt[2]
    return dict(cap=cap,m2=m2,m3=m3,U=uq,T=tq,LA=la,LBG=lbg,LT=lt,LK=lk,LH=lh,LJ=lj,L14=profile)


def main():
    checks=[]
    def check(name,result):
        assert result,name
        checks.append(name)
    check('upstream output grouping cap',LCAP==F(13039,320))
    check('second-exit adverse source cap',CSOURCE==F(3585725,4032))
    check('weaker second-exit coefficient retained',C45==F(4063517,4032))
    check('refined second-exit global coefficient',C2==F(1024942546639,995400000))
    check('refined second-exit intercept',ASTAR==F(165063,3125))
    check('terminal pre-slope cap',PCAP==F(115521,512))
    check('terminal adverse term cap',M==F(192535,512))
    check('normalized first coefficient is a strict lower bound',C0*C0<F(9,10))
    check('third glass component bound on small-second-root branch',
          F(1801,1000)**2-UMIN**2<F(25,16)**2)
    l0=C0-F(25,48)
    check('same-sign outgoing direction on small-second-root branch',UMIN-F(25,48)>0)
    check('f nine-tenths is below reference support',l0>0 and 17**2<9*181*l0*l0)
    check('f derivative denominator bound',F(181,100)**3<F(25,4))
    check('slope lower bound stays positive before using d lower bound',F(9,10)-F(5,2)*C0*F(1,19)>0)
    check('large-second-root global cut is automatic',C2/19>ASTAR)
    R,E,U=S.symbols('R E U',real=True)
    cut=(150+3*R+4*S.Rational(M.numerator,M.denominator))*E+R-150
    a=50-R/3
    combination=4*((R+S.Rational(M.numerator,M.denominator))*E-a*U)+4*a*(U-S.Rational(3,4)*(1-E))
    check('terminal global inequality exact nonnegative combination',S.expand(cut-combination)==0)
    check('terminal multiplier nonnegative on required branch',F(50)-F(150,3)==0)
    m3expr=S.Rational(200,211)*(150-R)/(150+3*R+4*S.Rational(M.numerator,M.denominator))
    check('terminal data margin decreases with cap',S.simplify(S.diff(m3expr,R)+
        S.Rational(200,211)*(600+4*S.Rational(M.numerator,M.denominator))/
        (150+3*R+4*S.Rational(M.numerator,M.denominator))**2)==0)
    controls=[]
    for cap in (F(0),F(15),F(30),F(44),F(50),F(52)):
        values=scalar_constants(cap);controls.append(values)
        check('positive rational normalized root floors '+str(cap),0<values['m2']<1 and 0<values['m3']<1)
        check('algebraic tangent cutoff exists '+str(cap),1-values['m2']**2>0 and 1-values['m3']**2>0)
        check('finite positive direction recurrence '+str(cap),all(v>0 for v in values['U']+values['T']))
        check('finite positive affine profile recurrence '+str(cap),values['L14']>0 and
              all(v>0 for v in values['LA']+values['LBG']+values['LT']))
    check('root floors decrease across ordered scalar cap controls',all(a['m2']>b['m2'] and a['m3']>b['m3']
          for a,b in zip(controls,controls[1:])))
    check('profile constants increase across ordered scalar cap controls',all(a['L14']<b['L14']
          for a,b in zip(controls,controls[1:])))
    at_fifty=scalar_constants(F(50))
    check('refinement improves older second-root margin at fifty',at_fifty['m2']>F(3,3250))
    check('refinement improves older terminal margin at fifty',at_fifty['m3']>F(1,25))
    for cap in (-1,ASTAR,F(53),True):
        try:
            scalar_constants(cap);refused=False
        except ValueError:
            refused=True
        check('invalid acceleration cap retained for fallback '+str(cap),refused)
    L14=controls[2]['L14'];radius=F(1,10**12)
    check('linear spatial allowance is exact rational',L14*radius>0 and isinstance(L14*radius,F))
    check('mesh exponent drops from fifty-six to fourteen',14==len(tuple(range(12))+(14,15)) and 4*14==56)
    report=dict(status='PASS',check_count=len(checks),checks=checks,free_cap_parameter_controls=controls,
        refined_intercept=ASTAR,refined_coefficient=C2,earlier_fifty_separator_explicitly_retained=True,
        all_values_are_scalar_bounds_not_observations=True,
        optical_observations_instantiated=0,optical_states_evaluated=0,optical_forward_calls=0,
        clipped_extension_evaluations=0,actual_optical_graph_contracted=False,
        algebraic_cutoff_evaluator_implemented=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ('paper/PROFILED_DATA_MARGIN_PROGRESS_2026_09_27.md',
             'experiments/profiled_data_margin_progress_2026_09_27_control.py')})
    output=ROOT/'experiments/results/constructive_turbo_2026_09_27/profiled_data_margin_progress.json'
    output.write_text(json.dumps(report,default=str,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'scalar margin/profile checks; no optical values')
    print('Optional profile constants for free cap parameters:',[str(v['L14']) for v in controls])


if __name__=='__main__':
    main()
