"""Independent tangent differentiation and scalar envelopes; no optical calls."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    c,q,s,R,T=sp.symbols('c q s R T',nonzero=True)
    xx=(c,q,s,R,T);B=q*s+T*c;a=q*c-T*s;b=q*c-R*s;v=q*s+R*c
    M=B*R/(v*T);delta=T-R;n2=T*T+q*q
    da=(0,T/B,0,-q*T/(B*R),-q/B)
    ds=(-s/c,T/c,1,-q*T/(c*R),-q/c)
    deriv=lambda expression,direction:sum(sp.diff(expression,z)*w for z,w in zip(xx,direction))
    basis=sp.groebner([c*c+s*s-1,q*q+R*R-1],c,q,s,R,T)
    def ident(name,value):
        num=sp.cancel(value).as_numer_denom()[0]
        check(name,basis.reduce(sp.expand(num))[1]==0)
    for label,direction in (('incoming',da),('face',ds)):
        ident(label+' tangent preserves exit unit circle',deriv(q*q+R*R,direction))
        ident(label+' tangent preserves face unit circle',deriv(c*c+s*s,direction))
        ident(label+' tangent preserves glass energy',deriv(n2,direction))
    ident('incoming derivation normalized',deriv(a,da)-1)
    ident('face derivation holds incoming fixed',deriv(a,ds))
    ident('incoming refraction derivative reciprocal M',deriv(b,da)-1/M)
    fs=v*delta/(c*R)
    ident('face refraction derivative',deriv(b,ds)-fs)
    La=s*(n2/(B*B*T)-T/(B*R*R*v));K=s+q*R*v/T
    Ls=-delta*K/(c*R*R*v)
    ident('independent incoming logarithmic differentiation',deriv(M,da)/M-La)
    ident('independent face logarithmic differentiation',deriv(M,ds)/M-Ls)
    Jd=c-b*s*n2*R*R/(B*T*T);Jc=c+q*R*b/T
    ga=(T/B)*Jd/(v*R*R);gs=delta*Jc/(c*R*R*v)
    # Eliminating Q uses d(b/v)=db/v^3, and no pre-expanded contact formula.
    ident('incoming contact eliminated directly',ga-(deriv(b,da)/v**3-La*b/v))
    ident('face contact eliminated directly',gs-(fs/v**3-Ls*b/v))
    D=s*delta*(c/T+q*q*v*(T+R)/T**3)
    ident('incoming logarithmic sign via positive contact',La+D/(M*M*v**3))
    x=sp.symbols('x')
    ratio_poly=sp.Rational(2209,10000)*(sp.Rational(69,100)+x)-x*(1-x)
    check('independent square completion for ratio floor',sp.discriminant(ratio_poly,x)<0 and sp.Poly(ratio_poly,x).LC()>0)
    check('strict preliminary T uses equal scalar envelope',F(24,25)*F(4,5)-F(13,50)==F(127,250))
    check('sharper Delta bound',F(11,10)**2+F(11,10)>F(585,256))
    check('first vertical bound with native incoming beam',1-(F(7,16)+F(13,50)*F(11,10))**2>F(69,100)**2)
    check('logarithmic incoming bound retains subtraction',F(13,50)*(F(475,48)-F(16,29))<F(49,20))
    check('incoming canceled intercept positive lower bracket',F(24,25)-F(7,8)*F(13,50)/F(24,25)>0)
    U,u,l=F(11,8),F(9,5),F(49,20)
    f=F(3113,1920);factor=F(475,384)
    ha=8*factor*factor
    acommon=F(11,10)*F(2831,4000)/(F(24,25)*F(1,4)*F(1,2))
    hcommon=F(11,10)*(1+F(47,100)*F(7,8))/(F(24,25)*F(1,4)*F(1,2))
    a1=acommon*F(50,69)
    h1=F(11,10)*(1+F(47,100)*F(1447,2000))/(F(24,25)*F(1,4)*F(69,100))
    # Independent indexed suffix reconstruction, including the terminal distance.
    W=[None,None,None,F(0)];ee=[None,None,None,F(0)];ll=[None,None,None,F(0)]
    for i in (3,2,1):
        ell=F(1) if i==3 else F(3,10);z=U**(3-i)
        W[i-1]=z*(U*F(7,128)+ell*F(7,4))+W[i]
        ee[i-1]=z*(F(33,200)+ell*ha)+l*W[i]+u*ee[i]
        ll[i-1]=l+u*ll[i]
    A=tuple((a1 if j==1 else acommon)+f*ll[j] for j in (1,2,3))
    Bcap=tuple(U**(3-j)*(F(1) if j==3 else F(3,10))*(h1 if j==1 else hcommon)
               +(a1 if j==1 else acommon)*W[j]+f*ee[j] for j in (1,2,3))
    check('independent full backward output coefficient chain',A==(F(104816371,6624000),F(80333,7680),F(31141,4800)))
    check('independent full backward intercept chain',Bcap==(F(4191580905941,60293120000),F(32993615501,884736000),F(12419,960)))
    Ar=(F(16),F(21,2),F(13,2));Br=(F(70),F(75,2),F(13));C=(93,50,24)
    for i in range(3):
        check('rounded output coefficient '+str(i),A[i]<Ar[i])
        check('rounded forcing coefficient '+str(i),Bcap[i]<Br[i])
        check('unit output band improves unconditional '+str(i),Ar[i]+Br[i]<C[i])
        check('small output band improves unconditional '+str(i),Ar[i]/14+Br[i]<C[i])
    # Free affine suffixes show that deleting source contact is structural.
    src=sp.symbols('source');mm=sp.symbols('m1:4',positive=True);sh=sp.symbols('shift1:4')
    P=src
    for i in range(3):
        P=mm[i]*P+sh[i]
        gain=sp.prod(mm[:i+1])
        remainder=sp.expand(P-gain*src)
        check('free source affine cancellation stage '+str(i+1),sp.diff(remainder,src)==0 and sp.diff(P,src)==gain)
    report_path=ROOT/'experiments/results/universal_attack_2026_09_27/output_conditioned_response_v21.json'
    author=json.loads(report_path.read_text(encoding='utf-8'))
    check('author report records passing original coefficients',author['status']=='PASS' and author['A']==list(map(str,Ar)) and author['B']==list(map(str,Br)))
    check('author source hashes independently replay',all(sha256((ROOT/path).read_bytes()).hexdigest()==expected for path,expected in author['sources'].items()))
    check('author counters and inverse scope retained',author['optical_states']==0 and author['optical_expression_evaluations']==0 and author['joint_inverse_proved'] is False)
    paths=('paper/OUTPUT_CONDITIONED_RESPONSE_V21_2026_09_27.md','experiments/output_conditioned_response_v21_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/output_conditioned_response_v21.json',
        'paper/OUTPUT_CONDITIONED_RESPONSE_INDEPENDENT_AUDIT_V21_2026_09_27.md','experiments/output_conditioned_response_independent_audit_v21_2026_09_27.py',
        'paper/QUARTER_MARGIN_TRANSPORT_V21_2026_09_27.md','paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,A=list(map(str,Ar)),B=list(map(str,Br)),
        free_tangent_differentiation_verified=True,source_position_elimination_verified=True,
        draft_scalar_strict_comparison_corrected=True,mathematical_theorem_changed=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/output_conditioned_response_independent_audit_v21.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks))))


if __name__=='__main__':main()
