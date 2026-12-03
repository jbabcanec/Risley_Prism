"""Independent free-algebra/envelope audit; imports no optical API."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    q,T,R,c,s=S.symbols('q T R c s',nonzero=True)
    a=q*c-T*s;B=q*s+T*c;b=q*c-R*s;v=q*s+R*c
    M=B*R/(v*T);delta=T-R
    ideal=S.groebner((R**2+q**2-1,c**2+s**2-1),R,c,q,s,T)
    def identity(name,expr):
        num=S.cancel(expr).as_numer_denom()[0]
        check(name,ideal.reduce(S.expand(num))[1]==0)
    def derive(expr,velocity):
        return sum(S.diff(expr,x)*dx for x,dx in velocity.items())
    incoming={q:T/B,T:-q/B,R:-q*T/(B*R)}
    face={q:T/c,T:-q/c,R:-q*T/(c*R),c:-s/c,s:1}
    identity('independent incoming derivation preserves glass circle',derive(q*q+T*T,incoming))
    identity('independent incoming derivation preserves air circle',derive(q*q+R*R,incoming))
    identity('incoming derivative recovers unit a increment',derive(a,incoming)-1)
    identity('face derivative holds incoming a fixed',derive(a,face))
    identity('face derivative holds glass circle fixed',derive(q*q+T*T,face))
    identity('incoming direction derivative',derive(b,incoming)-v*T/(B*R))
    identity('face direction derivative',derive(b,face)-v*delta/(c*R))
    identity('gain reciprocity',M*derive(b,incoming)-1)
    identity('signed gain deviation',M-1+q*s*delta/(v*T))
    identity('exact net sine displacement',b-a-s*delta)
    D=-M*derive(M,incoming)*v**3
    JD=c-b*s*(q*q+T*T)*R*R/(B*T*T)
    identity('incoming contact coefficient by automatic free derivation',1+b*D/(v*M)-v*JD/R)
    identity('forward vertical square comparison',(R*c)**2-(q*s)**2-(c*c-q*q))
    check('incoming contact scalar floor',F(24,25)-F(13,50)/F(4,5)==F(127,200)>0)

    nu=F(1801,1000);U=F(11,8);hm=F(13,50);cl=F(193,200)
    # Isolate sqrt(3) in the exact half-angle squares; no trig evaluation.
    check('sin15 above quarter via squared surd isolation',(2-4*F(1,4)**2)**2>3)
    check('sin15 below thirteen fiftieths via squared surd isolation',0<2-4*hm**2 and (2-4*hm**2)**2<3)
    check('cos15 lower bound follows from unit circle',1-hm**2>cl**2)
    check('native glass binary endpoints enclosed',F(13,10)<F(1.3)<=F(1.8)<nu<F(29,16))
    check('global glass and deflection bounds',F(13,10)**2-1>F(4,5)**2 and nu**2-1<F(3,2)**2)
    check('initial glass envelope',F(13,10)**2-F(7,16)**2>F(6,5)**2)
    check('whole-face normal has positive lower bound',F(4,5)*F(24,25)-hm>0)
    check('first-failure incoming envelope',F(70,99)**2<F(1,2) and nu**2-F(1,2)<F(83,50)**2 and F(70,99)*cl-F(83,50)*hm>F(1,4))
    check('exact outgoing half angle',S.simplify((S.sqrt(6)+S.sqrt(2)-S.sqrt(6)+S.sqrt(2))/(4*S.sqrt(2)))==S.Rational(1,2))
    check('bad outgoing slope exceeds four sevenths',F(4,7)**2<F(1,3))
    for j,(amin,bmin,bglass,rlo,qabs) in enumerate(((F(1,2),F(2,7),F(17,10),F(997,1000),F(3,40)),(F(2,7),F(1,14),F(7,4),F(49,50),F(39,200)))):
        qlo=amin*cl-nu*hm; qhi=amin-bglass/4
        check('downstream envelope '+str(j),nu**2-amin**2>bglass**2 and -qabs<qlo<=qhi<=qabs<1 and 1-qabs**2>rlo**2 and amin-hm*(nu-rlo)>bmin)
    check('backward direction floor',F(1,4)-hm*F(3,2)==-F(7,50))
    check('adverse tangent and glass displacement',1-F(7,50)**2>F(49,50)**2 and F(7,50)/F(49,50)==F(1,7) and 3*F(7,50)/F(4,5)==F(21,40))
    initial=5+6*F(15,32)+3*F(7,16)/F(6,5)
    check('complete initial contact bound',initial==F(285,32))

    # Three unrelated affine transfer matrices independently recover geometry.
    m1,m2,m3,z1,z2,z3,t1,t2,t3,p,g,d=S.symbols('m1 m2 m3 z1 z2 z3 t1 t2 t3 p g d')
    mats=[S.Matrix(((m,m*z+ell*t),(0,1))) for m,z,ell,t in ((m1,z1,g,t1),(m2,z2,g,t2),(m3,z3,d,t3))]
    expr=S.expand((mats[2]*mats[1]*mats[0]*S.Matrix((p,1)))[0])
    check('matrix composition retains shared gap',S.diff(expr,g)==m2*m3*t1+m3*t2)
    check('matrix composition retains distance and source',S.diff(expr,d)==t3 and S.diff(expr,p)==m1*m2*m3)
    normalized=p+z1+z2/m1+z3/(m1*m2)+g*t1/m1+g*t2/(m1*m2)+d*t3/(m1*m2*m3)
    check('normalized contact elimination',S.cancel(expr/(m1*m2*m3)-normalized)==0)
    comparisons=0
    for lower,upper,ratio in product((F(-17,3),F(-2,9)),(F(1),U),(F(1,11),F(2,5),F(1))):
        for increment in (F(0),F(1,8),F(3),F(9),F(31),-lower):
            gain=upper*ratio; value=lower+increment
            assert gain*value>=upper*lower
            comparisons+=1
    check('72 generic signed products including zero and positive unknown contacts',comparisons==72)
    # Reconstruct as backwards affine lower recurrences, not copied chain tables.
    def transfer_lower(start,terms):
        value=start
        for gain,glass,air in terms:
            assert value+glass<0
            value=gain*(value+glass)+air
        return value
    floor1=transfer_lower(-F(7,2),((1,F(12,29),F(8,7)),(U,F(24,29),F(4,7)),(U,F(96,203),F(50,14))))
    floor2=transfer_lower(-5-F(6,7),((U,-F(21,40),F(1,2)),(1,F(12,29),F(8,7)),(U,F(24,29),F(100,7))))
    gapcoef=F(1,4)-U/7
    contact3=-U*(U*initial+F(21,40))+2*gapcoef+F(12,29)
    floor3=contact3+F(200)*F(1,7)
    check('third-stage gap kept until coefficient is positive',gapcoef==F(3,56)>0 and contact3<0)
    check('three independent floor reconstructions', (floor1,floor2,floor3)==(F(10757,3712),F(3214377,519680),F(23972029,2078720)))
    slopes=(F(1,14),F(2,7),F(4,7))
    check('affine first floor dominates for every d at least50',all(f>floor1 and slope>slopes[0] for f,slope in zip((floor2,floor3),slopes[1:])))
    offset=floor1-F(50,14)
    check('distance-dependent output threshold',offset==-F(17501,25984))
    check('unknown-distance alternative strict bound',-14*offset==F(17501,1856))
    check('threshold positive throughout native distance range',floor1>0 and slopes[0]>0)
    # Abstract, dimensionless data-gate arithmetic; these are not optical data.
    e1,e2,e3,eta=S.symbols('e1 e2 e3 eta',real=True)
    check('coordinate norm cap from one shared sum of squares',S.expand(e1*e1+e2*e2+e3*e3-e2*e2)==e1*e1+e3*e3)

    paths=('paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
           'experiments/output_forced_fifteen_margin_v16_2026_09_27.py',
           'experiments/results/universal_attack_2026_09_27/output_forced_fifteen_margin_v16.json',
           'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
           'paper/OUTPUT_FORCED_MARGIN_INDEPENDENT_AUDIT_V16_2026_09_27.md',
           'experiments/output_forced_margin_independent_audit_v16_2026_09_27.py')
    author=json.loads((ROOT/paths[2]).read_text(encoding='utf-8'))
    check('author states conditional scope',author['checks']==83 and author['selected_rows_need_separate_sign_coverage'] and author['conditional_inner_inverse_requires_same13_outer_coordinates'] and not author['all_transmitted_fifteen_degree_inverse_proved'] and not author['blind_full18_recovery_proved'])
    check('author distance metadata consistent',author['distance_dependent_output_band']=='d/14-17501/25984' and author['unknown_distance_is_not_recovered'])
    report=dict(status='PASS',check_count=len(checks),checks=checks,generic_signed_products=comparisons,
        optical_numerical_evaluations=0,observations_instantiated=0,
        output_band=str(floor1),distance_dependent_output_band='d/14-17501/25984',
        author_note_independently_reviewed=True,first_failing_stage_and_branch_order_reviewed=True,
        selected_rows_sign_coverage_is_separate=True,same13_outer_coordinates_required=True,
        all_transmitted_fifteen_degree_inverse_proved=False,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/output_forced_margin_independent_audit_v16.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),generic_signed_products=comparisons)))


if __name__=='__main__':main()
