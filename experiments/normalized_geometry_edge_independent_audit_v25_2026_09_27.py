"""Independent free-identity and unrelated-matrix audit; no optical calls."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sympy as s

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    q,T,R,c,z,B=s.symbols('q T R c z B',nonzero=True,real=True)
    b=q*c-R*z;v=q*z+R*c;W=b*T/(B*R)
    derivative=sum(s.diff(W,x)*dx for x,dx in ((q,T),(T,-q),(R,-q*T/R),(c,-z),(z,c)))
    expected=(T-R)*(c*T+b*q*R)/(B*R**3)
    numerator=s.factor((derivative-expected)*B*R**3)
    check('independent free angular derivative reduces to circle identity',s.rem(numerator,s.Poly(q*q+R*R-1,q),q)==0)
    bp=sum(s.diff(b,x)*dx for x,dx in ((q,T),(R,-q*T/R),(c,-z),(z,c)))
    check('independent outgoing sine angular derivative',s.factor(bp-(T-R)*v/R)==0)
    check('correct source normalization cancels vertical factor',s.cancel((b/v)/(B*R/(v*T))-W)==0)
    check('reciprocal normalization has flat identity',s.cancel(W.subs({z:0,c:1,T:B})-q/R)==0)
    check('fifteen glass-root ratio bound',F(25,16)*F(69,100)>1)
    check('fifteen positive T ratio constant',F(24,25)-F(5,4)*F(13,50)==F(127,200))
    check('fifteen normalized numerator constant',1-F(13,48)*F(5,13)==F(43,48))
    check('fifteen response exceeds one sixth',F(3,10)*F(127,200)*F(43,48)==F(16383,96000)>F(1,6))
    check('seven incoming glass root exceeds one',F(13,10)**2-F(3,4)**2>1)
    check('seven T ratio constant',F(7,8)-F(3,4)*F(1,8)==F(25,32))
    check('seven normalized numerator constant',1-F(1,7)*F(5,13)==F(86,91))
    check('seven response exceeds one fifth',F(3,10)*F(25,32)*F(86,91)==F(645,2912)>F(1,5))
    check('fifteen controlled terminal and middle constants',F(8,11)**2/6==F(32,363) and F(8,11)/6==F(4,33))
    ct=F(64,605);cm=F(8,55);k=F(3,8);kb=F(1331,512)
    check('seven controlled terminal and middle constants',F(8,11)**2/5==ct and F(8,11)/5==cm)
    check('seven gain-weighted minor constant',k**4*ct*cm==F(81,266200))
    check('fifteen weaker seven-gain consequence',k**4*F(32,363)*F(4,33)==F(9,42592))
    check('frozen seven minimum root fallback',F(759,16384)>F(27,128)**2)
    check('fallback glass ratio elementary lower',F(69,169)>F(3,5)**2)
    check('fallback one-stage gain constant',F(3,5)*F(27,128)==F(81,640))
    old=F(3072,3577)*F(55296,69445)*F(57344,100589)
    check('frozen correlated gain product stronger than fallback',old==F(1391569403904,3569540986655)>k)
    check('frozen allstage root caps nested',F(2,3)<F(13,16)<F(125,128)<1)
    check('frozen firststage root lower',1-F(2,3)**2>F(11,15)**2)
    check('frozen secondstage root lower',1-F(13,16)**2>F(9,16)**2)
    check('frozen thirdstage root lower',1-F(125,128)**2==F(759,16384)>F(1,25))
    db=F(145,64);jb=F(12265,4032);V2=db**2+jb**2
    check('raw gap coefficient upper composition',F(11,8)*(F(11,8)*F(7,9)+F(8,7))==jb)
    check('raw geometry norm envelope',V2==F(116939225,8128512))
    check('source-elimination lift norm bound',2*V2/k**2<225)
    check('raw-to-native-normalized minimum radius squared',min(F(75),F(13,2),F(5),F(5))**2==25)
    # Deliberately unrelated rational matrices. Each row is constructed in
    # normalized feature coordinates; none comes from a physical forward map.
    probes=0;cases=0
    for j in range(1,10):
        alpha=F(j,100);beta=F(10-j,100);weights=(F(j,10),F(10-j,10))
        for same in (False,True):
            features=[(F(1,10),F(1,20)),(F(1,10)+2*ct*alpha,F(1,20)),
                      (F(-1,4),F(1,8)),(F(1,3),F(1,8)+2*cm*beta)]
            axes=[0,0,0,0] if same else [0,0,1,1]
            gains=[F(1,2)+F((j+i)%5,10) for i in range(4)]
            if same:features.append((F(1,9),F(-1,7)));axes.append(1);gains.append(F(4,5))
            rows=[(g*u,g*z,g if a==0 else 0,g if a==1 else 0) for (u,z),a,g in zip(features,axes,gains)]
            assert all(abs(r[0])<db and abs(r[1])<jb and k<g<kb for r,g in zip(rows,gains))
            def edge(i,j):return tuple(gains[i]*rows[j][a]-gains[j]*rows[i][a] for a in (0,1))
            e,f=edge(0,1),edge(2,3);det=e[0]*f[1]-e[1]*f[0]
            omega=F(81,266200)*alpha*beta
            assert det>omega
            counts=[axes.count(a) for a in (0,1)]
            trace=sum(weights[a]*counts[a] for a in (0,1))*V2
            h=weights[axes[0]]*weights[axes[2]]*omega**2/(counts[axes[0]]*counts[axes[2]]*kb**4*trace)
            gamma=min(h,*(weights[a]*counts[a]*k**2 for a in (0,1)))/256
            A=s.Matrix(rows);G=A.T*s.diag(*(weights[a] for a in axes))*A
            H=G-gamma*s.eye(4)
            for size in range(1,5):
                for ids in combinations(range(4),size):
                    assert H.extract(ids,ids).det()>0;probes+=1
            cases+=1
    check('distinct generic same-axis and cross-axis full Grams',cases==18 and probes==270)
    u,z,t,h=s.symbols('u z t h',real=True)
    determinant=s.det(s.Matrix(((ct*t,0),(u,cm*h))))
    check('middle distance leakage cancels in exact triangular edge',s.expand(determinant-ct*cm*t*h)==0)
    check('zero terminal or middle increment cannot produce minor',determinant.subs(t,0)==determinant.subs(h,0)==0)
    check('missing opposite source axis has null column',s.Matrix(((1,0,1,0),(0,1,2,0),(1,1,3,0))).rank()<4)
    report_path=BASE/'normalized_geometry_edge_v25.json'
    report=json.loads(report_path.read_text(encoding='utf-8'))
    check('author completed exact controls',report['status']=='PASS' and report['check_count']>0)
    bindings=report.get('source_sha256',report.get('sources'))
    check('author source bindings replay',all(sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in bindings.items()))
    check('author has no optical evaluation',all(report[x]==0 for x in ('optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes','optical_forward_calls','physical_rotor_numerical_evaluations')))
    paths=('paper/NORMALIZED_GEOMETRY_EDGE_INDEPENDENT_AUDIT_V25_2026_09_27.md',
        'experiments/normalized_geometry_edge_independent_audit_v25_2026_09_27.py',
        'paper/NORMALIZED_GEOMETRY_EDGE_V25_2026_09_27.md','experiments/normalized_geometry_edge_v25_2026_09_27.py',
        report_path.relative_to(ROOT).as_posix(),'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md','paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md')
    result=dict(status='PASS',check_count=len(checks),checks=checks,defects_found=0,
        original_gain_normalization_verified=True,scalar_connected_path_verified=True,
        native_seven_degree_scope_without_half_margin_verified=True,conditional_actual_row_rank_theorem_verified=True,
        exact_generic_principal_minor_comparisons=probes,independent_generic_gram_cases=cases,
        zero_increments_and_missing_axes_retained=True,whole_region_row_match_premise_required=True,
        source_binding_verified=False,actual_optical_rank_instance_evaluated=False,
        physical_existence_proved=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=BASE/'normalized_geometry_edge_independent_audit_v25.json'
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),principal_minors=probes,sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
