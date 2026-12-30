"""Independent exact covariance algebra; every fixture is nonoptical.

No Risley package, optical compiler, forward function or source evaluator is
imported. This audits formulas and scalar constants, not an optical inverse.
"""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sympy as s

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,test):
        assert test,name
        checks.append(name)
    def zero(name,expression):check(name,s.simplify(expression)==0)
    def psd(M):
        return all(M.extract(I,I).det()>=0 for k in range(1,M.rows+1)
                   for I in combinations(range(M.rows),k))
    R=s.Rational
    # A distinct six-row design, neither a sinusoidal sample nor the author's cube.
    U=s.Matrix([[R(1,2),0,0],[-R(1,3),R(1,4),0],
        [0,-R(1,2),R(1,3)],[R(1,5),R(1,3),-R(1,4)],
        [-R(2,5),R(1,5),R(1,2)],[R(1,4),-R(1,3),-R(2,5)]])
    one=s.ones(6,1);weights=s.Matrix([1,2,3,5,7,11]);W=s.diag(*weights)/6
    mu=(one.T*W*one)[0];a=U.T*W*one
    design=U.row_join(one);Q=design.T*design/6;floor=R(1,1000)
    check('distinct generic design has a proved raw Gram floor',psd(Q-floor*s.eye(4)))
    radii=(R(1,20),R(1,15),R(1,10))
    error=s.Matrix(6,3,lambda i,j:radii[j]*U[i,j]*((-1)**(i+j)))
    b=error.T*W*one
    full=design.T*W*design
    G1=U.T*W*U-a*a.T/mu
    check('weighted augmented Gram Schur complement matches source elimination',
          G1==full[:3,:3]-full[:3,3:4]*full[3:4,:3]/full[3,3])
    check('weighted covariance retains unweighted design floor',psd(G1-floor*s.eye(3)))
    directions=(s.Matrix([1,0,0]),s.Matrix([1,-2,3]),s.Matrix([R(1,3),R(2,5),-1]))
    for lam in (R(0),R(2,5),R(1)):
        label=str(lam)
        centered=W-lam*(W*one)*(one.T*W)/mu
        G=U.T*centered*U;E=U.T*centered*error;H=error.T*centered*error
        check('clipping metric is positive semidefinite '+label,psd(centered))
        check('baseline is covariance plus clipping rank-one term '+label,G==G1+(1-lam)*a*a.T/mu)
        check('correlated error equals generalized Schur formula '+label,E==U.T*W*error-lam*a*b.T/mu)
        check('clipped baseline preserves exact floor '+label,psd(G-floor*s.eye(3)))
        block=G.row_join(E).col_join(E.T.row_join(H))
        check('weighted joint Gram yields the error Cauchy inequality '+label,psd(block))
        check('selected exact cross-direction Cauchy probes '+label,
            all((x.T*G*x)[0]*(y.T*H*y)[0]-(x.T*E*y)[0]**2>=0
                for x in directions for y in directions))

    # Symbolic Schur/clipping chain rule, independent of any prism formulas.
    mu,a0,a1,b0,b1=s.symbols('mu a0 a1 b0 b1',nonzero=True)
    J=s.Matrix([[s.Symbol('h00'),s.Symbol('h01')],
                [s.Symbol('h10'),s.Symbol('h11')]])
    left=s.Matrix([a0,a1]);right=s.Matrix([[b0,b1]])
    augmented=J.row_join(left).col_join(right.row_join(s.Matrix([[mu]])))
    zero('free source Schur determinant factor',augmented.det()-mu*(J-left*right/mu).det())
    c,x0,x1,w0,w1=s.symbols('c x0 x1 w0 w1',positive=True)
    mean=(w0*x0+w1*x1)/(w0+w1)
    zero('exact weighted minimum-square completion',
         w0*(c+x0)**2+w1*(c+x1)**2
         -(w0*(x0-mean)**2+w1*(x1-mean)**2)-(w0+w1)*(c+mean)**2)

    # Positive sample slopes alone do not imply positive fitted-DC slope.
    X=s.Matrix([[0,1],[R(1,2),1],[1,1]])
    dc=((X.T*X).inv()*X.T)[1,:]
    check('fitted DC can have negative weights',dc==s.Matrix([[R(5,6),R(1,3),-R(1,6)]]))
    check('positive sample slopes can give negative fitted-DC derivative',(dc*s.Matrix([1,1,10]))[0]==-R(1,2))
    check('raw mean keeps those same positive slopes positive',R(sum((1,1,10)),3)>0)

    # Independently recompute the scalar all-domain source floor.
    gain_lower=F(16,145);gain_upper=F(11,8)
    check('per-prism lower uses B>1 R>1/5 v<=1 T<29/16',gain_lower==F(1,5)/F(29,16))
    position=F(5,32)
    for air in (6,6,20):position=gain_upper*(position+F(9,200))+air
    flat=F(36,50)*F(15,32)+F(9,50)*F(7,16)
    check('signed-position absolute envelope stays below 41',position+flat==F(16662579,409600)<41)
    source_floor=gain_lower**3/F(1682)
    check('strict exact mean-source floor',source_floor==F(2048,2563893625)>F(1,2**21))
    check('source upper from old all-prism gain',gain_upper**3<3)
    gamma,h=F(18,25),F(211,400)
    check('ratio-window threshold follows exact floor constants',gamma/(2*h*3*2**21)==F(48,211*2**21))

    # Abstract clipping of a monotone affine response checks endpoints/noise.
    slope=R(source_floor.numerator,source_floor.denominator);d=R(73);offset=R(2,7)
    lo,hi=-5/d,5/d
    def inverse(target):return min(hi,max(lo,(target-offset)/slope))
    targets=[offset+slope*z for z in (-1,lo,R(0),hi,1)]
    check('clipped inverse keeps all native source endpoints',all(lo<=inverse(t)<=hi for t in targets))
    check('clipped inverse is globally source-floor Lipschitz',
        all(abs(inverse(x)-inverse(y))<=abs(x-y)/slope for x in targets for y in targets))
    eta=s.Symbol('eta',positive=True)
    zero('normalized noise cancels distance on return to physical source',d*(eta/d)/slope-eta/slope)
    errors=s.symbols('e0:4',real=True)
    zero('deterministic mean is bounded by RMS through exact Cauchy identity',
        4*sum(e*e for e in errors)-sum(errors)**2
        -sum((errors[i]-errors[j])**2 for i in range(4) for j in range(i+1,4)))

    # Direct determinant polynomial, distinct from replaying author endpoint code.
    A=s.Matrix([[1,1,1],[1,1,-1],[1,-1,1]]);t=s.symbols('t',real=True)
    zero('generic determinant polynomial exposes orientation obstruction',
        (s.eye(3)+t*A).det()-(1+2*t)**2*(1-t))
    check('generic zero-point orientation negative at stated coefficient',
        (s.eye(3)+R(7,4)*A).det()==-R(243,16))
    check('generic sign rows span all wedge directions',s.Matrix([[-1,-1,-1],[-1,-1,1],[-1,1,-1]]).det()!=0)
    zero('positive response ratio exact global floor',
        1+7*(1-t*t)/(1+t*t)**2-R(1,8)-7*(t*t-3)**2/(8*(1+t*t)**2))
    check('generic endpoint forces every local ratio to one',1+7*(1-R(1))/(1+R(1))**2==1)

    paths=('paper/SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md',
        'experiments/seven_degree_source_covariance_2026_09_27.py',
        'paper/SEVEN_DEGREE_SOURCE_COVARIANCE_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/seven_degree_source_covariance_independent_audit_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'risley_lattice/native_feature_chart.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        independently_constructed_generic_design_rows=6,
        generic_design_raw_gram_lower=str(floor),
        exact_mean_source_lower=str(source_floor),
        physical_source_noise_bound_at_fixed_wedges='min(10, 2097152 * eta)',
        seven_degree_canonical_covariance_positive_proved=False,
        generic_counterexample_claimed_native=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        scope='Exact moment, Schur, clipping and source-noise algebra; no optical evaluations.')
    output=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_source_covariance_independent_audit.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','check_count':len(checks)}))


if __name__=='__main__':main()
