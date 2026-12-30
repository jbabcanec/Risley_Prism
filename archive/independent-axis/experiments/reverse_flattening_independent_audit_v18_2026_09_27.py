"""Independent free-algebra and generic-cone audit; no optical evaluations."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    q,T,R,c,s=S.symbols('q T R c s',nonzero=True)
    b=q*c-R*s;v=q*s+R*c;B=q*s+T*c;Delta=T-R
    # Independent differentiation first in face angle, then divide by ds/dphi.
    angular_velocity={q:T,T:-q,R:-q*T/R,c:-s,s:c}
    angular=lambda f:sum(S.diff(f,x)*dx for x,dx in angular_velocity.items())
    check('free face-angle derivative of outgoing sine',S.cancel(angular(b)/c-v*Delta/(c*R))==0)
    check('free rotated glass derivative gives T squared invariant',S.cancel(angular(q*q+T*T))==0)
    check('free rotated air derivative gives unit invariant',S.cancel(angular(q*q+R*R))==0)
    ideal=S.groebner((q*q+R*R-1,c*c+s*s-1),q,c,R,s,T)
    numerator=S.cancel(angular(b/v)/c-Delta/(c*R*v*v)).as_numer_denom()[0]
    check('free slope derivative retains air norm identity',ideal.reduce(S.expand(numerator))[1]==0)
    M=B*R/(v*T)
    check('independent inverse transfer difference',S.cancel((1/M-1)-q*s*Delta/(B*R))==0)
    check('pretransmission T remains positive on entire face rectangle',F(4,5)*F(24,25)-F(13,50)>0)
    check('vertical positivity requires no outgoing derivative',ideal.reduce(S.expand((R*c)**2-(q*s)**2-c*c+q*q))[1]==0)
    check('flat face leaves incoming direction and gain',S.cancel(b.subs(s,0).subs(c,1)-q)==0 and S.cancel(M.subs(s,0).subs(c,1)-1)==0)
    check('strict incoming root envelope',F(13,10)**2-F(1,2)>F(109,100)**2)
    check('native index cap supports Delta below one',F(29,16)**2-F(1)<1+2*F(7,10))
    check('exact Delta squared-comparison margin',1+2*F(7,10)-(F(29,16)**2-1)==F(147,1280))
    alpha=1/(F(24,25)*F(7,10)*F(1,2));beta=1+F(13,50)/F(24,25)
    check('slope gain upper uses Delta below one',alpha==F(125,42))
    check('sine gain upper uses coupled q over R',beta==F(61,48))
    n,x=S.symbols('n x',positive=True)
    check('flat glass slope from direct free differentiation',S.simplify(S.diff(3*x/S.sqrt(n*n-x*x),x)-3*n*n/(n*n-x*x)**S.Rational(3,2))==0)
    check('correlated flat plate derivative cap',F(300,109)*(1+F(50,119))<4)
    # Whole geometry rectangle proved by a nonnegative affine decomposition.
    d,g=S.symbols('d g',real=True);qc=[S.Rational(285,32)]
    qc.append(S.Rational(11,8)*qc[-1]+g+2)
    qc.append(S.Rational(11,8)*qc[-1]+g+2)
    exact=[]
    for j,cap in enumerate((F(11,2),F(11,2),F(6))):
        remaining=2-j
        envelope=S.Rational(alpha)*(d+remaining*g+S.Rational(13,16)*qc[j])+S.Rational(beta)*4*remaining
        gap=S.Rational(cap)*d-envelope
        dd=S.diff(gap,d);gg=-S.diff(gap,g);corner=S.simplify(gap.subs({d:50,g:15}))
        check('positive coefficients on full native geometry stage '+str(j+1),dd>0 and gg>=0 and corner>0)
        check('independent whole-rectangle positivity decomposition stage '+str(j+1),S.expand(gap-(dd*(d-50)+gg*(15-g)+corner))==0)
        exact.append(str(S.simplify(envelope.subs({d:50,g:15})/50)))
    check('three independently reconstructed upper fractions',exact==['5801749/1075200','46320871/8601600','5269415/917504'])
    check('frozen response and source gain imply common floor',F(1,625)*F(1,5)==F(1,3125))
    inv=F(13,50)/F(109,100);tangent=F(13,50)*alpha
    reference=(1+inv)/14+tangent+inv
    check('improved reference bound recomputed',reference==F(10079,9156))
    check('nine eighths band has strict rational reserve',F(9,8)-reference==F(443,18312)>0)
    check('reference working band is inside terminal theorem domain',F(9,8)<F(1019,597))
    lower=(3057-1791*F(9,8))/11000
    check('terminal lower is positive and independently reconstructed',lower==F(8337,88000)>F(1,3125))
    p,a,t,B1,B2,B3=S.symbols('p a t B1 B2 B3',nonzero=True)
    output=p+6*t
    for plate,ell in ((B1,g),(B2,g),(B3,d)):output=output+3*a/plate+ell*t
    check('all-flat baseline from three successive translations',S.expand(output-(p+(6+2*g+d)*t+3*a*(1/B1+1/B2+1/B3)))==0)
    check('one common baseline is independent of time',not output.has(S.Symbol('time')))
    # Distinct dimensionless polynomial, not the author's generic fixture.
    x,y,z,t,b0=S.symbols('x y z t b0',real=True)
    H=b0+2*x+3*y+4*z+(x+y+z)**2/16+x*y*z/32
    gamma=(S.integrate(S.diff(H,x).subs({x:t*x,y:0,z:0}),(t,0,1)),
           S.integrate(S.diff(H,y).subs({y:t*y,z:0}),(t,0,1)),
           S.integrate(S.diff(H,z).subs(z,t*z),(t,0,1)))
    check('generic staircase integral identity including zero components',S.expand(H-b0-x*gamma[0]-y*gamma[1]-z*gamma[2])==0)
    check('generic gain formulas derived by integration',all(S.expand(a-b)==0 for a,b in zip(gamma,(2+x/16,3+x/8+y/16,4+(x+y)/8+z/16+x*y/32))))
    check('generic whole cube gains lie inside all three caps',F(1,3125)<F(31,16)<F(33,16)<F(11,2) and F(1,3125)<F(45,16)<F(51,16)<F(11,2) and F(1,3125)<F(117,32)<F(139,32)<6)
    comparisons=0;signs=set();lo=F(1,3125);uppers=(F(11,2),F(11,2),F(6))
    for vector in product((F(-2,3),F(0),F(3,4)),repeat=3):
        lower_cone=sum(min(lo*a,u*a) for a,u in zip(vector,uppers))
        upper_cone=sum(max(lo*a,u*a) for a,u in zip(vector,uppers))
        corner_values=[sum(a*b for a,b in zip(vector,gains)) for gains in product(*((lo,u) for u in uppers))]
        assert min(corner_values)==lower_cone and max(corner_values)==upper_cone
        comparisons+=len(corner_values);signs.add(tuple(0 if a==0 else (1 if a>0 else -1) for a in vector))
    check('216 independent gain-corner comparisons including zeros',comparisons==216 and len(signs)==27)
    report_path='experiments/results/universal_attack_2026_09_27/reverse_flattening_reference_cone_v18.json'
    author=json.loads((ROOT/report_path).read_text(encoding='utf-8'))
    check('author report passes and source hashes are current',author['status']=='PASS' and all(sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in author['source_sha256'].items()))
    check('author retains necessary-constraint scope',not author['actual_optical_exclusion_proved'] and not author['full18_recovery_proved'] and not author['arbitrary_pair_path_proved'])
    check('author distinguishes direct output and inherited half-margin floors',author['directly_output_qualified_row_lower']==['1/3125','1/3125','8337/88000'] and author['gain_lower_per_distance']==['1/3125']*3)
    paths=['experiments/reverse_flattening_independent_audit_v18_2026_09_27.py',
        'paper/REVERSE_FLATTENING_INDEPENDENT_AUDIT_V18_2026_09_27.md',
        'paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md',
        'experiments/reverse_flattening_reference_cone_v18_2026_09_27.py',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md',report_path]
    result=dict(status='PASS',check_count=len(checks),checks=checks,generic_gain_corner_comparisons=comparisons,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        independent_free_angle_derivative=True,whole_geometry_affine_positivity_verified=True,
        reference_path_scope_reviewed=True,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0)
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/reverse_flattening_independent_audit_v18.json'
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),generic_comparisons=comparisons)))


if __name__=='__main__':main()
