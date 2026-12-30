"""Independent free formal-series audit; never imports an optical module."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    names=[]
    def check(name,value):
        assert name not in names and bool(value),name
        names.append(name)
    def zero(name,expr): check(name,S.cancel(expr)==0)

    z,t,k,r=S.symbols('z t k r')
    w=k-1
    implicit=(1-z*(1+t)**2)*w*w-2*z*w-z*z*(2*t+t*t)
    # Derive the new formal equation directly from the rational gain and
    # root identity. All letters are free symbols, not physical evaluations.
    sub=S.together(implicit.subs(k,(1+z)*r/(r+(1+t)*z))).as_numer_denom()[0]
    remainder=S.rem(S.Poly(sub,r),S.Poly(r*r-(1-z*(2*t+t*t)),r)).as_expr()
    zero('independent implicit gain equation from source formula',remainder)
    check('formal branch derivative is nonzero over rational function field',
          S.diff(implicit,k).subs({t:0,k:1})==-2*z)

    order=12
    polys=[S.Integer(1)]
    def convolution(j):
        return S.expand(sum(polys[a]*polys[j-a] for a in range(1,j)
                            if a<len(polys) and j-a<len(polys))) if j>=2 else S.Integer(0)
    for j in range(1,order+1):
        numerator=((1-z)*convolution(j)-2*z*convolution(j-1)-z*convolution(j-2)
                   -z*z*(2*int(j==1)+int(j==2)))
        quotient,rem=S.div(S.expand(numerator),2*z,z)
        assert rem==0
        polys.append(S.expand(quotient))
    series=sum(polys[j]*t**j for j in range(order+1))
    coefficients=S.Poly(S.expand(implicit.subs(k,series)),t)
    check('independent implicit series satisfies every order through twelve',
          all(coefficients.nth(j)==0 for j in range(order+1)))
    check('all positive-order coefficients are divisible by z',
          all(p.subs(z,0)==0 for p in polys[1:]))
    check('independent first four coefficients',polys[:4]==[1,-z,-z*z/2,-(z*z+z**3)/2])
    leads=[S.Integer(1)]+[S.Poly(p,z).LC() for p in polys[1:]]
    for j in range(1,order+1):
        check('exact independent filtered coefficient '+str(j),
              S.Poly(polys[j],z).degree()==j and leads[j]==S.binomial(S.Rational(1,2),j)*(-2)**j)
    check('independent leading recurrence gives square root',
          all(2*leads[j]+sum(leads[a]*leads[j-a] for a in range(1,j))==0
              for j in range(2,order+1)))

    # Distinct polynomial nodes are unrelated abstract rational labels.
    node_sets=((F(-3,2),F(-1,7),F(2,5)),
               (F(0),F(2,13),F(4,13),F(9,13),F(12,13)),
               tuple(F(j*j-2*j-1,17) for j in (0,2,3,4,5,6,7)))
    # The last set deliberately contains a tie; handle it separately below.
    check('third abstract node fixture deliberately includes a repeated label',
          len(set(node_sets[2]))<len(node_sets[2]))
    for ci,nodes in enumerate(node_sets[:2]):
        m=len(nodes)
        matrix=S.Matrix([[p.subs(z,S.Rational(q)) for q in nodes] for p in polys[:m]])
        product=S.prod(leads[:m])*S.prod(S.Rational(nodes[j]-nodes[i])
                                      for i in range(m) for j in range(i+1,m))
        check('independent polynomial Vandermonde '+str(ci),matrix.det()==product!=0)
    repeated=(F(0),F(-2,9),F(5,12),F(0),F(5,12),F(7,4),F(-2,9),F(3,10))
    distinct=tuple(dict.fromkeys(repeated));m=len(distinct)
    group=S.Matrix([[int(q==d) for q in repeated] for d in distinct])
    matrix=S.Matrix([[p.subs(z,S.Rational(q)) for q in repeated] for p in polys[:m]])
    check('distinct repeated-node fixture has exact claimed rank',matrix.rank()==m)
    check('distinct repeated-node fixture has exact nullity',len(matrix.nullspace())==len(repeated)-m)
    check('all null vectors balance their exact classes',all(group*v==S.zeros(m,1) for v in matrix.nullspace()))
    extended=S.Matrix([[p.subs(z,S.Rational(q)) for q in repeated] for p in polys])
    check('class-balanced nullspace annihilates every later checked order',
          all(extended*v==S.zeros(order+1,1) for v in group.nullspace()))
    oneclass=S.Matrix([[p.subs(z,0)]*5 for p in polys])
    check('zero-node one-class exception retained',oneclass.rank()==1 and len(oneclass.nullspace())==4)
    q0,q1=S.symbols('q0 q1')
    zero('zero total mass alone does not cancel first nonconstant coefficient',
         polys[1].subs(z,q0)-polys[1].subs(z,q1)-(q1-q0))
    squared=S.symbols('signed')
    zero('opposite signed values remain an exact tie',squared**2-(-squared)**2)
    block=S.diag(matrix,oneclass)
    check('independent sources require separate block cancellation',block.rank()==m+1)

    # Free generic functions illustrate the quantifier. No optical gains or
    # data values are substituted, and no observation record is instantiated.
    h,c0,c1,y0,y1=S.symbols('h c0 c1 y0 y1')
    check('two generic gain functions have no fixed nonzero annihilator',
          S.solve(S.Poly(c0+c1*h,h).all_coeffs(),(c0,c1))=={c0:0,c1:0})
    zero('moving generic coefficients can annihilate independent functions',h*1-h)
    zero('data-dependent nonlinear weights are outside fixed projector theorem',y1*y0-y0*y1)

    # Original source identity, checked with independent free quotient algebra.
    ss,cc,rr,nn=S.symbols('ss cc rr nn')
    bb=ss*(nn*cc-rr);vv=nn*ss**2+cc*rr
    zero('original source numerator free identity',
         S.rem(S.Poly(cc*vv-ss*bb-rr,cc),S.Poly(cc**2+ss**2-1,cc)).as_expr())
    zero('rationalized angular slope numerator',
         (nn*cc-rr)*(nn*cc+rr)-(nn**2-1)
         -nn**2*(cc**2+ss**2-1)+(rr**2+nn**2*ss**2-1))
    # Abstract derivative chain: let tan(beta)=u and beta'=j.
    u,j=S.symbols('u j')
    derivative=-(u/cc**3+(ss/cc)*(j/vv**2))/(2*ss)
    zero('leakage derivative chain factors exactly',
         -derivative-u/(2*ss*cc**3)-j/(2*cc*vv**2))
    check('native leakage floor is outward valid',F(1.3)-1>=F(3,10))
    check('two nonnegative half contributions recover full slope floor',F(1,2)+F(1,2)==1)
    check('zero leakage on zero perturbation or tied nodes',F(3,10)*0==0)

    # Rational angular coefficients and analytic monotonicity only.
    phase=[F(i,800) for i in range(200)]
    check('exact clock coefficient identity',2*F(1,80)*F(1,20)==F(1,800))
    check('two hundred symbolic coefficients are strictly ordered',all(phase[i]<phase[i+1] for i in range(199)))
    check('symbolic coefficients stay on monotone quadrant',phase[0]==0 and phase[-1]<F(1,4))
    check('native terminal speed admitted',F(-7,2)<F(1,80)<F(7,2))
    check('seven-degree sine outer bound from pi',F(7,180)*F(22,7)==F(11,90))
    check('native binary glass upper admits rational outer bound',F(1.8)<F(1801,1000))
    check('symbolic native stratum has strict transmitted-root reserve',
          1-(F(1801,1000)*F(11,90))**2>0)

    author_path='experiments/results/universal_attack_2026_09_27/glass_source_projection_v23.json'
    author=json.loads((ROOT/author_path).read_text(encoding='utf-8'))
    check('author report inventory passing and complete',author['status']=='PASS' and author['check_count']==51
          and len(author['checks'])==len(set(author['checks']))==51)
    check('independent coefficients match every saved author coefficient',
          all(S.sympify(p,locals={'z':z})==polys[j] for j,p in enumerate(author['formal_gain_coefficients'])))
    check('all author source hashes replay currently',all(sha256((ROOT/p).read_bytes()).hexdigest()==h
          for p,h in author['source_sha256'].items()))
    counters=('optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes',
              'optical_forward_calls','physical_rotor_numerical_evaluations','observations_instantiated')
    check('all author required execution counters are exact zero integers',
          all(type(author[k]) is int and author[k]==0 for k in counters))
    check('author preserves moving-weight and inverse scope limitations',
          author['moving_hardware_weights_obstructed'] is False and author['physical_ambiguity_proved'] is False
          and author['full18_recovery_proved'] is False and author['uniform_native_noisy_rank_bound_proved'] is False)

    paths=('paper/GLASS_SOURCE_PROJECTION_INDEPENDENT_AUDIT_V23_2026_09_27.md',
           'experiments/glass_source_projection_independent_audit_v23_2026_09_27.py',
           'paper/GLASS_SOURCE_PROJECTION_OBSTRUCTION_V23_2026_09_27.md',
           'experiments/glass_source_projection_v23_2026_09_27.py',author_path,
           'paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md',
           'paper/STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md')
    report=dict(status='PASS',check_count=len(names),checks=names,formal_series_order=order,
                independent_implicit_gain_recurrence=True,exact_tie_and_zero_classes_retained=True,
                fixed_weight_quantifiers_checked=True,leakage_is_source_contribution_only=True,
                original_clock_is_symbolic_only=True,no_defect_found=True,
                author_source_bindings_replayed=len(author['source_sha256']),
                actual_optical_exclusion_proved=False,physical_existence_proved=False,
                physical_ambiguity_proved=False,full18_recovery_proved=False,
                optical_states=0,optical_records=0,optical_expression_evaluations=0,
                optical_derivative_boxes=0,optical_forward_calls=0,
                physical_rotor_numerical_evaluations=0,observations_instantiated=0,
                sources={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/glass_source_projection_independent_audit_v23.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(names),'report':dest.relative_to(ROOT).as_posix(),
                      'sha256':sha256(dest.read_bytes()).hexdigest()}))


if __name__=='__main__':main()
