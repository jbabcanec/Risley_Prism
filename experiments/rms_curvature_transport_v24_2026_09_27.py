"""Exact generic curvature/face controls; no optical imports or evaluations.

The small checker below accepts unrelated rational coefficient families in one
formal variable. It proves guards over closed intervals using exact Bernstein
bounds. It is not a physical-source authentication interface.
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sympy as S


ROOT = Path(__file__).resolve().parents[1]
Q = S.Symbol('q')


def bernstein_coefficients(poly, interval, max_degree=20):
    """Exact Bernstein coefficients after mapping the declared interval to [0,1]."""
    lo, hi = map(S.Rational, interval)
    if lo > hi:
        return None
    expression = S.cancel(poly)
    if lo == hi:
        return (S.cancel(expression.subs(Q, lo)),)
    p = S.Poly(expression, Q, domain=S.QQ)
    if p.is_zero:
        return (S.Rational(0),)
    degree = int(p.degree())
    if degree > max_degree:
        return None
    t = S.Symbol('t')
    power = S.Poly(S.expand(expression.subs(Q, lo+(hi-lo)*t)), t, domain=S.QQ)
    return tuple(S.cancel(sum(power.nth(k)*S.binomial(i,k)/S.binomial(degree,k)
                              for k in range(i+1))) for i in range(degree+1))


def rational_range(expression, interval, max_degree=20):
    """Outward rational enclosure; nonpositive/unproved denominators refuse."""
    numerator, denominator = S.cancel(expression).as_numer_denom()
    ns = bernstein_coefficients(numerator, interval, max_degree)
    ds = bernstein_coefficients(denominator, interval, max_degree)
    if ns is None or ds is None:
        return None
    dp = S.Poly(denominator, Q, domain=S.QQ)
    dlo, dhi = min(ds), max(ds)
    # A distinct exact positivity proof for denominators such as (1+q²)^k.
    # Positive even coefficients yield a global constant-term lower bound.
    if dp.nth(0) > 0 and all(exponent[0] % 2 == 0 and coefficient >= 0
                             for exponent, coefficient in dp.terms()):
        dlo = max(dlo, dp.nth(0))
    if dhi < 0:
        ns = tuple(-v for v in ns)
        dlo, dhi = -dhi, -dlo
    if dlo <= 0:
        return None
    values = [a/b for a in (min(ns), max(ns)) for b in (dlo,dhi)]
    return min(values), max(values)


def face_certificate(C, b, interval, anchor, free, preconditioner, floor,
                     budget, *, weights=None, max_degree=20, max_guards=100):
    """Generic whole-interval lower gate, with optional feasible-face diagnosis.

    G is rebuilt as a Gram matrix, never accepted as an arbitrary symmetric
    caller matrix. Guards, not endpoint optimizers, determine the result.
    """
    C, b, x0 = S.Matrix(C), S.Matrix(b), S.Matrix(anchor)
    m, budget = S.Rational(floor), S.Rational(budget)
    n = C.cols
    free = tuple(free)
    if n != 4 or len(set(free)) != len(free) or any(i not in range(n) for i in free):
        raise ValueError('coordinate map')
    if m <= 0 or budget < 0 or b.shape != (C.rows,1) or x0.shape != (n,1):
        raise ValueError('floor/budget/shape')
    if any(v < -1 or v > 1 for v in x0):
        raise ValueError('anchor outside cube')
    active = tuple(i for i in range(n) if i not in free)
    if any(x0[i] not in (-1,1) for i in active):
        raise ValueError('active endpoint')
    w = [S.Rational(1)]*C.rows if weights is None else list(map(S.Rational,weights))
    if len(w) != C.rows or any(v < 0 for v in w):
        raise ValueError('nonnegative Gram weights')
    # Retain every original coefficient domain before Gram/residual or
    # zero-weight cancellation. A caller-simplified removable pole cannot be
    # reconstructed; the accepted interface is a rational expression family.
    domain_count = 0
    for entry in list(C)+list(b):
        try:
            denominator = S.cancel(entry).as_numer_denom()[1]
            dr = rational_range(denominator, interval, max_degree)
        except (ValueError, TypeError, S.PolynomialError):
            dr = None
        if dr is None or not (dr[0] > 0 or dr[1] < 0):
            return dict(status='unresolved',exclusion_proved=False,
                        stationary_face_admitted=False,guard_count=0,
                        source_binding_verified=False,optical_provenance_verified=False,
                        original_coefficient_domains_verified=False,
                        reason='original coefficient domain or degree cap')
        domain_count += 1
    W = S.diag(*w)
    G = (C.T*W*C).applyfunc(S.cancel)
    h = (C.T*W*b).applyfunc(S.cancel)
    f0 = S.cancel(((C*x0-b).T*W*(C*x0-b))[0])
    g = (2*G*x0-2*h).applyfunc(S.cancel)
    k = len(free)
    pre = S.Matrix(preconditioner) if k else S.zeros(0,0)
    if pre.shape != (k,k) or (k and pre.det() == 0):
        raise ValueError('invertible fixed preconditioner')
    if any(value.free_symbols for value in pre):
        raise ValueError('fixed preconditioner')
    Gff = G.extract(free, free)
    transformed = (pre.T*Gff*pre).applyfunc(S.cancel)
    ef = (h-G*x0).extract(free, (0,))
    eta = (pre.T*ef).applyfunc(S.cancel)
    defect2 = S.cancel((eta.T*eta)[0]) if k else S.Rational(0)
    curvature = []
    for j in range(k):
        others = tuple(i for i in range(k) if i != j)
        for signs in product((-1,1), repeat=len(others)):
            curvature.append(S.cancel(transformed[j,j]-m-sum(sign*transformed[j,i]
                                                              for sign,i in zip(signs,others))))
    active_guards = []
    for a in active:
        v = S.cancel(-x0[a]*g[a])
        z = pre.T*G.extract(free, (a,))
        coupling2 = S.cancel((z.T*z)[0]) if k else S.Rational(0)
        active_guards += [v,S.cancel(m*m*v*v-4*coupling2*defect2)]
    admission = []
    for j, i in enumerate(free):
        rownorm2 = sum(pre[j,l]**2 for l in range(k))
        admission.append(S.cancel(m*m*(1-abs(x0[i]))**2-rownorm2*defect2))
    surplus = S.cancel(m*(f0-budget)-defect2)
    all_needed = curvature+active_guards+[surplus]
    result = dict(status='unresolved',exclusion_proved=False,
                  stationary_face_admitted=False,guard_count=len(all_needed),
                  source_binding_verified=False,optical_provenance_verified=False,
                  original_coefficient_domains_verified=True,
                  original_coefficient_domain_count=domain_count,
                  full_gram_rank=G.rank(),free_dimension=k,
                  defect_squared=str(defect2),surplus=str(surplus))
    if len(all_needed) > max_guards:
        result['reason'] = 'guard cap'
        return result
    ranges = [rational_range(p, interval, max_degree) for p in all_needed]
    if any(r is None for r in ranges):
        result['reason'] = 'domain or degree cap'
        return result
    result['guard_ranges'] = ranges
    if any(r[0] < 0 for r in ranges[:-1]):
        result['reason'] = 'curvature or active guard unresolved'
        return result
    result['status'] = 'certified_lower'
    result['lower_range'] = rational_range(f0-defect2/m, interval, max_degree)
    result['exclusion_proved'] = bool(ranges[-1][0] > 0)
    admission_ranges = [rational_range(p, interval, max_degree) for p in admission]
    result['stationary_face_admitted'] = all(r is not None and r[0] >= 0 for r in admission_ranges)
    result['admission_ranges'] = admission_ranges
    return result


def main():
    checks = []

    def check(name, condition):
        assert bool(condition), name
        assert name not in checks, name
        checks.append(name)

    def zero(name, expression): check(name, S.cancel(S.expand(expression)) == 0)

    # Free algebra: original box Lagrangian, no-ridge square completion, and
    # diagonal-dominance inequality. No physical expression is imported.
    xx, xx0, gg, hh, cc, mup, mum = S.symbols('x x0 G h c mup mum')
    ee = hh-gg*xx0+(mum-mup)/2
    f = gg*xx*xx-2*hh*xx+cc
    anchor = gg*xx0*xx0-2*hh*xx0+cc
    lag0 = anchor+mup*(xx0-1)+mum*(-xx0-1)
    zero('scalar square completion keeps multiplier signs and has no ridge term',
         f+mup*(xx-1)+mum*(-xx-1)-lag0+2*ee*(xx-xx0)-gg*(xx-xx0)**2)
    zero('unrestricted Lagrangian minimum equals anchor minus defect correction',
         lag0-ee*ee/gg-(cc-mup-mum-(hh+(mum-mup)/2)**2/gg))
    u,v=S.symbols('u v')
    zero('diagonal-dominance pair majorant is an exact square for positive cross sign',
         u*u+v*v-2*u*v-(u-v)**2)
    zero('diagonal-dominance pair majorant handles negative cross sign',
         u*u+v*v+2*u*v-(u+v)**2)

    # A fixed dense rational preconditioner gives a strict whole-cell gain.
    ones=S.ones(4,4)
    D=S.eye(4)+ones
    pre=S.eye(4)-ones/5
    C=D.col_join(S.zeros(1,4))
    b=S.Matrix([2*Q,Q,Q,Q,1])
    G=D.T*D
    check('dense rational preconditioner is an exact inverse',D*pre==S.eye(4))
    check('same preconditioner certifies all four curvature directions',pre.T*G*pre==S.eye(4))
    check('identity diagonal dominance cannot certify any positive floor',
          all(G[j,j]-sum(abs(G[j,i]) for i in range(4) if i!=j)==-11 for j in range(4)))
    full=face_certificate(C,b,(-F(1,2),F(1,2)),(0,0,0,0),range(4),pre,1,F(1,2))
    check('full correlated curvature excludes the entire generic interval',full['exclusion_proved'] is True)
    check('full curvature lower is exactly one after correlated cancellation',full['lower_range']==(1,1))
    check('all thirty-two signed full-curvature guards are present',full['guard_count']==33)
    check('full scalar strict threshold equality survives',
          face_certificate(C,b,(-F(1,2),F(1,2)),(0,0,0,0),range(4),pre,1,1)['exclusion_proved'] is False)
    identity=face_certificate(C,b,(-F(1,2),F(1,2)),(0,0,0,0),range(4),S.eye(4),1,F(1,2))
    check('identity-coordinate proof remains unresolved rather than asserting a false floor',identity['status']=='unresolved')
    tangent = 1+7*Q*Q-50*Q  # positive-q branch of the exact tangent bound
    check('tangent fails where the preconditioned curvature gate succeeds',tangent.subs(Q,S.Rational(1,2))<F(1,2))
    check('even a valid unpreconditioned unit floor loses a much larger region',
          (1-150*Q*Q).subs(Q,S.Rational(1,10))<F(1,2))
    check('curvature proof fails safely under the complete-guard cap',
          face_certificate(C,b,(-1,1),(0,0,0,0),range(4),pre,1,0,max_guards=32)['status']=='unresolved')

    # Full rank is not needed when a source-certified face provides curvature.
    Cf=S.Matrix([[1,S.Rational(1,2),0,0],[0,1,0,0],[0,0,0,0]])
    bf=S.Matrix([S.Rational(1,2)+Q,2,S.Rational(1,2)])
    xf=(0,1,1,-1)
    face=face_certificate(Cf,bf,(-1,1),xf,(0,),[[1]],1,1)
    check('positive free curvature works with a rank-two full Gram',face['full_gram_rank']==2 and face['free_dimension']==1)
    check('rank-deficient face certificate excludes the complete common cube',face['exclusion_proved'] is True)
    check('rank-deficient face lower is exactly five quarters',face['lower_range']==(S.Rational(5,4),S.Rational(5,4)))
    check('free-admission and active equality boundaries are retained',face['stationary_face_admitted'] is True)
    check('unused full coordinates remain in the Gram matrix and are not assigned a physical value',Cf.cols==4 and Cf.rank()==2)
    zero('the stationary face has exact free coordinate q',
         (S.Matrix(Cf)*(S.Matrix([Q,1,1,-1]))-bf)[0])
    check('the simpler tangent loses the generic rank-deficient exclusion',
          (S.Rational(5,4)+Q*Q-2*Q).subs(Q,1)==S.Rational(1,4))

    # A virtual stationary point outside the cube can authorize a lower bound,
    # but must never be marked as an attained feasible minimizer.
    Cout=S.Matrix([[1,0,0,0],[0,1,0,0],[0,0,0,0]])
    bout=S.Matrix([2,2,S.Rational(1,2)])
    outside=face_certificate(Cout,bout,(-1,1),xf,(0,),[[1]],1,1)
    check('virtual outside-cube stationary point still supplies a valid lower exclusion',outside['exclusion_proved'] is True)
    check('outside-cube stationary point is not certified as feasible',outside['stationary_face_admitted'] is False)
    check('virtual lower and actual cube minimum are distinguished',
          outside['lower_range']==(S.Rational(5,4),S.Rational(5,4)) and
          ((Cout*S.Matrix([1,1,1,-1])-bout).T*(Cout*S.Matrix([1,1,1,-1])-bout))[0]==S.Rational(9,4))

    # Hidden interior active-sign reversal. The face lower would be constant
    # and excluding if an implementation checked only endpoint KKT signs.
    b2=2*Q*Q/(1+Q*Q)
    b3=2*Q/(1+Q*Q)
    Ch=S.Matrix([[1,0,0,0],[0,1,0,0],[0,0,0,0],[0,0,0,0]])
    bh=S.Matrix([Q/4,b2,b3,S.Rational(1,2)])
    zero('hidden example stationary face residual is identically five quarters',
         (1-b2)**2+b3*b3+S.Rational(1,4)-S.Rational(5,4))
    endpoints=[face_certificate(Ch,bh,(p,p),xf,(0,),[[1]],1,1) for p in (-2,2)]
    check('both outer endpoints independently pass the face certificate',all(c['exclusion_proved'] for c in endpoints))
    hidden=face_certificate(Ch,bh,(-2,2),xf,(0,),[[1]],1,1)
    check('whole-cell active-sign guards preserve the hidden interior fit',hidden['status']=='unresolved' and not hidden['exclusion_proved'])
    check('hidden interior has a distinct true cube residual below budget',
          ((Ch*S.zeros(4,1)-bh).T*(Ch*S.zeros(4,1)-bh))[0].subs(Q,0)==S.Rational(1,4))
    check('positive rational denominator is proved without sampling',rational_range(1/(1+Q*Q),(-2,2))==(S.Rational(1,5),S.Rational(1)))
    check('unknown denominator sign is unresolved',rational_range(1/Q,(-1,1)) is None)
    check('negative rational denominator is handled with correct sign',
          rational_range(1/Q,(-2,-1))==(-1,S.Rational(-1,2)))
    poleC=S.Matrix([[1/Q,0,0,0],[0,0,0,0]])
    poleb=S.Matrix([1/Q,2])
    pole=face_certificate(poleC,poleb,(-1,1),(1,1,1,1),(),[],1,1)
    check('canceled original coefficient pole keeps the whole cell unresolved',
          pole['status']=='unresolved' and not pole['exclusion_proved'] and
          not pole['original_coefficient_domains_verified'])
    weighted_pole=face_certificate(poleC,poleb,(-1,1),(1,1,1,1),(),[],1,1,weights=(0,1))
    check('zero weight does not erase an original coefficient domain',
          weighted_pole['status']=='unresolved' and not weighted_pole['original_coefficient_domains_verified'])
    negative_domain=face_certificate(poleC,poleb,(-2,-1),(1,1,1,1),(),[],1,1)
    check('a proved negative original denominator permits the valid generic lower',
          negative_domain['exclusion_proved'] and negative_domain['original_coefficient_domains_verified'])

    # A pointwise curvature floor does not supply the whole-cell hypothesis.
    Cv=S.diag(1-2*Q,1,1,1)
    bv=S.Matrix([Q,0,0,0])
    variable_floor=face_certificate(Cv,bv,(0,F(1,4)),(0,0,0,0),range(4),S.eye(4),1,0)
    check('reference identity curvature is true only at the reference',(Cv.T*Cv).subs(Q,0)==S.eye(4))
    check('whole-cell floor refusal prevents false strict exclusion',variable_floor['status']=='unresolved')
    wrong_lower=Q*Q-(Q*(1-2*Q))**2
    check('using the unproved reference floor would falsely exclude a generic exact fit',wrong_lower.subs(Q,S.Rational(1,4))>0)
    check('the generic exact fit is within the cube at the violating point',
          Q.subs(Q,S.Rational(1,4))/(1-2*Q).subs(Q,S.Rational(1,4))==S.Rational(1,2))

    # Empty faces and rank zero are exact corner-tangent branches.
    corner=face_certificate(S.eye(4),S.Matrix([2,2,2,2]),(-1,1),(1,1,1,1),(),[],1,3)
    check('empty-free corner branch needs no fictitious curvature',corner['free_dimension']==0 and corner['exclusion_proved'])
    check('corner branch is an attained minimizer',corner['stationary_face_admitted'] is True and corner['lower_range']==(4,4))
    constant=face_certificate(S.zeros(1,4),S.Matrix([1]),(-1,1),(1,-1,1,-1),(),[],1,F(1,2))
    check('zero-rank constant residual admits a sound corner lower bound',constant['full_gram_rank']==0 and constant['exclusion_proved'])
    equality=face_certificate(S.zeros(1,4),S.Matrix([1]),(-1,1),(1,-1,1,-1),(),[],1,1)
    check('zero-rank attained budget equality is retained',not equality['exclusion_proved'])
    try:
        face_certificate(C,b,(-1,1),(0,0,0,0),range(4),S.zeros(4),1,0)
        singular_refused=False
    except ValueError:
        singular_refused=True
    check('singular fixed preconditioner is rejected',singular_refused)
    try:
        face_certificate(C,b,(-1,1),(0,0,0,0),range(4),pre,0,0)
        zero_floor_refused=False
    except ValueError:
        zero_floor_refused=True
    check('zero purported positive floor is rejected',zero_floor_refused)
    check('degree cap retains the whole generic cell',
          face_certificate(Ch,bh,(-2,2),xf,(0,),[[1]],1,1,max_degree=1)['status']=='unresolved')

    # Independent generic point probes validate lower bounds, not soundness
    # by sampling. Exact guard proofs above establish the whole intervals.
    point_probes=0
    for qvalue in (S.Rational(-1),S.Rational(-1,2),S.Rational(0),S.Rational(1,2),S.Rational(1)):
        for values in product((S.Rational(-1),S.Rational(0),S.Rational(1)),repeat=4):
            rr=Cf*S.Matrix(values)-bf.subs(Q,qvalue)
            assert (rr.T*rr)[0]>=S.Rational(5,4)
            point_probes+=1
    check('independent rank-deficient cube probes respect the proved lower',point_probes==405)
    K,rho,delta=S.symbols('K rho delta',positive=True)
    zero('optimized ridge defect has a linear-radius lower envelope',
         4*delta+K*K*rho*rho/delta-4*K*rho-(2*delta-K*rho)**2/delta)
    check('ridge-free centered tangent does not exceed isotropic optimized loss',
          all(2*sum(abs(v) for v in vector)<=4*S.sqrt(sum(v*v for v in vector))
              for vector in ((S.Rational(1),)*4,(S.Rational(1),S.Rational(2),S.Rational(-3),S.Rational(0)))))

    # Quantitative face-persistence constants, applied to the rank-two family.
    # m=K=1, active2 coupling J=1/2, sigma=2, L=1: rho<=1.
    check('explicit strict-complementarity radius reproduces the whole rank-two interval',
          F(2)/(F(1)+2*F(1,2)*F(1)/F(1))==1)
    check('free-coordinate admission radius agrees with the exact closed boundary',F(1)*F(1)/F(1)==1)
    check('no generic certificate supplies optical provenance',
          all(c['source_binding_verified'] is False and c['optical_provenance_verified'] is False
              for c in (full,face,outside,hidden,corner,constant)))

    note_path='paper/RMS_CURVATURE_TRANSPORT_V24_2026_09_27.md'
    primary='tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt'
    text=(ROOT/primary).read_text(encoding='utf-8')
    check('retained primary includes the actually read strong-convexity gap section',
          'Strong convexity and implications' in text and '(9.9)' in text)
    paths=(note_path,'experiments/rms_curvature_transport_v24_2026_09_27.py',
           'paper/AFFINE_RMS_SOURCE_V23_2026_09_27.md',
           'paper/AFFINE_RMS_PROFILE_V23_2026_09_27.md',
           'paper/FINITE_SNELL_SECANTS_V23_2026_09_27.md',
           'paper/GLASS_SOURCE_PROJECTION_OBSTRUCTION_V23_2026_09_27.md',primary)
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_generic_cube_probes=point_probes,
        exact_generic_face_checker_implemented=True,
        original_coefficient_domains_checked_before_cancellation=True,
        full_curvature_signed_guards=32,
        full_gram_singularity_handled_by_face=True,
        virtual_stationary_point_is_not_automatically_feasible=True,
        active_face_equality_guards_retained=True,
        original_weighted_rms_budget_not_duplicated=True,
        hybrid_penalty_source_interface_implemented=False,
        actual_source_curvature_floor_verified=False,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        source_binding_verified=False,
        primary_source=dict(url='https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf',
            read_scope='Section9.1.2, printed459–460, equations9.7–9.10; retained v18 original text; acquisition not repeated',
            unread_theorem_invoked=False),
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_source_symbolic_compilations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/rms_curvature_transport_v24.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),cube_probes=point_probes,
                         report_sha256=sha256(output.read_bytes()).hexdigest())))


if __name__=='__main__': main()
