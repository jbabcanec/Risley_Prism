"""Exact projection for the convex five-feature physical coordinate domain.

Only at most four scalar quadratic pieces are required. A rational inner
polytope also handles enclosed algebraic gains and gives a certified error
relative to the exact projection while keeping the output physical. No
measured Taylor coefficients or physical feature contraction are assumed.
"""
from fractions import Fraction as F
from itertools import product


def _clip(v,lo,hi):return min(max(v,lo),hi)


def _domain(gain_intercepts,gain_slopes,constant_x_interval,constant_y_interval,wedge_sine_upper):
    alpha,beta=tuple(map(F,gain_intercepts)),tuple(map(F,gain_slopes))
    cx,cy=tuple(map(F,constant_x_interval)),tuple(map(F,constant_y_interval))
    a=F(wedge_sine_upper)
    if len(alpha)!=3 or len(beta)!=3 or len(cx)!=2 or len(cy)!=2:
        raise ValueError('Expected three affine gains and two constant intervals')
    if a<0 or cx[0]>cx[1] or cy[0]>cy[1]:raise ValueError('Invalid domain')
    if any(min(al+be*cx[0],al+be*cx[1])<=0 for al,be in zip(alpha,beta)):
        raise ValueError('Every affine gain must be positive on the whole interval')
    return alpha,beta,cx,cy,a


def project_five_features(proposal,*,gain_intercepts,gain_slopes,
                          constant_x_interval,constant_y_interval,wedge_sine_upper,
                          weights=(1,1,1,1,1)):
    """Weighted Euclidean projection of(Cx,Cy,l1,l2,l3) onto its polytope.

    Domain: Cx and Cy in their intervals, |li|<=a*(alpha_i+beta_i*Cx).
    The norm squared is sum(weights_i*(point_i-proposal_i)^2), with positive
    rational weights. For fixed Cx all other coordinates clip explicitly.
    Each of the three remaining hinge penalties changes formula at most
    once, leaving at most four scalar quadratic intervals.
    """
    alpha,beta,cx,cy,a=_domain(gain_intercepts,gain_slopes,constant_x_interval,
                             constant_y_interval,wedge_sine_upper)
    v,w=tuple(map(F,proposal)),tuple(map(F,weights))
    if len(v)!=5 or len(w)!=5 or min(w)<=0:raise ValueError('Expected five coordinates and positive weights')
    breaks={cx[0],cx[1]}
    if a:
        for vi,al,be in zip(v[2:],alpha,beta):
            if be:
                split=(abs(vi)/a-al)/be
                if cx[0]<split<cx[1]:breaks.add(split)
    breaks=sorted(breaks)
    candidates=set(breaks)
    pieces=[]
    for lo,hi in zip(breaks,breaks[1:]):
        mid=(lo+hi)/2
        active=[i for i in range(3) if abs(v[i+2])>a*(alpha[i]+beta[i]*mid)]
        denominator=w[0]+sum((w[i+2]*a*a*beta[i]*beta[i] for i in active),F(0))
        numerator=w[0]*v[0]+sum((w[i+2]*a*beta[i]*(abs(v[i+2])-a*alpha[i]) for i in active),F(0))
        root=numerator/denominator
        candidates.add(_clip(root,lo,hi))
        pieces.append(dict(interval=(lo,hi),active_wedges=tuple(active),quadratic_root=root))
    y=_clip(v[1],*cy)
    def point(c):
        bounds=tuple(a*(al+be*c) for al,be in zip(alpha,beta))
        return (c,y)+tuple(_clip(vi,-b,b) for vi,b in zip(v[2:],bounds))
    def objective(p):return sum((wi*(pi-vi)**2 for wi,pi,vi in zip(w,p,v)),F(0))
    p=min((point(c) for c in candidates),key=objective)
    # This is a separate exact variational certificate, independent of the
    # piecewise-quadratic derivative calculations that produced the point.
    certificate=certify_five_feature_projection(v,p,gain_intercepts=alpha,gain_slopes=beta,
        constant_x_interval=cx,constant_y_interval=cy,wedge_sine_upper=a,weights=w)
    assert certificate['projection_certified']
    return dict(point=p,squared_weighted_distance=objective(p),quadratic_piece_count=len(pieces),
                quadratic_pieces=tuple(pieces),certificate=certificate,
                arithmetic='exact rational field operations and ordered comparisons',
                algebraic_gain_execution_implemented=False,optical_record_evaluations=0)


def certify_five_feature_projection(proposal,point,*,gain_intercepts,gain_slopes,
                                   constant_x_interval,constant_y_interval,wedge_sine_upper,
                                   weights=(1,1,1,1,1)):
    """Check the projection variational inequality at all polytope vertices.

    K is the convex hull of its two endpoint three-boxes, times the Cy
    interval. The objective gradient is affine in a competitor, so at most
    32 exact vertex signs prove the full projection optimality condition.
    """
    alpha,beta,cx,cy,a=_domain(gain_intercepts,gain_slopes,constant_x_interval,
                             constant_y_interval,wedge_sine_upper)
    v,p,w=tuple(map(F,proposal)),tuple(map(F,point)),tuple(map(F,weights))
    if len(v)!=5 or len(p)!=5 or len(w)!=5 or min(w)<=0:raise ValueError('Invalid projection inputs')
    feasible=(cx[0]<=p[0]<=cx[1] and cy[0]<=p[1]<=cy[1]
              and all(abs(pi)<=a*(al+be*p[0]) for pi,al,be in zip(p[2:],alpha,beta)))
    if not feasible:return dict(projection_certified=False,feasible=False)
    normal=tuple(wi*(vi-pi) for wi,vi,pi in zip(w,v,p))
    signs=[]
    for c,y,sgn in product(cx,cy,product((-1,1),repeat=3)):
        vertex=(c,y)+tuple(s*a*(al+be*c) for s,al,be in zip(sgn,alpha,beta))
        signs.append(sum((ni*(xi-pi) for ni,xi,pi in zip(normal,vertex,p)),F(0)))
    maximum=max(signs)
    return dict(projection_certified=maximum<=0,feasible=True,
                maximum_vertex_variational_value=maximum,vertex_checks=len(signs),
                strictly_convex_objective=True)


def project_enclosed_five_features(proposal,*,gain_intercept_intervals,gain_slope_intervals,
                                   constant_x_offset_interval,constant_y_offset_interval,
                                   wedge_sine_upper,source_halfwidth=5,weights=(1,1,1,1,1)):
    """Physical rational projection with certified algebraic-coefficient error.

    The true domain has Cx in ox+/-source_halfwidth, Cy in oy+/-halfwidth,
    and |li|<=a*(alpha_i+beta_i*Cx). Exact rational enclosures contain its
    possibly algebraic alpha,beta,ox,oy. A rational inner polytope lies in
    EVERY enclosed domain. Its exact projection therefore stays physical.
    A Hausdorff bound controls error relative to the true projection.
    This routine does not compute the physical gain enclosures itself.
    """
    from .constructive_rotor_tolerances import _sqrt_upper
    def pair(value):
        if len(value)!=2:raise ValueError('Expected an interval pair')
        lo,hi=map(F,value)
        if lo>hi:raise ValueError('Reversed interval')
        return lo,hi
    alpha,beta=tuple(map(pair,gain_intercept_intervals)),tuple(map(pair,gain_slope_intervals))
    ox,oy=pair(constant_x_offset_interval),pair(constant_y_offset_interval)
    h,a=F(source_halfwidth),F(wedge_sine_upper)
    w=tuple(map(F,weights))
    if len(alpha)!=3 or len(beta)!=3 or h<=0 or a<0 or len(w)!=5 or min(w)<=0:
        raise ValueError('Invalid enclosed feature domain')
    inner_x=(ox[1]-h,ox[0]+h);inner_y=(oy[1]-h,oy[0]+h)
    if inner_x[0]>inner_x[1] or inner_y[0]>inner_y[1]:
        raise ValueError('Coefficient enclosures leave no common source interval')
    c0=sum(ox)/2
    M=h+(ox[1]-ox[0])/2
    inner_alpha=[];inner_beta=[];gain_errors=[]
    dx,dy=ox[1]-ox[0],oy[1]-oy[0]
    for al,be in zip(alpha,beta):
        b0=sum(be)/2;rb=(be[1]-be[0])/2
        g0=(al[0]+min(be[0]*c0,be[1]*c0),al[1]+max(be[0]*c0,be[1]*c0))
        # On the whole outer Cx interval, |Cx-c0|<=M. The affine lower
        # gain is pointwise below every admissible true affine gain.
        inner_alpha.append(g0[0]-rb*M-b0*c0)
        inner_beta.append(b0)
        gain_errors.append(g0[1]-g0[0]+2*rb*M)
    result=project_five_features(proposal,gain_intercepts=inner_alpha,gain_slopes=inner_beta,
        constant_x_interval=inner_x,constant_y_interval=inner_y,wedge_sine_upper=a,weights=w)
    # For any true-domain point: clip Cx,Cy into the common source intervals,
    # then clip each linear into the smaller affine bound. This supplies a
    # nearby inner-domain point with the following componentwise errors.
    dl=tuple(a*(max(abs(b[0]),abs(b[1]))*dx+e) for b,e in zip(beta,gain_errors))
    radii=(dx,dy)+dl
    delta=_sqrt_upper(sum((wi*r*r for wi,r in zip(w,radii)),F(0)))
    D=_sqrt_upper(result['squared_weighted_distance'])
    # p=Proj_K(v), q=Proj_Kminus(v). Since q in K, the projection inequality
    # gives ||q-p||^2 <= ||v-q||^2-||v-p||^2 <= 2*dist(v,K)*delta+delta^2.
    # D>=dist(v,K), because the returned q is feasible in K.
    error=_sqrt_upper(2*D*delta+delta*delta)
    return dict(point=result['point'],rational_inner_projection=result,
                guaranteed_feasible_for_every_enclosed_domain=True,
                inner_domain_is_subset_of_true_domain=True,
                directed_Hausdorff_error_upper=delta,
                coordinate_approximation_bounds=radii,
                exact_projection_error_upper=error,
                coefficient_enclosures_are_required=True,
                projection_accuracy_trusted=False,optical_record_evaluations=0)


def physical_feature_domain_enclosures(free,*,bits=160):
    """Enclose the five-feature domain for seven exact rational free values.

    Order: n1,n2,n3,d,g,tx,ty, with beam TANGENTS. The rational outer beam
    range is accepted; exact native membership of a proposed physical output
    remains a separate check. Only flat algebra is evaluated, no scan.
    """
    from .validated_arithmetic import DyadicContext
    v=tuple(map(F,free))
    if (len(v)!=7 or any(not F(13,10)<=n<=F(1.8) for n in v[:3]) or
        not 50<=v[3]<=200 or not 2<=v[4]<=15 or any(abs(t)>F(7,15) for t in v[5:])):
        raise ValueError('Free values leave the declared physical outer prior')
    I=DyadicContext(bits).interval
    n=list(map(I,v[:3]));d,g=I(v[3]),I(v[4]);offsets=[]
    alpha=beta=None
    for axis,t0 in enumerate(v[5:]):
        t=I(t0);tt=t*t;H=1+tt
        k=[(ni*ni+(ni*ni-1)*tt).sqrt() for ni in n]
        offsets.append(t*(6+2*g+d+sum((3/ki for ki in k),I(0))))
        if axis==0:
            alpha=[];beta=[]
            for i in range(3):
                air=d+(2-i)*g
                lever=air+sum((3/kj for kj in k[i+1:]),I(0))
                alpha.append((k[i]-1)*(air*H+sum((3*(kj*kj+tt)/(kj*kj*kj) for kj in k[i+1:]),I(0))
                                         +tt*lever/k[i]))
                beta.append(-(k[i]-1)*t/k[i])
    pair=lambda x:(x.lower,x.upper)
    return dict(gain_intercept_intervals=tuple(map(pair,alpha)),gain_slope_intervals=tuple(map(pair,beta)),
                constant_x_offset_interval=pair(offsets[0]),constant_y_offset_interval=pair(offsets[1]))


def projected_feature_error_bound(contraction,initial_distance,input_feature_error,
                                 iterations,*,each_projection_error=0):
    """Finite projected feature-correction error, conditional on q<1.

    Phi(z)=z+r(z), Lip(r)<=q in this projection's Hilbert norm. A true point
    z* in K gives exact feature b*=Phi(z*). Iterate Proj_K(b-r(z)); the
    per-update execution error, if used, is charged after projection. EVERY
    approximate returned iterate must remain in K, so the next remainder
    evaluation stays in the domain of the proved Lipschitz bound.
    This proves a feature-coordinate error bound, not full scan recovery.
    """
    q,d0,eta,mu=map(F,(contraction,initial_distance,input_feature_error,each_projection_error))
    if not 0<=q<1 or min(d0,eta,mu)<0 or not isinstance(iterations,int) or iterations<0:
        raise ValueError('Expected q in[0,1), nonnegative errors and finite iterations')
    point=q**iterations*d0+(eta+mu)*(1-q**iterations)/(1-q)
    residual=(1+q)*point+eta
    return dict(feature_coordinate_error_upper=point,feature_residual_upper=residual,
                iterations=iterations,contraction_is_a_required_premise=True,
                approximate_iterates_must_remain_feasible=True,
                full_scan_compatibility_proved=False)
