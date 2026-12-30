"""Complete exact distance-branch decomposition for last-prism observables.

This is rational polynomial/root-isolation algebra, never an optical-record
solver. It does not presume connectedness of the admissible beam branch.
The derivative theorems used here are proved in observable_hardware_route.
"""
from fractions import Fraction as F
from dataclasses import dataclass
import sympy as S

TANGENT_OUTER = F(7, 15)
DISTANCE_COMPONENT_COUNT_UPPER = 25
DISTANCE_RATIO_BAND_COMPONENT_COUNT_UPPER = 47


def last_ratio_intervals(linear_interval, quadratic_interval, cubic_interval=None):
    """Rational outer ratio bands from supplied physical coefficient bands.

    The linear interval must exclude zero. Correlations are conservatively
    discarded, never assumed independent physical measurements. These input
    bands still require a justified finite-record extraction mechanism.
    """
    if (len(linear_interval)!=2 or len(quadratic_interval)!=2 or
        (cubic_interval is not None and len(cubic_interval)!=2)):
        raise ValueError('Expected coefficient endpoint pairs')
    ell=tuple(map(F,linear_interval));quad=tuple(map(F,quadratic_interval))
    cubic=None if cubic_interval is None else tuple(map(F,cubic_interval))
    if ell[0]>ell[1] or quad[0]>quad[1] or (cubic is not None and cubic[0]>cubic[1]):
        raise ValueError('Reversed coefficient interval')
    if ell[0]<=0<=ell[1]:
        raise ValueError('The last linear coefficient interval must exclude zero')
    ratios=[q/l**2 for q in quad for l in ell]
    answer=dict(quadratic_ratio_interval=(min(ratios),max(ratios)),
                shared_linear_correlation_retained=False,
                physical_coefficient_bands_required=True)
    if cubic is not None:
        ratios=[c/l**3 for c in cubic for l in ell]
        answer['cubic_ratio_interval']=(min(ratios),max(ratios))
    return answer


def _fraction(x):
    return F(int(S.numer(x)), int(S.denom(x)))


def _primitive(poly, variable):
    p = S.Poly(poly, variable, domain=S.QQ)
    return p.clear_denoms(convert=True)[1].primitive()[1]


def last_ratio_boundary_polynomials(index, constant, ratio):
    """Exact necessary boundary equations, retaining the positive radical.

    The raw equation is A(d)*sqrt(D(d))+B(d)=0. Its rational norm B^2-A^2D
    supplies candidate roots only; the sign-aware classification below
    removes the negative-radical roots and other extraneous boundaries.
    """
    n, C, r = map(S.Rational, map(F, (index, constant, ratio)))
    d, k, v = S.symbols('d k v')
    output = {}
    for sign in (-1, 1):
        t = S.Rational(sign*7, 15)
        H = 1+t*t
        Q = C-d*t
        raw = (2*r*(k-1)*(k*d*H-Q*t)**2
               -k*k*d*t*H*(3*k-1)+2*Q*(k*k*H+t*t))
        radical = n*n+(n*n-1)*t*t
        rem = S.Poly(S.rem(raw, k*k-radical, k), k)
        A, B = rem.coeff_monomial(k), rem.coeff_monomial(1)
        norm = _primitive(B*B-A*A*radical, d)
        assert not norm.is_zero and norm.degree() <= 4
        output['beam_'+str(sign)] = dict(A=S.Poly(A,d), B=S.Poly(B,d),
                                        radical=S.Poly(radical,d), norm=norm)
    for sign in (-1, 1):
        Q = S.Rational(sign*25)
        a = C-Q
        # Substitute t=a/d and k=v/d into the same cleared ratio equation;
        # multiplication by d^5 preserves its sign for d>0.
        t = a/d
        H = 1+t*t
        raw = S.cancel(d**5*(2*r*(v/d-1)*(v*H-Q*t)**2
               -(v/d)**2*d*t*H*(3*v/d-1)+2*Q*((v/d)**2*H+t*t)))
        radical = n*n*d*d+(n*n-1)*a*a
        rem = S.Poly(S.rem(raw, v*v-radical, v), v)
        A, B = rem.coeff_monomial(v), rem.coeff_monomial(1)
        norm = _primitive(B*B-A*A*radical, d)
        assert not norm.is_zero and norm.degree() <= 14
        assert all(power[0] % 2 == 0 for power, _ in norm.terms())
        output['position_'+str(sign)] = dict(A=S.Poly(A,d), B=S.Poly(B,d),
                                            radical=S.Poly(radical,d), norm=norm)
    switches = tuple(_primitive(C+q*25+s*S.Rational(7,15)*d, d)
                     for q in (-1,1) for s in (-1,1))
    return dict(variable=d, boundaries=output, switches=switches,
                positive_boundary_root_count_upper=22,
                positive_switch_root_count_upper=2,
                distance_component_count_upper=DISTANCE_COMPONENT_COUNT_UPPER)


def _polynomial_interval(poly, lo, hi):
    """Outward rational Horner enclosure; no floating operations."""
    lower = upper = F(0)
    for coefficient in poly.all_coeffs():
        products = (lower*lo, lower*hi, upper*lo, upper*hi)
        cc = _fraction(coefficient)
        lower, upper = min(products)+cc, max(products)+cc
    return lower, upper


@dataclass
class _ExactPoint:
    """A rational point or the unique real root in a rational interval."""
    polynomial: object
    lower: F
    upper: F

    def __post_init__(self):
        self.lower,self.upper=F(self.lower),F(self.upper)
        if self.lower>self.upper:
            raise ValueError('Reversed algebraic isolating interval')
        if self.lower==self.upper:
            return
        # Sympy's real-root isolation may return a nonrational target in
        # (a,b) with ANOTHER rational root at a or b. Closed-interval gcd
        # root counts would confuse that neighbor with the target. Remove
        # those endpoint factors from this point's defining polynomial;
        # rational targets are represented separately by a==b and retained.
        variable=self.polynomial.gen
        removed_endpoint_factor=False
        for endpoint in (self.lower,self.upper):
            while self.polynomial.degree()>0 and self.polynomial.eval(S.Rational(endpoint))==0:
                factor=S.Poly(variable-S.Rational(endpoint),variable,domain=S.QQ)
                self.polynomial=self.polynomial.exquo(factor)
                removed_endpoint_factor=True
        if (self.polynomial.degree()<1 or
            (removed_endpoint_factor and self.polynomial.count_roots(
                S.Rational(self.lower),S.Rational(self.upper))!=1)):
            raise ValueError('Expected exactly one target root in the open isolating interval')

    def sign(self, poly):
        p = S.Poly(poly, self.polynomial.gen, domain=S.QQ)
        if p.is_zero:
            return 0
        if self.lower == self.upper:
            value = p.eval(S.Rational(self.lower))
            return int(S.sign(value))
        common = S.gcd(self.polynomial, p)
        if common.degree() > 0 and common.count_roots(
                S.Rational(self.lower), S.Rational(self.upper)):
            return 0
        # The preceding exact gcd test excludes zero. Rational interval
        # refinement must therefore terminate; no epsilon decides a sign.
        while True:
            lo, hi = _polynomial_interval(p, self.lower, self.upper)
            if lo > 0:
                return 1
            if hi < 0:
                return -1
            width = (self.upper-self.lower)/2
            lo, hi = self.polynomial.refine_root(S.Rational(self.lower),
                S.Rational(self.upper), eps=S.Rational(width), check_sqf=False)
            self.lower, self.upper = _fraction(lo), _fraction(hi)

    def radical_sign(self, boundary):
        A, B, D = (boundary[key] for key in ('A','B','radical'))
        sa, sb = self.sign(A), self.sign(B)
        assert self.sign(D) > 0
        if not sa:
            return sb
        if not sb or sa == sb:
            return sa
        # Here the two summands have opposite signs. This exact rational
        # comparison retains the positive branch of the square root.
        return sb*self.sign(B*B-A*A*D)

    def evidence(self):
        return dict(isolating_interval=(self.lower,self.upper),
                    polynomial_coefficients=tuple(_fraction(c) for c in self.polynomial.all_coeffs()),
                    exact_rational=self.lower if self.lower == self.upper else None)


def last_distance_components(index, constant, quadratic_ratio, *,
                             root_width=F(1,10**12)):
    """Return every closed connected component of the fixed-ratio domain.

    n,C,R must be exact rationals, e.g. exact representations of declared
    coefficient values. The domain is 50<=d<=200, |t|<=7/15, |C-dt|<=25.
    No narrow hardware or beam center is given. Components may be points.
    Output endpoints are exact real algebraic numbers represented by a
    rational polynomial and an isolating interval. Ratios from uncertain
    coefficients require a separate interval extension, not this routine.

    There is at most one beam for each distance. On each returned component
    the corresponding cubic/linear-cubed ratio strictly decreases, so a
    further supplied cubic ratio has at most one solution per component.
    """
    R=F(quadratic_ratio)
    return _distance_ratio_components(index,constant,(R,R),root_width=root_width)


def last_distance_ratio_band_components(index, constant, quadratic_ratio_interval, *,
                                        root_width=F(1,10**12)):
    """Complete distance domain for Rlo<=quadratic/linear^2<=Rhi.

    The index and constant remain exact rationals. The ratio endpoints are
    exact rationals and may coincide. At most47 components suffice for a
    proper band (25 for a single ratio). The beam fiber can now be an
    interval: neither a unique beam nor a unique distance for a cubic ratio
    is claimed. This band must already enclose the physical Taylor ratio.
    """
    if len(quadratic_ratio_interval)!=2:
        raise ValueError('Expected lower and upper quadratic-ratio endpoints')
    return _distance_ratio_components(index,constant,quadratic_ratio_interval,
                                       root_width=root_width)


def _distance_ratio_components(index,constant,quadratic_ratio_interval,*,root_width):
    n,C=map(F,(index,constant))
    Rlo,Rhi=map(F,quadratic_ratio_interval)
    if not F(13,10) <= n <= F(181,100) or F(root_width) <= 0:
        raise ValueError('Expected the native rational index outer range and positive root width')
    if Rlo>Rhi:
        raise ValueError('Reversed quadratic-ratio interval')
    exact_ratio=Rlo==Rhi
    component_cap=(DISTANCE_COMPONENT_COUNT_UPPER if exact_ratio else
                   DISTANCE_RATIO_BAND_COMPONENT_COUNT_UPPER)
    if abs(C) > 25+200*TANGENT_OUTER:
        return dict(components=(),component_count=0,complete=True,
                    reason='The beam/position strip is empty for every allowed distance',
                    distance_component_count_upper=component_cap,
                    quadratic_ratio_interval=(Rlo,Rhi),
                    optical_record_evaluations=0)
    equations = last_ratio_boundary_polynomials(n,C,Rlo)
    upper_equations = (equations if exact_ratio else
                       last_ratio_boundary_polynomials(n,C,Rhi))
    d = equations['variable']
    lower_boundaries,upper_boundaries=equations['boundaries'],upper_equations['boundaries']
    boundaries={('lower/'+name):b for name,b in lower_boundaries.items()}
    if not exact_ratio:
        boundaries.update({('upper/'+name):b for name,b in upper_boundaries.items()})
    polys = [b['norm'] for b in boundaries.values()]+list(equations['switches'])
    union = _primitive(S.prod(p.as_expr() for p in polys),d).sqf_part()
    rational_point = lambda x: _ExactPoint(S.Poly(d-S.Rational(x),d),F(x),F(x))
    nodes = [rational_point(50)]
    for (lo,hi),multiplicity in union.intervals(eps=S.Rational(F(root_width)),inf=50,sup=200):
        lo,hi = _fraction(lo),_fraction(hi)
        if lo == hi and lo in (50,200):
            continue
        assert multiplicity == 1 and 50 <= lo <= hi <= 200
        nodes.append(_ExactPoint(union,lo,hi))
    nodes.append(rational_point(200))

    def feasible(point):
        # Strip is nonempty exactly when these two signed affine tests pass.
        if point.sign(S.Poly(C-25-TANGENT_OUTER*d,d)) > 0:
            return False
        if point.sign(S.Poly(C+25+TANGENT_OUTER*d,d)) < 0:
            return False
        lower = ('position_1' if point.sign(S.Poly(C-25+TANGENT_OUTER*d,d)) >= 0
                 else 'beam_-1')
        upper = ('position_-1' if point.sign(S.Poly(C+25-TANGENT_OUTER*d,d)) <= 0
                 else 'beam_1')
        # The model's monotone range must overlap [Rlo,Rhi]:
        # Rhi-R(t_min)>=0 and Rlo-R(t_max)<=0. These need not hold for
        # the same band endpoint, and no nominal-ratio branch is selected.
        return (point.radical_sign(upper_boundaries[lower]) >= 0
                and point.radical_sign(lower_boundaries[upper]) <= 0)

    node_flags = [feasible(point) for point in nodes]
    edge_flags = []
    for left,right in zip(nodes,nodes[1:]):
        # Real-root isolation gives disjoint intervals. Equality can only
        # occur at a rational endpoint; refine until a rational gap exists.
        while left.upper >= right.lower:
            for point in (left,right):
                if point.lower != point.upper:
                    lo,hi=point.polynomial.refine_root(S.Rational(point.lower),
                        S.Rational(point.upper),eps=S.Rational((point.upper-point.lower)/4),
                        check_sqf=False)
                    point.lower,point.upper=_fraction(lo),_fraction(hi)
        edge_flags.append(feasible(rational_point((left.upper+right.lower)/2)))
    # Continuity makes the feasible projection closed. A feasible open
    # cell has both endpoints feasible, including tangencies and corners.
    assert all(not flag or (node_flags[i] and node_flags[i+1])
               for i,flag in enumerate(edge_flags))
    components = []
    start = None
    for i,flag in enumerate(node_flags):
        if flag and start is None:
            start=i
        if start is not None and (i == len(nodes)-1 or not edge_flags[i]):
            components.append(dict(lower=nodes[start].evidence(),upper=nodes[i].evidence(),
                singleton=start == i,unique_beam_at_each_distance=exact_ratio,
                unique_beam_at_each_distance_and_fixed_ratio=True,
                at_most_one_distance_for_each_cubic_ratio=exact_ratio))
            start=None
    assert len(components) <= component_cap
    return dict(components=tuple(components),component_count=len(components),complete=True,
                distance_component_count_upper=component_cap,
                quadratic_ratio_interval=(Rlo,Rhi),index_and_constant_exact=True,
                boundary_candidate_count=len(nodes)-2,
                boundary_norm_degrees={name:b['norm'].degree() for name,b in boundaries.items()},
                boundary_square_root_signs_retained=True,
                uncertain_coefficient_boxes_supported=False,
                uncertain_quadratic_ratio_supported=not exact_ratio,
                cubic_ratio_band_constraint_applied=False,
                optical_record_evaluations=0,
                polynomial_cell_signs=tuple(node_flags),open_cell_signs=tuple(edge_flags))


def enclose_last_ratio_band_fiber(index, constant, quadratic_ratio_interval,
                                  distance_interval, *, cubic_ratio_interval=None,
                                  max_depth=8, bits=160):
    """Necessary interval enclosure/exclusion of a candidate (d,t) fiber.

    n and C remain exact. A rational distance interval may be the outer
    isolating hull of a returned algebraic component or any smaller trial
    box. Both ratio bands must already enclose physical Taylor ratios.
    Bounded rational subdivision and outward dyadic arithmetic retain every
    feasible point. An empty result certifies exclusion. A retained box is
    NOT existence, uniqueness, a component decomposition after the cubic
    constraint, or a solution of the nonlinear physical inverse.
    """
    from .validated_arithmetic import DyadicContext
    n,C=map(F,(index,constant))
    if (len(quadratic_ratio_interval)!=2 or len(distance_interval)!=2 or
        (cubic_ratio_interval is not None and len(cubic_ratio_interval)!=2)):
        raise ValueError('Expected exact rational endpoint pairs')
    Rlo,Rhi=map(F,quadratic_ratio_interval)
    dlo,dhi=map(F,distance_interval)
    cubic_band=None if cubic_ratio_interval is None else tuple(map(F,cubic_ratio_interval))
    if (not F(13,10)<=n<=F(181,100) or Rlo>Rhi or dlo>dhi or
        (cubic_band is not None and cubic_band[0]>cubic_band[1]) or
        not isinstance(max_depth,int) or not 0<=max_depth<=24):
        raise ValueError('Invalid index, interval, or finite subdivision depth')
    dlo,dhi=max(dlo,F(50)),min(dhi,F(200))
    ctx=DyadicContext(bits);I=ctx.interval
    class Empty(Exception):pass
    def intersect(value,lo,hi):
        lo,hi=max(value.lower,F(lo)),min(value.upper,F(hi))
        if lo>hi:raise Empty()
        return I(lo,hi)
    def square(value):
        a,b=value.lower,value.upper
        return I(0 if a<=0<=b else min(a*a,b*b),max(a*a,b*b))
    def evaluate(db,tb):
        distance,tangent=I(*db),I(*tb)
        tmin=(I(C-25)/distance).lower
        tmax=(I(C+25)/distance).upper
        tangent=intersect(tangent,max(-TANGENT_OUTER,tmin),min(TANGENT_OUTER,tmax))
        Q=intersect(I(C)-distance*tangent,-25,25)
        source_w=Q/distance
        w=intersect(I(C)/distance-tangent,max(-F(1,2),source_w.lower),
                                              min(F(1,2),source_w.upper))
        tt=square(tangent);H=1+tt
        k=intersect((I(n*n)+I(n*n-1)*tt).sqrt(),F(13,10),2)
        # On the constrained fiber H-w*t/k >= 1-(1/2)(7/15)/(13/10).
        denominator=intersect(H-w*tangent/k,F(32,39),(H-w*tangent/k).upper)
        ratio=(tangent*H*(3*k-1)/2-w*(H+tt/(k*k)))/(
                      (k-1)*denominator*denominator*distance)
        ratio=intersect(ratio,Rlo,Rhi)
        cubic=(H*(k*k-k+1+tt*k*(5*k-3))
                -w*tangent*(H*(3*k-1)+(2*H+1)/k+2*tt/(k*k*k)))/(
                2*(k-1)*(k-1)*denominator*denominator*denominator*distance*distance)
        observed_cubic=(cubic if cubic_band is None else
                        intersect(cubic,*cubic_band))
        return dict(distance_interval=db,tangent_interval=(tangent.lower,tangent.upper),
                    quadratic_ratio_interval=(ratio.lower,ratio.upper),
                    model_cubic_ratio_interval=(cubic.lower,cubic.upper),
                    intersected_cubic_ratio_interval=(observed_cubic.lower,observed_cubic.upper))
    stack=[] if dlo>dhi else [(0,(dlo,dhi),(-TANGENT_OUTER,TANGENT_OUTER))]
    retained=[];evaluated=excluded=0
    while stack:
        depth,db,tb=stack.pop();evaluated+=1
        try:
            box=evaluate(db,tb)
        except Empty:
            excluded+=1
            continue
        tb=box['tangent_interval']
        if depth==max_depth or (db[0]==db[1] and tb[0]==tb[1]):
            retained.append(box)
            continue
        if (db[1]-db[0])/150 >= (tb[1]-tb[0])/(2*TANGENT_OUTER) and db[0]<db[1]:
            mid=sum(db)/2
            stack.extend(((depth+1,(db[0],mid),tb),(depth+1,(mid,db[1]),tb)))
        else:
            mid=sum(tb)/2
            stack.extend(((depth+1,db,(tb[0],mid)),(depth+1,db,(mid,tb[1]))))
    return dict(feasible_possible=bool(retained),exclusion_certified=not retained,
                retained_boxes=tuple(retained),retained_box_count=len(retained),
                evaluated_boxes=evaluated,excluded_boxes=excluded,max_depth=max_depth,
                all_feasible_points_enclosed=True,existence_certified=False,
                cubic_ratio_interval_applied=cubic_band is not None,
                cubic_constraint_test='outward interval range intersection, never monotonicity across R',
                connected_components_after_cubic_constraint_proved=False,
                index_and_constant_exact=True,bits=bits,
                arithmetic='exact integer dyadic intervals and rational subdivision',
                optical_record_evaluations=0)
