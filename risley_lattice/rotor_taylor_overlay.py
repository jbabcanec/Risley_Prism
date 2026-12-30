"""Whole-interval temporal coupling for the independent-axis optical graph.

The exact recurrence has complex multiplier R(h)=(1+i*h)/(1-i*h).
For h=c+r*z, every sample uses the SAME powers of z and initial rotor.
The added quadratic graph is a necessary outer enclosure, not a fit, an
existence test, or a recovery certificate. Bounds supplied by the caller
must cover its entire component; no candidate or observations are read.

For k>=1 the Taylor tail of R(c+r*z)**k after degree d is bounded by
binom(2*k+d,d+1)*r**(d+1)/(1-q), q=r*(2*k+d+1)/(d+2).
Indeed, after factoring the unit-modulus R(c)**k, the absolute coefficients
are majorized coefficientwise by (1-t)**(-2*k), with t=r*abs(z).
The coefficient ratios after degree d+1 decrease and are at most q.
Interval rounding of every retained coefficient is separately included.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb

from .algebraic_graph import Polynomial as P, Constraint
from .reduced_transfer_graph import ReducedTransferGraph
from .validated_arithmetic import DyadicContext


def _exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise ValueError('Exact rational endpoints required')
    return F(value)


def tail_bound(k, radius, degree):
    """Rational uniform complex tail bound for abs(z)<=1 (including ends)."""
    if type(k) is not int or k < 0 or type(degree) is not int or degree < 0:
        raise ValueError('Nonnegative sample index and degree required')
    radius = _exact(radius)
    if not 0 <= radius < 1:
        raise ValueError('Radius must be in [0,1)')
    if k == 0 or radius == 0:
        return F(0)
    n = degree+1
    ratio = radius*F(2*k+n, n+1)
    if ratio >= 1:
        raise ValueError('The chosen degree does not give a geometric tail')
    return F(comb(2*k+n-1, n))*radius**n/(1-ratio)


def coefficient_enclosures(center, radius, samples, *, degree=18, bits=160):
    """Directed dyadic enclosures of each complex Taylor coefficient.

    (1+h*h) d(R(h)**k)/dh = 2*i*k*R(h)**k gives the three-term
    recurrence below. No floating-point trigonometric function is used.
    """
    center, radius = _exact(center), _exact(radius)
    if type(samples) is not int or samples < 1 or type(degree) is not int or degree < 1:
        raise ValueError('Positive sample count and degree required')
    if not 0 < radius < 1:
        raise ValueError('Positive radius below one required')
    tail_bound(samples-1, radius, degree)
    I = DyadicContext(bits).interval
    den = 1+center*center
    cr, ci = I((1-center*center)/den), I(2*center/den)
    re, im = I(1), I(0)
    for k in range(samples):
        coeff = [(re, im)]
        for j in range(degree):
            ar, ai = coeff[j]
            br, bi = coeff[j-1] if j else (I(0), I(0))
            scale = den*(j+1)
            nr = (-2*k*radius*ai-2*center*radius*j*ar-radius*radius*(j-1)*br)/scale
            ni = (2*k*radius*ar-2*center*radius*j*ai-radius*radius*(j-1)*bi)/scale
            coeff.append((nr, ni))
        yield k, tuple(coeff), tail_bound(k, radius, degree)
        re, im = re*cr-im*ci, re*ci+im*cr


@lru_cache(maxsize=40)
def _bernstein_weights(degree):
    """Exact power-z to Bernstein-t weights after z=2*t-1."""
    return tuple(tuple(sum((F(comb(j,l)*(-1)**(j-l)*2**l*comb(i,l),comb(degree,l))
                            for l in range(min(i,j)+1)),F(0))
                       for j in range(degree+1)) for i in range(degree+1))


def polynomial_range(coefficients):
    """Necessary range on [-1,1] from the exact Bernstein convex-hull identity."""
    values=tuple(map(_exact,coefficients))
    if not values:raise ValueError('A nonempty coefficient sequence is required')
    bernstein=tuple(sum((w*v for w,v in zip(row,values)),F(0))
                    for row in _bernstein_weights(len(values)-1))
    return min(bernstein),max(bernstein)


def _product_range(left,right):
    corners=[a*b for a in left for b in right]
    return min(corners),max(corners)


def add_rotor_taylor_overlay(graph, bounds, *, degree=18, bits=160):
    """Append necessary quadratic temporal constraints; return extended bounds.

    Existing recurrences/physical constraints are retained. This intentionally
    mutates only the caller's newly constructed graph. Apply source-authenticated
    overlays BEFORE this extension. Physical bounds are not contracted here.
    """
    if not isinstance(graph, ReducedTransferGraph) or graph.dt != F(1,20):
        raise ValueError('Expected the independent-axis reduced transfer graph')
    if type(degree) is not int or not 1 <= degree <= 40:
        raise ValueError('Expected degree in [1,40]')
    DyadicContext(bits)  # Validate precision before mutating the caller's graph.
    count = len(graph.variable_names)
    if len(set(graph.variable_names)) != count or any(n.startswith('temporal_') for n in graph.variable_names):
        raise ValueError('Malformed or previously extended graph')
    box = {j: tuple(map(_exact, bounds[j])) for j in range(count)}
    if any(lo >= hi for lo, hi in box.values()):
        raise ValueError('Every bound must have positive width')
    names = {name: j for j, name in enumerate(graph.variable_names)}
    # Authenticate the exact recurrence being enclosed, rather than trusting names.
    by_label = {c.label: c for c in graph.equalities}
    def var(name):
        return P.variable(names[name])
    def identity(label, expected):
        actual = by_label.get(label)
        if actual is None or actual.relation != 'eq' or actual.polynomial.terms != expected.terms:
            raise ValueError('Changed rotor identity: '+label)
    domains=[]
    for i in range(3):
        h, hh, cs, sn = [var(n) for n in (f'h{i+1}',f'h2_{i}',f'cstep_{i}',f'sstep_{i}')]
        identity(f'h2_{i}:value',hh-h*h)
        identity(f'cstep_{i}:ratio',cs*(1+hh)-(1-hh))
        identity(f'sstep_{i}:ratio',sn*(1+hh)-2*h)
        for k in range(1,graph.n_samples):
            u,w,up,wp=[var(n) for n in (f'U_{i}_{k}',f'W_{i}_{k}',f'U_{i}_{k-1}',f'W_{i}_{k-1}')]
            identity(f'U_{i}_{k}:value',u-cs*up+sn*wp)
            identity(f'W_{i}_{k}:value',w-sn*up-cs*wp)
        lo,hi=box[names[f'h{i+1}']]
        c,r=(lo+hi)/2,(hi-lo)/2
        tail_bound(graph.n_samples-1,r,degree)
        domains.append((c,r))
    initial_eq,initial_ub=len(graph.equalities),len(graph.inequalities)
    receipts=[];port_updates=0
    for i,(center,radius) in enumerate(domains):
        h=var(f'h{i+1}')
        z=graph._assign_bounded(f'temporal_{i}_power_1',h-center,(-1,1),radius)
        powers=[P.constant(1),z]
        for j in range(2,degree+1):
            powers.append(graph._assign_bounded(f'temporal_{i}_power_{j}',powers[-1]*z,
                                               (0 if j%2==0 else -1,1)))
        u0,w0=var(f'U_{i}_0'),var(f'W_{i}_0')
        ucap=max(map(abs,box[names[f'U_{i}_0']]))
        wcap=max(map(abs,box[names[f'W_{i}_0']]))
        max_tail,max_error=F(0),F(0)
        for k,coeff,tail in coefficient_enclosures(center,radius,graph.n_samples,degree=degree,bits=bits):
            real=P.constant(0);imag=P.constant(0)
            re_err,im_err=tail,tail
            for power,(re,im) in zip(powers,coeff):
                real+=re.midpoint*power;imag+=im.midpoint*power
                re_err+=re.width/2;im_err+=im.width/2
            errors=(ucap*re_err+wcap*im_err,ucap*im_err+wcap*re_err)
            targets=(u0*real-w0*imag,u0*imag+w0*real)
            # Contract the auxiliary port boxes as well as adding rows. Loose
            # port boxes otherwise weaken every downstream McCormick product.
            rr=polynomial_range([pair[0].midpoint for pair in coeff])
            ir=polynomial_range([pair[1].midpoint for pair in coeff])
            rr=(max(F(-1),rr[0]-re_err),min(F(1),rr[1]+re_err))
            ir=(max(F(-1),ir[0]-im_err),min(F(1),ir[1]+im_err))
            ub=box[names[f'U_{i}_0']];wb=box[names[f'W_{i}_0']]
            ur,wi=_product_range(ub,rr),_product_range(wb,ir)
            ui,wr=_product_range(ub,ir),_product_range(wb,rr)
            ports=((ur[0]-wi[1],ur[1]-wi[0]),(ui[0]+wr[0],ui[1]+wr[1]))
            for axis,port in zip(('U','W'),ports):
                j=names[f'{axis}_{i}_{k}'];lo,hi=box[j]
                tight=(max(lo,port[0]),min(hi,port[1]))
                if tight[0]>tight[1]:raise ArithmeticError('Empty certified temporal port intersection')
                if tight!=(lo,hi):port_updates+=1
                box[j]=tight
            for axis,target,error in zip(('U','W'),targets,errors):
                residual=var(f'{axis}_{i}_{k}')-target
                if k:  # k=0 is the existing initial rotor, exactly.
                    graph.inequalities.extend((Constraint(f'temporal_{i}_{k}_{axis}:upper',error-residual,'ge'),
                                               Constraint(f'temporal_{i}_{k}_{axis}:lower',error+residual,'ge')))
            max_tail=max(max_tail,tail);max_error=max(max_error,*errors)
        receipts.append(dict(prism=i,center=center,radius=radius,degree=degree,
                             uniform_complex_tail=max_tail,uniform_port_error=max_error))
    for j in range(count,len(graph.variable_names)):
        box[j]=graph.rational_bounds[j]
    return dict(bounds=box,components=tuple(receipts),added_variables=len(graph.variable_names)-count,
                added_equalities=len(graph.equalities)-initial_eq,
                added_inequalities=len(graph.inequalities)-initial_ub,
                original_rotor_port_bounds_tightened=port_updates,
                all_original_constraints_retained=True,physical_parameters_fixed=0,
                full18_recovery_claimed=False,physical_existence_claimed=False,
                domain_obligation='Caller-proved whole component bounds; no local candidate box')
