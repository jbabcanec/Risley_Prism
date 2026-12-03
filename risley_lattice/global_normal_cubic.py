"""Global normal-incidence hardware readout from exact cubic coefficients.

A mixed-coefficient invariant gives one monotone scalar cubic on the FULL
glass prior. No nearby hardware center or true glass value is supplied.
The dyadic implementation encloses every normal hardware member compatible
with supplied coefficient intervals; it does not assert that such a member
exists, identify moving-record projections with exact jets, or fit optics.
"""
from fractions import Fraction as F

from .validated_arithmetic import Dyadic, DyadicContext


GLASS_LO, GLASS_HI = F(13, 10), F(9, 5)
REQUIRED_CUBICS = ((0, 0, 3), (1, 0, 2), (0, 1, 2),
                   (2, 0, 1), (0, 2, 1), (1, 1, 1), (3, 0, 0))


class NormalReadoutUnresolved(ValueError):
    """Interval arithmetic cannot resolve this readout; not impossibility."""


class NormalJetIncompatible(ValueError):
    """A necessary NORMAL coefficient/prior condition is contradicted."""


def glass_invariant(n):
    n = F(n)
    return 3*(n*n*n+1)/(n*(3*n+1)**2)


def monotone_index_enclosure(rho_lower, rho_upper, *, bits=192, steps=96):
    """All n in[1.3,1.8] whose invariant belongs to the supplied interval.

    glass_invariant' is strictly negative throughout this fixed global
    interval. Two exact-rational bisections enclose the preimage endpoints.
    Empty intersection proves incompatibility only with this normal chart.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError('Expected a positive finite bisection count')
    low, high = F(rho_lower), F(rho_upper)
    if low > high:
        raise ValueError('Reversed invariant interval')
    low = max(low, glass_invariant(GLASS_HI))
    high = min(high, glass_invariant(GLASS_LO))
    if low > high:
        raise NormalJetIncompatible('Invariant misses its full glass-prior range')

    def root_bracket(target):
        left, right = GLASS_LO, GLASS_HI
        for _ in range(steps):
            mid = (left+right)/2
            if glass_invariant(mid) > target:
                left = mid
            else:
                right = mid
        return left, right

    left = root_bracket(high)[0]
    right = root_bracket(low)[1]
    return DyadicContext(bits).interval(left, right)


def enclose_normal_hardware(linear, cubic, *, bits=192, steps=96):
    """Rigorous enclosure of eight hardware coordinates on the normal chart.

    Each input is an exact rational/binary scalar or a(lower,upper) interval.
    Required cubics multiply their monomials directly, without factorials.
    Returned order is(A1,A2,A3,n1,n2,n3,d,g), with A signed wedge sines.
    Original glass/distance/gap priors are used, never local center boxes.
    Source offsets do not enter these odd coefficients; both beams must be
    normal for the identities. Nonzero wedges are required by this chart.
    """
    ctx = DyadicContext(bits)

    def interval(value):
        if isinstance(value, Dyadic):
            return ctx.interval(value.lower, value.upper)
        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError('Expected scalar or interval endpoints')
            return ctx.interval(*value)
        return ctx.interval(F(value))

    def intersect(value, low, high, name):
        low, high = max(value.lower, F(low)), min(value.upper, F(high))
        if low > high:
            raise NormalJetIncompatible('Normal '+name+' contradicts its prior')
        return ctx.interval(low, high)

    if len(linear) != 3:
        raise ValueError('Expected three linear coefficients')
    l1, l2, l3 = map(interval, linear)
    if any(l.lower <= 0 <= l.upper for l in (l1, l2, l3)):
        raise NormalReadoutUnresolved('A linear interval contains zero')
    q = {p: interval(cubic[p]) for p in REQUIRED_CUBICS}
    D = q[1, 0, 2]*l2-q[0, 1, 2]*l1
    if D.lower <= 0 <= D.upper:
        raise NormalReadoutUnresolved('Mixed lever-difference interval contains zero')
    H = q[2, 0, 1]*l2*l2+q[0, 2, 1]*l1*l1-q[1, 1, 1]*l1*l2
    rho = q[0, 0, 3]*H/(D*D)
    n3 = monotone_index_enclosure(rho.lower, rho.upper, bits=bits, steps=steps)
    c = n3-1
    K = n3*n3-n3+1
    S = q[0, 0, 3]/(l3*l3*l3)
    if S.upper <= 0:
        raise NormalJetIncompatible('Normal self-cubic ratio is not positive')
    if S.lower <= 0:
        raise NormalReadoutUnresolved('Self-cubic ratio interval reaches zero')
    try:
        d = intersect((K/(2*c*c*S)).sqrt(), 50, 200, 'distance')
        u = (q[0, 1, 2]/(l2*l3*l3))/S
        L2 = d*c*(3*n3+1)/(u*K+2*c)
        g = intersect(L2-d-3/n3, 2, 15, 'gap')
        # Re-evaluation using the exact identity retains tighter prior bounds.
        L2 = d+g+3/n3
        W = q[1, 0, 2]/(l1*l3*l3)
        L1 = d*(3*n3+1)/(2+2*c*d*d*W)
        plate2 = intersect(L1-d-2*g-3/n3, 3/GLASS_HI, 3/GLASS_LO,
                           'middle glass thickness contribution')
        n2 = intersect(3/plate2, GLASS_LO, GLASS_HI, 'middle index')
        L1 = d+2*g+3/n2+3/n3
        B1, B2, B3 = l1/L1, l2/L2, l3/d
        M1 = d+2*g+3/(n2*n2*n2)+3/(n3*n3*n3)
        k1 = 2*q[3, 0, 0]/(l1*B1*B1)-M1/L1
        # n/(n-1)^2 is decreasing for n>1.
        k1 = intersect(k1, GLASS_HI/(GLASS_HI-1)**2,
                       GLASS_LO/(GLASS_LO-1)**2, 'first-index reciprocal ratio')
        n1 = intersect((2*k1+1+(4*k1+1).sqrt())/(2*k1),
                       GLASS_LO, GLASS_HI, 'first index')
        sine_cap = ctx.sincos_turns(F(1, 20))[0]
        amplitudes = tuple(intersect(B/(n-1), -sine_cap.upper, sine_cap.upper,
                                     'wedge sine')
                           for B, n in zip((B1, B2, B3), (n1, n2, n3)))
    except ZeroDivisionError as error:
        raise NormalReadoutUnresolved('A propagated denominator contains zero') from error
    hardware = amplitudes+(n1, n2, n3, d, g)
    return dict(hardware=hardware, invariant=rho, mixed_denominator=D,
                mixed_curvature=H, glass_root=n3,
                all_compatible_normal_hardware_enclosed=True,
                compatibility_existence_proved=False,
                normal_incidence_required=True, nonzero_wedges_required=True,
                exact_moving_record_jet_identification_proved=False,
                optical_record_evaluations=0, arithmetic='outward dyadic integer arithmetic')
