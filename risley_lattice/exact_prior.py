"""Exact real-algebraic endpoints for the fixed-grid, full native-18 prior.

No optical model is imported or evaluated. Each tangent endpoint is specified
by an integer polynomial and a rational isolating interval, validated with
exact Sturm arithmetic. The defining polynomial need not be minimal.

The default profile preserves the original literal binary64 glass bounds.
``exact_decimal`` instead means exactly 13/10 <= n <= 9/5. These are different
domains. The supplied speed-cap representation is for dt=1/20 only.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from math import comb


ORIGINAL_GLASS_LO = F(5854679515581645, 4503599627370496)
ORIGINAL_GLASS_HI = F(8106479329266893, 4503599627370496)
NATIVE_NAMES = ('N1', 'N2', 'N3', 'ax1', 'ax2', 'ax3', 'ay1', 'ay2', 'ay3',
                'ng1', 'ng2', 'ng3', 'd_W', 'gap', 'bm_ax', 'bm_ay', 'bm_px', 'bm_py')
TRANSFORMED_NAMES = ('h1', 'h2', 'h3', 'a1', 'a2', 'a3', 'p1', 'p2', 'p3',
                     'n1', 'n2', 'n3', 'd_W', 'gap', 'b_x', 'b_y', 'source_x', 'source_y')


def _exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError('Exact symbolic inputs must be int or Fraction, never float')
    return F(value)


def _trim(polynomial):
    coefficients = tuple(_exact(c) for c in polynomial)
    while coefficients and coefficients[-1] == 0:
        coefficients = coefficients[:-1]
    return coefficients


def _evaluate(polynomial, point):
    value = F(0)
    for coefficient in reversed(polynomial):
        value = value*point+coefficient
    return value


def _remainder(dividend, divisor):
    remainder = list(_trim(dividend)); divisor = _trim(divisor)
    if not divisor:
        raise ZeroDivisionError('Zero polynomial divisor')
    while len(remainder) >= len(divisor):
        shift = len(remainder)-len(divisor)
        ratio = remainder[-1]/divisor[-1]
        for j, coefficient in enumerate(divisor):
            remainder[j+shift] -= ratio*coefficient
        remainder = list(_trim(remainder))
    return tuple(remainder)


@lru_cache(maxsize=32)
def sturm_sequence(coefficients):
    """Exact Sturm sequence; coefficients are in ascending power order."""
    polynomial = _trim(coefficients)
    if len(polynomial) < 2:
        raise ValueError('Sturm input must be a nonconstant polynomial')
    derivative = tuple(j*polynomial[j] for j in range(1, len(polynomial)))
    sequence = [polynomial, derivative]
    while True:
        remainder = _remainder(sequence[-2], sequence[-1])
        if not remainder:
            break
        sequence.append(tuple(-c for c in remainder))
    return tuple(sequence)


def _variations(sequence, point):
    values = [_evaluate(polynomial, point) for polynomial in sequence]
    signs = [1 if value > 0 else -1 for value in values if value != 0]
    return sum(left != right for left, right in zip(signs, signs[1:]))


def sturm_root_count(coefficients, lower, upper):
    """Count distinct real roots in an open rational interval.

    Endpoints must not be roots. Rejecting them makes the open-interval
    convention explicit and avoids silently losing a boundary root.
    """
    coefficients = tuple(_exact(c) for c in coefficients)
    lower, upper = _exact(lower), _exact(upper)
    if lower >= upper:
        raise ValueError('Expected an increasing rational interval')
    if _evaluate(coefficients, lower) == 0 or _evaluate(coefficients, upper) == 0:
        raise ValueError('Root at a requested isolating/counting endpoint')
    sequence = sturm_sequence(coefficients)
    return _variations(sequence, lower)-_variations(sequence, upper)


def cosine_arctan_numerator(q):
    """Re((1+i*t)^q), whose roots satisfy cos(q*atan(t))=0."""
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise ValueError('q must be a positive integer')
    return tuple((-1)**(j//2)*comb(q, j) if j % 2 == 0 else 0
                 for j in range(2*(q//2)+1))


@dataclass(frozen=True)
class AlgebraicCap:
    name: str
    q: int
    positive_root_index: int
    lower: F
    upper: F

    @property
    def polynomial(self):
        return cosine_arctan_numerator(self.q)

    @property
    def angle_pi_fraction(self):
        return F(2*self.positive_root_index-1, 2*self.q)

    def validate(self):
        if not 0 < self.lower < self.upper or not 0 < self.angle_pi_fraction < F(1, 2):
            raise ValueError('Invalid positive tangent-root descriptor')
        inside = sturm_root_count(self.polynomial, self.lower, self.upper)
        preceding = sturm_root_count(self.polynomial, F(0), self.lower)
        if inside != 1 or preceding != self.positive_root_index-1:
            raise AssertionError('Tangent root isolation or positive index failed: '+self.name)
        return dict(name=self.name, polynomial_coefficients_ascending=list(self.polynomial),
                    interval=[rational_export(self.lower), rational_export(self.upper)],
                    roots_inside_interval=inside, positive_roots_below_interval=preceding,
                    positive_root_index=self.positive_root_index,
                    angle_pi_fraction=rational_export(self.angle_pi_fraction), exact_sturm_validated=True)


CAPS = {
    'wedge': AlgebraicCap('wedge', 5, 1, F(32, 100), F(33, 100)),
    'phase_half': AlgebraicCap('phase_half', 10, 1, F(15, 100), F(16, 100)),
    'speed_step': AlgebraicCap('speed_step', 20, 4, F(61, 100), F(62, 100)),
    'beam': AlgebraicCap('beam', 18, 3, F(46, 100), F(47, 100)),
}


def rational_export(value):
    value = _exact(value)
    return [value.numerator, value.denominator]


@dataclass(frozen=True)
class ExactEndpoint:
    rational: F | None = None
    cap: AlgebraicCap | None = None
    sign: int = 1

    def __post_init__(self):
        if (self.rational is None) == (self.cap is None) or self.sign not in (-1, 1):
            raise ValueError('An endpoint needs exactly one rational or algebraic value')
        if self.rational is not None:
            object.__setattr__(self, 'rational', _exact(self.rational))

    def export(self):
        if self.rational is not None:
            return dict(kind='rational', value=rational_export(self.sign*self.rational))
        self.cap.validate()
        # All four polynomials are even, so the same polynomial specifies the
        # negative endpoint using the reflected isolating interval.
        interval = ((self.cap.lower, self.cap.upper) if self.sign > 0
                    else (-self.cap.upper, -self.cap.lower))
        if sturm_root_count(self.cap.polynomial, *interval) != 1:
            raise AssertionError('Signed endpoint isolation failed')
        return dict(kind='real_algebraic', polynomial_coefficients_ascending=list(self.cap.polynomial),
                    isolating_interval=[rational_export(x) for x in interval],
                    interval_endpoints_included=False, exact_sturm_validated=True,
                    positive_reference_cap=self.cap.name,
                    positive_reference_root_index=self.cap.positive_root_index, sign=self.sign,
                    angle_pi_fraction=rational_export(self.sign*self.cap.angle_pi_fraction),
                    polynomial_is_asserted_minimal=False)


@dataclass(frozen=True)
class CoordinatePrior:
    index: int
    native_name: str
    transformed_name: str
    transform: str
    native_lower: F
    native_upper: F
    lower: ExactEndpoint
    upper: ExactEndpoint

    def export(self):
        return dict(index=self.index, native_name=self.native_name, transformed_name=self.transformed_name,
                    transform=self.transform, native_interval=[rational_export(self.native_lower), rational_export(self.native_upper)],
                    lower=self.lower.export(), upper=self.upper.export(), endpoints_included=True)


def validate_caps():
    return [cap.validate() for cap in CAPS.values()]


def glass_bounds(profile='original_binary64'):
    if ORIGINAL_GLASS_LO != F.from_float(1.3) or ORIGINAL_GLASS_HI != F.from_float(1.8):
        raise AssertionError('Stored binary64 glass endpoint fractions do not match original literals')
    if profile == 'original_binary64':
        return ORIGINAL_GLASS_LO, ORIGINAL_GLASS_HI
    if profile == 'exact_decimal':
        return F(13, 10), F(9, 5)
    raise ValueError('Unknown prior profile: '+str(profile))


def transformed_prior(profile='original_binary64', dt=F(1, 20)):
    """Return all 18 closed coordinate priors with exact endpoint objects.

    No strict optical branch guards are part of the coordinate prior. The
    chart is bijective on these native intervals; degeneracies do not eliminate
    any speed, phase, wedge, material, geometry, or beam coordinate.
    """
    dt = _exact(dt)
    if dt != F(1, 20):
        raise ValueError('These exact speed-cap polynomials support only dt=1/20')
    glass_lo, glass_hi = glass_bounds(profile)
    rows = []
    for index, (native, transformed) in enumerate(zip(NATIVE_NAMES, TRANSFORMED_NAMES)):
        if index < 3:
            cap, radius, transform = CAPS['speed_step'], F(7, 2), 'tan(pi*dt*N)'
        elif index < 6:
            cap, radius, transform = CAPS['wedge'], F(18), 'tan(pi*ax/180)'
        elif index < 9:
            cap, radius, transform = CAPS['phase_half'], F(18), 'tan(pi*ay/360)'
        elif index in (14, 15):
            cap, radius, transform = CAPS['beam'], F(25), 'tan(pi*beam_angle/180)'
        else:
            lo, hi = ((glass_lo, glass_hi) if index < 12 else
                      (F(50), F(200)) if index == 12 else
                      (F(2), F(15)) if index == 13 else (F(-5), F(5)))
            rows.append(CoordinatePrior(index, native, transformed, 'identity', lo, hi,
                                        ExactEndpoint(rational=lo), ExactEndpoint(rational=hi)))
            continue
        rows.append(CoordinatePrior(index, native, transformed, transform, -radius, radius,
                                    ExactEndpoint(cap=cap, sign=-1), ExactEndpoint(cap=cap)))
    return tuple(rows)


def export_prior(profile='original_binary64', dt=F(1, 20)):
    rows = transformed_prior(profile, dt)
    return dict(profile=profile, dt=rational_export(dt), physical_variables=18,
                coordinates=[row.export() for row in rows], cap_validations=validate_caps(),
                coordinate_prior_only=True, strict_optical_guards_included=False,
                exact_algebraic_root_representations=True,
                floating_approximations_used=False)
