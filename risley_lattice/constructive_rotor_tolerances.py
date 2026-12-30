"""Exact finite-record bounds at the quartic DFT witness.

This module uses Python integer/rational arithmetic for the certificates.
It does not call the optical model, fit rotors, or certify an initializer's
basin. The sample clock is the ideal mathematical grid t_k=k/20, k<200.
Caller-supplied noise/tail bounds must include any clock/arithmetic error.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import factorial, isqrt, nextafter, inf


K = 200
DT = F(1, 20)
MID_TIME = F(199, 40)
TIME_VARIANCE = F(39999, 4800)
TIME_FOURTH_MOMENT = F(39999 * 119993, 240 * 160000)
WITNESS_SPEEDS = (F(31, 10), F(12, 10), F(1, 10))
WITNESS_BINS = (31, 12, 1)
LABELS = tuple(m for m in product(range(-4, 5), repeat=3)
               if sum(map(abs, m)) <= 4)
MONOMIALS = tuple(a for a in product(range(5), repeat=3) if sum(a) <= 4)
SECOND_LABEL_MOMENT = 276
SPEED_PERTURBATION_CONSTANT = F(522)
DERIVATIVE_PERTURBATION_CONSTANT = F(765)
DERIVATIVE_NORM_BOUND = F(32)


def _f(x):
    """Decimals supplied as strings are exact; floats mean their binary value."""
    return x if isinstance(x, F) else F(x)


def _nonnegative(x, name):
    x = _f(x)
    if x < 0:
        raise ValueError(name + " must be nonnegative")
    return x


def _sqrt_upper(x, bits=100):
    x = _nonnegative(x, "square-root argument")
    scale = 1 << bits
    floor = isqrt((x.numerator * scale * scale) // x.denominator)
    if F(floor * floor, scale * scale) == x:
        return F(floor, scale)
    return F(floor + 1, scale)


def _outward_float(x, upper):
    x = _f(x)
    y = float(x)
    if (upper and F(y) < x) or (not upper and F(y) > x):
        y = nextafter(y, inf if upper else -inf)
    return y


def _atan_bounds(x, terms):
    """Alternating rational series; x is in (0,1)."""
    x = _f(x)
    s = sum(((-1) ** j * x ** (2*j+1) / (2*j+1)
             for j in range(terms)), F(0))
    nxt = (-1) ** terms * x ** (2*terms+1) / (2*terms+1)
    return min(s, s+nxt), max(s, s+nxt)


def pi_bounds():
    """Machin's identity with alternating-series rational enclosures."""
    a, b = _atan_bounds(F(1, 5), 42)
    c, d = _atan_bounds(F(1, 239), 13)
    return 16*a-4*d, 16*b-4*c


def structural_certificate():
    """Verify the exact integer facts and rational inequalities used below."""
    bins = tuple(sum(a*b for a, b in zip(m, WITNESS_BINS)) % K
                 for m in LABELS)
    moment = tuple(tuple(sum(m[i]*m[j] for m in LABELS)
                         for j in range(3)) for i in range(3))
    if len(LABELS) != 129 or len(set(bins)) != 129 or len(MONOMIALS) != 35:
        raise ArithmeticError("Unexpected lattice or polynomial dimension")
    if moment != ((276, 0, 0), (0, 276, 0), (0, 0, 276)):
        raise ArithmeticError("Unexpected lattice moment")
    pi_lo, pi_hi = pi_bounds()
    exact_constant_squared_upper = (2*pi_hi)**2 * 3*276*TIME_VARIANCE
    if not exact_constant_squared_upper < 522**2:
        raise ArithmeticError("522 perturbation bound failed")
    derivative_squared_upper = (2*pi_hi)**4 * 3*TIME_FOURTH_MOMENT
    if not derivative_squared_upper < 765**2:
        raise ArithmeticError("765 derivative perturbation bound failed")
    if not (2*pi_hi)**2 * 3*TIME_VARIANCE < 32**2:
        raise ArithmeticError("32 derivative norm bound failed")
    return dict(sample_count=K, lattice_count=129, polynomial_count=35,
                exact_label_moment=moment, distinct_bins=bins,
                pi_interval=(pi_lo, pi_hi),
                speed_constant_squared_upper=exact_constant_squared_upper,
                derivative_constant_squared_upper=derivative_squared_upper)


def conditioning_certificate(speed_radius_hz=F(1, 2000)):
    """Bound normalized Fourier and Chebyshev singular values on an N box.

    Every N_i differs from its witness value by at most speed_radius_hz.
    All phases are allowed. Chebyshev columns have multiplier 2^(support/2).
    The returned quantities bound ideal real-arithmetic singular values;
    no sampled SVD is used in the proof.
    """
    r = _nonnegative(speed_radius_hz, "speed radius")
    b = SPEED_PERTURBATION_CONSTANT*r
    if b >= 1:
        raise ValueError("This bound does not certify rank at that radius")
    return dict(speed_radius_hz=r, perturbation_norm_upper=b,
                singular_min_lower=1-b, singular_max_upper=1+b,
                condition_upper=(1+b)/(1-b),
                applies_to="V/sqrt(200) and normalized Chebyshev E/sqrt(200)")


def monomial_row_squared_norms():
    """Exact squared Euclidean norms converting normalized Chebyshev to powers."""
    cheb = ((1,), (0, 1), (-1, 0, 2), (0, -3, 0, 4), (1, 0, -8, 0, 8))
    result = {}
    for q in MONOMIALS:
        norm2 = 0
        for a in MONOMIALS:
            value = 1
            for i in range(3):
                value *= cheb[a[i]][q[i]] if q[i] < len(cheb[a[i]]) else 0
            norm2 += value*value * 2**sum(v > 0 for v in a)
        result[q] = norm2
    return result


def rotor_mismatch_bound(speed_error_hz, midpoint_phase_error_rad=0):
    """Operator bound for either normalized polynomial design's change.

    Inputs bound each of three speeds and each of three phases at scan
    midpoint. For a phase bound at t=0 instead, first add
    2*pi_upper*MID_TIME*speed_error_hz to it. No small-error linearization
    is used: |exp(ix)-exp(iy)| <= |x-y| holds for every real x,y.
    """
    r = _nonnegative(speed_error_hz, "speed error")
    p = _nonnegative(midpoint_phase_error_rad, "midpoint phase error")
    pi_hi = pi_bounds()[1]
    return _sqrt_upper(3*276*(p*p+(2*pi_hi)**2*TIME_VARIANCE*r*r))


def midpoint_phase_error_bound(*, origin_phase_error_rad, speed_error_hz):
    """Convert componentwise phase errors at t=0 to the centered convention."""
    return (_nonnegative(origin_phase_error_rad, "origin phase error")
            + 2*pi_bounds()[1]*MID_TIME
            * _nonnegative(speed_error_hz, "speed error"))


def projection_error_certificate(*, noise_bound, tail_bound=0,
                                 estimated_speed_radius_hz=0,
                                 rotor_speed_error_hz=0,
                                 midpoint_phase_error_rad=0,
                                 nonconstant_coefficient_norm_bound=None):
    """Worst-case coefficient error for one axis under supplied hard bounds.

    The true trace is E_true*d + tail + noise. d uses normalized Chebyshev
    columns; the supplied norm omits the constant coefficient. The fit is
    unregularized full35-column least squares at estimated rotors. Tail and
    noise are pointwise absolute bounds. This function DOES NOT prove them,
    and does not prove the rotor estimate's error. A missing rotor-error
    term cannot be inferred from a small fit residual.
    """
    eta = _nonnegative(noise_bound, "noise bound")
    rho = _nonnegative(tail_bound, "tail bound")
    norm = (None if nonconstant_coefficient_norm_bound is None else
            _nonnegative(nonconstant_coefficient_norm_bound, "coefficient norm"))
    cond = conditioning_certificate(estimated_speed_radius_hz)
    mismatch = rotor_mismatch_bound(rotor_speed_error_hz,
                                    midpoint_phase_error_rad)
    if mismatch > 0 and norm is None:
        raise ValueError("Rotor mismatch needs a coefficient norm bound")
    effective = eta+rho+mismatch*(0 if norm is None else norm)
    coeff = effective/cond["singular_min_lower"]
    powers = {q: _sqrt_upper(n2)*coeff
              for q, n2 in monomial_row_squared_norms().items()}
    return dict(normalized_chebyshev_error_l2_upper=coeff,
                effective_record_error_rms_upper=effective,
                rotor_design_mismatch_upper=mismatch,
                monomial_error_bounds=powers, conditioning=cond)


def coefficient_energy_bound(*, demeaned_record_rms_upper, noise_bound=0,
                             tail_bound=0, true_speed_radius_hz=0):
    """Bound the nonconstant normalized-Chebyshev coefficient norm from data."""
    gamma = conditioning_certificate(true_speed_radius_hz)["singular_min_lower"]
    return (_nonnegative(demeaned_record_rms_upper, "record RMS")
            + _nonnegative(noise_bound, "noise bound")
            + _nonnegative(tail_bound, "tail bound"))/gamma


# Rational dyadic intervals below are deliberately private and small. Every
# operation rounds endpoints outwards using exact integer division. Neither
# floating-point libm nor a floating-point eigensolver enters the certificate.
_BITS = 256
_SCALE = 1 << _BITS


def _down(x):
    return F((x.numerator*_SCALE)//x.denominator, _SCALE)


def _up(x):
    return -_down(-x)


@dataclass(frozen=True)
class _QI:
    lo: F
    hi: F

    @staticmethod
    def make(lo, hi=None):
        lo, hi = _f(lo), _f(lo if hi is None else hi)
        if lo > hi:
            raise ValueError("Invalid interval")
        return _QI(_down(lo), _up(hi))

    def __add__(self, other):
        other = other if isinstance(other, _QI) else _QI.make(other)
        return _QI.make(self.lo+other.lo, self.hi+other.hi)

    __radd__ = __add__

    def __neg__(self):
        return _QI(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -(other if isinstance(other, _QI) else _QI.make(other))

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = other if isinstance(other, _QI) else _QI.make(other)
        values = (self.lo*other.lo, self.lo*other.hi,
                  self.hi*other.lo, self.hi*other.hi)
        return _QI.make(min(values), max(values))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = other if isinstance(other, _QI) else _QI.make(other)
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("Interval denominator includes zero")
        return self * _QI.make(1/other.hi, 1/other.lo)


def _sincos(x):
    """Taylor polynomials plus Lagrange remainder, for |x| <= pi."""
    n = 38
    x2 = x*x
    sinp = _QI.make(F((-1)**n, factorial(2*n+1)))
    cosp = _QI.make(F((-1)**n, factorial(2*n)))
    for j in range(n-1, -1, -1):
        sinp = sinp*x2 + F((-1)**j, factorial(2*j+1))
        cosp = cosp*x2 + F((-1)**j, factorial(2*j))
    bound = max(abs(x.lo), abs(x.hi))
    sr = bound**(2*n+2)/factorial(2*n+2)
    cr = bound**(2*n+1)/factorial(2*n+1)
    return sinp*x + _QI.make(-sr, sr), cosp + _QI.make(-cr, cr)


def _norm2(z):
    return z[0]*z[0]+z[1]*z[1]


def _cmul(a, b):
    return a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]


def _principal_minors(g, shift):
    a, b, c = (g[i][i][0]-shift for i in range(3))
    z12, z13, z23 = g[0][1], g[0][2], g[1][2]
    triple = _cmul(_cmul(z12, z23), (z13[0], -z13[1]))[0]
    return (a, a*b-_norm2(z12),
            a*b*c+2*triple-a*_norm2(z23)-b*_norm2(z13)-c*_norm2(z12))


def frequency_gram_certificate(lower_bound=F(83, 125)):
    """Certify projected fundamental frequency Gram G > lower_bound*I.

    G uses columns (I-P_V) 2*pi*i*tau*exp(2*pi*i*N_i*t)/sqrt(K).
    It is the unit-mainline leading frequency Gram, not the Hessian of an
    arbitrary finite-wedge optical trace with unspecified other harmonics.
    The full129 nuisance columns are projected out. For amplitudes a_i,
    the real frequency Gram is >= lower_bound*min|a_i|^2 I, for all phases.
    """
    structure = structural_certificate()
    pi = _QI.make(*structure["pi_interval"])
    missing = sorted(set(range(K))-set(structure["distinct_bins"]))
    # 1/(1-exp(ix)) = 1/2 + i*cot(x/2)/2. Consequently the DFT
    # coefficient of 2*pi*i*tau*q_f is pi*dt*cot(pi*(f-b)/K)-i*pi*dt.
    rows = []
    for b in missing:
        row = []
        for f in WITNESS_BINS:
            sinx, cosx = _sincos(pi*F(f-b, K))
            row.append((pi*DT*cosx/sinx, -pi*DT))
        rows.append(row)
    g = [[None]*3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            real = _QI.make(0)
            imag = _QI.make(0)
            for row in rows:
                x, y = row[i], row[j]
                real = real+x[0]*y[0]+x[1]*y[1]
                imag = imag+x[0]*y[1]-x[1]*y[0]
            g[i][j] = real, imag
    lower_bound = _nonnegative(lower_bound, "Gram lower bound")
    minors = _principal_minors(g, lower_bound)
    if not all(m.lo > 0 for m in minors):
        raise ValueError("Rational Sylvester test did not prove the requested bound")
    return dict(gram_intervals=tuple(tuple(((z[0].lo, z[0].hi),
                                            (z[1].lo, z[1].hi)) for z in row)
                                     for row in g),
                missing_dft_bins=tuple(missing),
                lower_bound=lower_bound,
                shifted_principal_minors=tuple((m.lo, m.hi) for m in minors),
                proof="Exact rational interval Taylor sums and Sylvester criterion")


def frequency_neighborhood_certificate(speed_radius_hz=F(1, 100000)):
    """Extend G>0.664 I to a small finite speed box without sampled SVDs.

    The comparison uses exp(2*pi*i*N_i*tau), the centered-time gauge. It
    differs from exp(2*pi*i*N_i*t) by unit column phases, preserving all
    subspaces and singular values. Phases/amplitudes are otherwise excluded
    from these unit-mainline columns. The
    result bounds their complex Gram, and hence every real phase-weighted
    frequency Gram after multiplication by min|amplitude|^2.
    """
    r = _nonnegative(speed_radius_hz, "speed radius")
    cond = conditioning_certificate(r)
    # 0.814^2 < 0.664 is exact. The projector gap is <= b/(1-b).
    witness_singular_lower = F(407, 500)
    if witness_singular_lower**2 >= F(83, 125):
        raise ArithmeticError("Invalid singular-value lower bound")
    b = cond["perturbation_norm_upper"]
    change = 765*r+32*b/(1-b)
    remaining = witness_singular_lower-change
    if remaining <= 0:
        raise ValueError("This bound does not certify a frequency Gram at that radius")
    return dict(speed_radius_hz=r, projected_derivative_change_upper=change,
                projected_singular_min_lower=remaining,
                projected_gram_min_lower=remaining**2,
                requires_witness_certificate=F(83, 125))


def serializable(value):
    """Rational bounds remain exact in JSON; floats are outward display aids."""
    if isinstance(value, F):
        return dict(exact=str(value), lower_float=_outward_float(value, False),
                    upper_float=_outward_float(value, True))
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    return value
