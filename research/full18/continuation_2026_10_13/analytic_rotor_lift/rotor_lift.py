"""Exact shared-power front end for the full-prior analytic inverse.

This changes the representation of every sampled rotor, not the data or
the feasible native parameter set. It does not implement a QE backend.
Run this file to emit the exact linking polynomials and the sample plan.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
import json


def multiply(a, b):
    """Complex multiplication without introducing complex floating values."""
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def power(a, exponent):
    if exponent < 0:
        raise ValueError("nonnegative powers only")
    result = (1, 0)
    while exponent:
        if exponent & 1:
            result = multiply(result, a)
        a = multiply(a, a)
        exponent //= 2
    return result


def unit_rotation(v):
    """exp(2 i atan(v)), evaluated exactly for rational v."""
    v = Fraction(v)
    denominator = 1 + v * v
    return (1 - v * v) / denominator, 2 * v / denominator


def half_power_polynomials(m):
    """Integer coefficient lists for Re/Im (1+i*v)**m, low degree first."""
    real, imag = [0] * (m + 1), [0] * (m + 1)
    for k in range(m + 1):
        if k % 2:
            imag[k] = (-1) ** ((k - 1) // 2) * comb(m, k)
        else:
            real[k] = (-1) ** (k // 2) * comb(m, k)
    return real, imag


def evaluate_polynomial(coefficients, v):
    result = 0
    for coefficient in reversed(coefficients):
        result = result * v + coefficient
    return result


def chart_from_speed(v, m, sigma=None):
    """For verification/evaluation; inverse solving must retain both signs.

    Returns sigma,w with z(v)**m=sigma*z(w), |w|<=1. At chart overlaps
    either sign is valid. No approximate angle or division by a small pivot.
    """
    v = Fraction(v)
    real, imag = half_power_polynomials(m)
    a = evaluate_polynomial(real, v)
    b = evaluate_polynomial(imag, v)
    if sigma is None:
        sigma = 1 if abs(a) >= abs(b) else -1
    if sigma == 1 and a and abs(b) <= abs(a):
        return sigma, b / a
    if sigma == -1 and b and abs(a) <= abs(b):
        return sigma, -a / b
    raise ValueError("speed does not belong to the requested bounded chart")


def link_terms(m, sigma):
    """Sparse integer polynomial: (v power, w power, coefficient)."""
    a, b = half_power_polynomials(m)
    if sigma == 1:
        first, second = a, [-value for value in b]
    elif sigma == -1:
        first, second = b, a
    else:
        raise ValueError("sigma must be +1 or -1")
    return [(k, 1, c) for k, c in enumerate(first) if c] + [
        (k, 0, c) for k, c in enumerate(second) if c
    ]


@dataclass(frozen=True)
class RotorPlan:
    sample_count: int
    radix: int

    def __post_init__(self):
        if self.sample_count < 1 or self.radix < 1:
            raise ValueError("sample_count and radix must be positive")

    def digits(self, k):
        if not 0 <= k < self.sample_count:
            raise IndexError(k)
        # Signed remainders shorten the power expression further. A negative
        # power of a unit rotor is its conjugate, with the same positive
        # denominator, so this does not introduce division by a rotor part.
        q = (k + (self.radix - 1) // 2) // self.radix
        return q, k - q * self.radix

    @property
    def maximum_digit_sum(self):
        # On a remainder block, q+|r| peaks at an endpoint. Complete blocks
        # have increasing q, so only the last complete and final partial
        # blocks need checking. Radix selection consequently costs O(K)
        # scalar operations rather than testing K samples for every radix.
        k = self.sample_count - 1
        q, r = self.digits(k)
        if q == 0:
            return k
        half_left = (self.radix - 1) // 2
        half_right = self.radix // 2
        return max(q - 1 + half_right, q + max(half_left, abs(r)))

    def bounds(self, instantaneous_degree=896):
        old = instantaneous_degree * (6 * (self.sample_count - 1) + 7)
        new = instantaneous_degree * (6 * self.maximum_digit_sum + 7)
        return {
            "sample_count": self.sample_count,
            "radix": self.radix,
            "maximum_digit_sum": self.maximum_digit_sum,
            "instantaneous_compiler_degree_bound": instantaneous_degree,
            "old_sample_degree_bound": old,
            "lifted_sample_degree_bound": new,
            "link_degree_bound": self.radix + 1,
            "old_shared_variable_count": 18,
            "lifted_shared_variable_count": 21,
            "chart_sign_combinations": 8,
            "degree_bound_ratio_exact": str(Fraction(old, new)),
            "degree_bound_ratio": old / new,
        }

    def lifted_rotation(self, v, w, sigma, k):
        q, r = self.digits(k)
        z = unit_rotation(v if r >= 0 else -v)
        giant = tuple(sigma * a for a in unit_rotation(w))
        return multiply(power(z, abs(r)), power(giant, q))

    def tilt_fraction(self, wedge_slope, phase_half_angle, speed_half_angle,
                      giant_half_angle, sigma, k):
        """Return ((real numerator, imag numerator), positive denominator).

        Arguments may be exact rationals or polynomial-ring expressions.
        Multiplication stays in a shared/factored expression representation;
        no expansion of the optical sign polynomials is requested here.
        """
        if sigma not in (-1, 1):
            raise ValueError("sigma must be +1 or -1")
        q, r = self.digits(k)
        f, v, w = phase_half_angle, speed_half_angle, giant_half_angle
        phase_numerator = (1 - f * f, 2 * f)
        speed_numerator = (1 - v * v, (2 if r >= 0 else -2) * v)
        giant_numerator = (sigma * (1 - w * w), sigma * 2 * w)
        numerator = multiply(phase_numerator, multiply(
            power(speed_numerator, abs(r)), power(giant_numerator, q)))
        numerator = tuple(wedge_slope * value for value in numerator)
        denominator = (1 + f * f) * (1 + v * v) ** abs(r) * (1 + w * w) ** q
        return numerator, denominator

    def manifest(self):
        return {
            "status": "exact rotor front end; complete optical QE backend not implemented",
            "preserves": ["all original native priors", "all samples",
                          "measurement allowance", "signed and zero rotors",
                          "strict optical and traversal predicates"],
            "bounds": self.bounds(),
            "auxiliary_domain": "-1 <= w_j <= 1, j=1,2,3",
            "chart_sign_cases": list(product((-1, 1), repeat=3)),
            "one_rotor_link_polynomials": {
                str(sigma): [{"v_power": v, "w_power": w, "coefficient": c}
                             for v, w, c in link_terms(self.radix, sigma)]
                for sigma in (-1, 1)
            },
            "samples": [{"k": k, "giant_power": self.digits(k)[0],
                         "ordinary_power": self.digits(k)[1]}
                        for k in range(self.sample_count)],
            "limitation": "Degree reduction is not an established QE runtime reduction.",
        }


def choose_radix(sample_count):
    """Minimize the proved sample bound, then the degree of linking equations."""
    if sample_count < 1:
        raise ValueError("positive sample count required")
    return min((RotorPlan(sample_count, m) for m in range(1, sample_count + 1)),
               key=lambda p: (p.maximum_digit_sum, p.radix))


if __name__ == "__main__":
    plan = choose_radix(200)
    target = Path(__file__).with_name("compiler_plan.json")
    target.write_text(json.dumps(plan.manifest(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan.bounds(), indent=2))
