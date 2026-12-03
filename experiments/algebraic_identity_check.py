"""Exact rational polynomial identities supporting the full-18 algebraic lift.

Independent of the graph implementation and numerical optical model. This is
an exact arithmetic identity check, not a full formal verification or a solve.
Run from the repository root. Uses only the Python standard library.
"""
from fractions import Fraction
from pathlib import Path
import hashlib
import json


class Poly:
    """Tiny sparse polynomial ring over Q, sufficient for these identities."""

    def __init__(self, terms=None):
        self.terms = {m: Fraction(c) for m, c in (terms or {}).items() if c}

    @staticmethod
    def coerce(value):
        return value if isinstance(value, Poly) else Poly({(): Fraction(value)})

    def __add__(self, other):
        terms = self.terms.copy()
        for m, c in self.coerce(other).terms.items():
            terms[m] = terms.get(m, Fraction(0)) + c
        return Poly(terms)

    __radd__ = __add__

    def __neg__(self):
        return Poly({m: -c for m, c in self.terms.items()})

    def __sub__(self, other):
        return self + -self.coerce(other)

    def __rsub__(self, other):
        return self.coerce(other) + -self

    def __mul__(self, other):
        terms = {}
        for a, ac in self.terms.items():
            for b, bc in self.coerce(other).terms.items():
                m = tuple(sorted(a + b))
                terms[m] = terms.get(m, Fraction(0)) + ac * bc
        return Poly(terms)

    __rmul__ = __mul__

    def __pow__(self, power):
        if not isinstance(power, int) or power < 0:
            raise ValueError("Only nonnegative integer powers are supported")
        result = Poly.coerce(1)
        for _ in range(power):
            result = result * self
        return result


def symbol(name):
    return Poly({(name,): 1})


def main():
    h, p, a, u, w = map(symbol, ("h", "phase_half", "wedge_tan", "u", "w"))
    c, s, v, chi = map(symbol, ("cos_face", "sin_face", "snell_v", "chi"))
    q, z, x, slope_v = map(symbol, ("Q", "Zout", "Xout", "V"))
    pos, height, base = map(symbol, ("P", "H", "Hbase"))
    t, tp = map(symbol, ("angle_tan", "angle_tan_prime"))
    den = 1 + h*h
    cn, sn = 1 - h*h, 2*h
    un, wn = cn*u-sn*w, sn*u+cn*w
    xo, zo = -c*v-s*chi, -s*v+c*chi
    d = q*z-slope_v*x
    num = q*(base-height)+slope_v*pos
    identities = {
        "half_angle_rotation_norm": cn*cn+sn*sn-den*den,
        "initial_normal_magnitude": (a*(1-p*p))**2+(2*a*p)**2-a*a*(1+p*p)**2,
        "rotor_preserves_normal_magnitude": un*un+wn*wn-den*den*(u*u+w*w),
        "snell_unit_direction_factorization": xo*xo+zo*zo-(c*c+s*s)*(v*v+chi*chi),
        "unique_intersection_reconstruction": q*(height*d+num*z-base*d)-slope_v*(pos*d+num*x),
        "tangent_difference_norm": (1+t*tp)**2+(t-tp)**2-(1+t*t)*(1+tp*tp),
    }
    wrong_wn = -sn*u+cn*w
    wrong_zo = s*v+c*chi
    negative_controls = {
        "wrong_rotation_sign_is_detected": un*un+wrong_wn*wrong_wn-den*den*(u*u+w*w),
        "wrong_snell_sign_is_detected": xo*xo+wrong_zo*wrong_zo-(c*c+s*s)*(v*v+chi*chi),
        "wrong_intersection_numerator_is_detected": q*(height*d-num*z-base*d)-slope_v*(pos*d-num*x),
    }
    assert all(not value.terms for value in identities.values())
    assert all(value.terms for value in negative_controls.values())
    # Squared equations alone accept both branches. The physical root guard is
    # an independent logical requirement, even when a root is exactly rational.
    v0, chi_good, chi_bad = Fraction(3, 5), Fraction(4, 5), Fraction(-4, 5)
    assert v0*v0+chi_good*chi_good == 1
    assert v0*v0+chi_bad*chi_bad == 1
    assert chi_good > 0 and not chi_bad > 0
    result = {
        "status": "passed",
        "arithmetic": "exact fractions.Fraction over sparse rational polynomials",
        "identities": {name: "identically_zero" for name in identities},
        "negative_controls": {name: len(value.terms) for name, value in negative_controls.items()},
        "negative_square_root_control": "squared_equality_passes_but_positive_branch_rejects",
        "scope": "Six local algebraic identities and four negative controls; not full-model equivalence, global recovery, or a machine-checked theorem",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    destination = Path("experiments/results/algebraic_2026_09_16/exact_identities.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
