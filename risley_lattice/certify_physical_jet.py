"""Nonlinear interval certificate for the twelve-variable cubic physical jet.

This certifies a local, preconditioned COEFFICIENT equation. It does not
evaluate an optical record, recover rotors, bound a physical Taylor tail, or
assert that forty arbitrary coefficient observations lie on the physical
image. Arithmetic uses ivx's A-fp contract; no trigonometric library or BLAS
rounding assumption is needed in the certificate arithmetic.
"""
from __future__ import annotations

import numpy as np

from .ivx import IvDual, MarginError, madd, msub, mmul, mdiv, msqrt, ilo, ihi
from .physical_jet import CUBIC_POWERS, CUBIC_DEGREES, SHAPE_NAMES


_K, _SIZE = 12, 20
_INDEX = {p: i for i, p in enumerate(CUBIC_POWERS)}
_TERMS = [[] for _ in CUBIC_POWERS]
for _i, _a in enumerate(CUBIC_POWERS):
    for _j, _b in enumerate(CUBIC_POWERS):
        if sum(_a) + sum(_b) <= 3:
            _TERMS[_INDEX[tuple(a + b for a, b in zip(_a, _b))]].append((_i, _j))
_CONV = []
for _term in range(max(map(len, _TERMS))):
    _valid = np.array([_term < len(row) for row in _TERMS])
    _left = np.array([row[_term][0] if ok else 0 for row, ok in zip(_TERMS, _valid)])
    _right = np.array([row[_term][1] if ok else 0 for row, ok in zip(_TERMS, _valid)])
    _CONV.append((_left, _right, _valid))

DFT_COEFFICIENT_CAPS = np.tile(np.array([25.] + [16.] * 3 + [36.] * 6 + [8.] * 10), 2)


def _take(dual, indices):
    return IvDual(dual.vm[indices], dual.vr[indices], dual.gm[:, indices], dual.gr[:, indices])


def _mask(dual, valid):
    """Remove structurally absent terms exactly, not by interval subtraction."""
    return IvDual(np.where(valid, dual.vm, 0.), np.where(valid, dual.vr, 0.),
                  np.where(valid, dual.gm, 0.), np.where(valid, dual.gr, 0.))


class _IntervalJet:
    """Degree-three formal series with interval first shape derivatives."""
    def __init__(self, coefficients, margins):
        self.c, self.margins = coefficients, margins

    @classmethod
    def constant(cls, value, margins):
        value = value if isinstance(value, IvDual) else IvDual.const(value, _K)
        c = IvDual.const(np.zeros(_SIZE), _K)
        c.vm[0], c.vr[0] = value.vm[0], value.vr[0]
        c.gm[:, 0], c.gr[:, 0] = value.gm[:, 0], value.gr[:, 0]
        return cls(c, margins)

    def cast(self, value):
        return value if isinstance(value, _IntervalJet) else self.constant(value, self.margins)

    def __add__(self, other):
        return _IntervalJet(self.c + self.cast(other).c, self.margins)

    __radd__ = __add__

    def __neg__(self):
        return _IntervalJet(-self.c, self.margins)

    def __sub__(self, other):
        return _IntervalJet(self.c - self.cast(other).c, self.margins)

    def __rsub__(self, other):
        return self.cast(other) - self

    def __mul__(self, other):
        if not isinstance(other, _IntervalJet):
            return _IntervalJet(self.c * other, self.margins)
        result = None
        for left, right, valid in _CONV:
            term = _mask(_take(self.c, left) * _take(other.c, right), valid)
            result = term if result is None else result + term
        return _IntervalJet(result, self.margins)

    __rmul__ = __mul__

    def reciprocal(self):
        base = _take(self.c, [0])
        margin = float(ilo(np.abs(base.vm), base.vr)[0])
        self.margins.append(("denominator", margin))
        inverse = self.constant(1 / base, self.margins)
        tail = _IntervalJet(_mask(self.c, np.arange(_SIZE) != 0), self.margins)
        delta = tail * inverse
        square = delta * delta
        return inverse * (1 - delta + square - square * delta)

    def __truediv__(self, other):
        if not isinstance(other, _IntervalJet):
            return _IntervalJet(self.c / other, self.margins)
        return self * other.reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal() * other

    def sqrt(self):
        base = _take(self.c, [0])
        self.margins.append(("radicand", float(base.lower()[0])))
        root = self.constant(base.sqrt("physical-jet-radicand"), self.margins)
        tail = _IntervalJet(_mask(self.c, np.arange(_SIZE) != 0), self.margins)
        # Dividing by a constant dual avoids a recursive series inversion.
        delta = _IntervalJet(tail.c / base, self.margins)
        square = delta * delta
        return root * (1 + delta / 2 - square / 8 + square * delta / 16)


def _validate_box(center, radii):
    center, radii = np.asarray(center, float), np.asarray(radii, float)
    if (center.shape != (_K,) or radii.shape != (_K,)
            or not np.isfinite(center).all() or not np.isfinite(radii).all()
            or np.any(radii < 0)):
        raise ValueError("Expected twelve finite centers and nonnegative radii")
    lo, hi = ilo(center, radii), ihi(center, radii)
    if (np.any(lo[:3] <= -1) or np.any(hi[:3] >= 1)
            or np.any(lo[3:6] <= 1) or np.any(lo[6:8] <= 0)
            or np.any(lo[10:] <= -1) or np.any(hi[10:] >= 1)):
        raise ValueError("Box is outside the transmitted flat-center shape domain")
    return center, radii


def interval_cubic_jet(center, radii):
    """Enclose G and its 40x12 Jacobian over a closed shape box.

    Returns (coefficient_mid2x20, coefficient_rad2x20, Jmid40x12,
    Jrad40x12, branch_margins). A and sigma are signed sines. Margins concern
    only the independent-rotor expansion center, not a moving optical ray.
    Positive square-root branches and all denominator margins are verified.
    """
    center, radii = _validate_box(center, radii)
    margins = []
    params = [_IntervalJet.constant(IvDual.param(x, r, i, _K), margins)
              for i, (x, r) in enumerate(zip(center, radii))]
    amplitudes, glasses = params[:3], params[3:6]
    distance, gap = params[6:8]
    outputs = []
    for axis in range(2):
        air = params[10 + axis]
        position = params[8 + axis] + 6 * air / (1 - air * air).sqrt()
        for i, (index, length) in enumerate(zip(glasses, (gap, gap, distance))):
            rotor = _IntervalJet.constant(0., margins)
            rotor.c.vm[1 + i] = 1.
            sine = amplitudes[i] * rotor
            cosine = (1 - sine * sine).sqrt()
            vertical = (index * index - air * air).sqrt()
            glass_tangent = air / vertical
            tangential = air * cosine + vertical * sine
            outgoing = tangential * cosine - (1 - tangential * tangential).sqrt() * sine
            outgoing_tangent = outgoing / (1 - outgoing * outgoing).sqrt()
            face_tangent = sine / cosine
            position = ((position + 3 * glass_tangent)
                        * (1 - face_tangent * outgoing_tangent)
                        / (1 - face_tangent * glass_tangent)
                        + length * outgoing_tangent)
            air = outgoing
        outputs.append(position.c)
    arrays = (np.stack([v.vm for v in outputs]), np.stack([v.vr for v in outputs]),
              np.concatenate([v.gm.T for v in outputs]), np.concatenate([v.gr.T for v in outputs]))
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError("Nonfinite interval coefficient or Jacobian")
    summary = {"minimum_radicand_lower": min(v for k, v in margins if k == "radicand"),
               "minimum_denominator_absolute_lower": min(v for k, v in margins if k == "denominator"),
               "scope": "independent-rotor flat-center branches only"}
    return *arrays, summary


def _interval_matmul(am, ar, bm, br):
    """A-fp-only matrix product, with every summand enclosed by ivx."""
    am, ar, bm, br = map(np.asarray, (am, ar, bm, br))
    if am.ndim != 2 or bm.ndim != 2 or am.shape[1] != bm.shape[0]:
        raise ValueError("Incompatible interval matrix dimensions")
    result = None
    for k in range(am.shape[1]):
        product = mmul(am[:, k, None], ar[:, k, None], bm[None, k, :], br[None, k, :])
        result = product if result is None else madd(*result, *product)
    return result


def _positive_product_upper(matrix, vector):
    mid, rad = _interval_matmul(matrix, np.zeros_like(matrix),
                                vector[:, None], np.zeros((len(vector), 1)))
    upper = ihi(mid, rad)[:, 0]
    # Entirely zero products are exactly zero, including their rounding
    # error. Preserve that fact rather than later dividing by a TINY guard.
    exact_zero = np.all((matrix == 0.) | (vector[None, :] == 0.), axis=1)
    return np.where(exact_zero, 0., upper)


def native_radius_bounds(center, radii, *, epsilon=1.):
    """Outward native coordinate radii; speed and phase are not included.

    Wedge entries become asin(epsilon*A) in degrees. The derivative estimate
    uses pi>3.14159265358979 (a strict rational lower bound), with interval
    primitives for all subsequent arithmetic; no libm asin is trusted.
    """
    center, radii = _validate_box(center, radii)
    if not np.isfinite(epsilon) or not 0 < epsilon <= 1:
        raise ValueError("Expected 0<epsilon<=1")
    result = radii.copy()
    for i in (0, 1, 2, 10, 11):
        scale = epsilon if i < 3 else 1.
        em, er = mmul(*madd(abs(center[i]), 0., radii[i], 0.), scale, 0.)
        zm, zr = msqrt(*msub(1., 0., *mmul(em, er, em, er)))
        derivative = mdiv(180., 0., *mmul(3.14159265358979, 0., zm, zr))
        result[i] = float(ihi(*mmul(*mmul(radii[i], 0., scale, 0.), *derivative)))
    return result


def coefficient_noise_allowance(certificate, *, epsilon=1., caps=None):
    """Reuse one normalized shape box with cap_j/epsilon**degree_j.

    Homogeneity G_degree(epsilon*alpha)=epsilon**degree G_degree(alpha)
    makes the normalized cubic jet independent of epsilon exactly. DFT caps
    require the separately justified, fixed degree-four projection chart;
    this routine does not establish them for unknown or fitted rotors.
    """
    if not np.isfinite(epsilon) or not 0 < epsilon <= 1:
        raise ValueError("Expected 0<epsilon<=1")
    caps = DFT_COEFFICIENT_CAPS if caps is None else np.asarray(caps, float)
    if caps.shape != (40,) or not np.isfinite(caps).all() or np.any(caps < 0):
        raise ValueError("Expected forty nonnegative finite coefficient caps")
    scale_m, scale_r = np.ones(40), np.zeros(40)
    degrees = np.tile(CUBIC_DEGREES, 2)
    for degree in range(1, 4):
        active = degrees >= degree
        scale_m[active], scale_r[active] = mmul(scale_m[active], scale_r[active], epsilon, 0.)
    weights = ihi(*mdiv(caps, np.zeros(40), scale_m, scale_r))
    if not np.isfinite(weights).all():
        raise ValueError("Wedge scale is outside the finite certificate arithmetic range")
    C = np.asarray(certificate["left_inverse_binary"], float)
    gains = _positive_product_upper(np.abs(C), weights)
    if not np.isfinite(gains).all():
        raise ValueError("Nonfinite preconditioned coefficient amplification")
    available = np.asarray(certificate["self_map_available_radius_lower"], float)
    per_coordinate = np.zeros(_K)
    active = gains > 0
    per_coordinate[active] = np.maximum(0., ilo(*mdiv(available[active], 0., gains[active], 0.)))
    per_coordinate[~active] = np.inf
    eta_max = float(np.min(per_coordinate)) if certificate["contraction_certified"] else 0.
    return {"epsilon": float(epsilon), "coefficient_eta_max": eta_max,
            "coefficient_caps_normalized_upper": weights.tolist(),
            "preconditioned_coefficient_gain_upper": gains.tolist(),
            "eta_limits_by_parameter_lower": per_coordinate.tolist(),
            "native_radius_bounds": native_radius_bounds(certificate["center"], certificate["radii"], epsilon=epsilon).tolist()}


def certify_cubic_coefficient_box(center, radii, *, left_inverse, coefficient_caps=None,
                                   coefficient_eta=0., epsilon=1.):
    """Certify T_z(x)=x+C(z-G(x)) on a twelve-dimensional shape box.

    The supplied binary64 C is only a proposal. The interval calculation
    validates I-C*J(X), including midpoint roundoff. z0 is the binary midpoint
    of a rigorous point evaluation of G(center); its evaluation error is
    included in the self-map test. For |z-z0|<=caps*eta, a successful test
    proves a unique fixed point of T_z in X. It does NOT prove G(x)=z for
    arbitrary forty-dimensional z. If z is physically compatible in X that
    unique fixed point is the compatible parameter. G itself is injective
    on X whenever contraction_certified is true.
    """
    center, radii = _validate_box(center, radii)
    if np.any(radii <= 0):
        raise ValueError("A contraction box requires strictly positive radii")
    C = np.asarray(left_inverse, float)
    if C.shape != (_K, 40) or not np.isfinite(C).all():
        raise ValueError("Expected a finite 12x40 proposed left inverse")
    if not np.isfinite(coefficient_eta) or coefficient_eta < 0:
        raise ValueError("Expected a finite nonnegative coefficient allowance")
    cm, cr, _, _, point_margins = interval_cubic_jet(center, np.zeros(_K))
    _, _, jm, jr, margins = interval_cubic_jet(center, radii)
    product_m, product_r = _interval_matmul(C, np.zeros_like(C), jm, jr)
    defect_m, defect_r = msub(np.eye(_K), np.zeros((_K, _K)), product_m, product_r)
    defect_abs = ihi(np.abs(defect_m), defect_r)
    image_radii = _positive_product_upper(defect_abs, radii)
    row_norm = ihi(*mdiv(image_radii, np.zeros(_K), radii, np.zeros(_K)))
    drift = _positive_product_upper(np.abs(C), cr.reshape(40))
    available = ilo(*msub(*msub(radii, np.zeros(_K), image_radii, np.zeros(_K)), drift, np.zeros(_K)))
    q = float(np.max(row_norm))
    result = {"scope": "nonlinear preconditioned cubic coefficient equation; no full native recovery claim",
              "shape_names": list(SHAPE_NAMES), "center": center.tolist(), "radii": radii.tolist(),
              "left_inverse_binary": C.tolist(), "nominal_coefficient_midpoint": cm.tolist(),
              "nominal_coefficient_roundoff_radius": cr.tolist(),
              "weighted_contraction_upper": q, "weighted_row_norms_upper": row_norm.tolist(),
              "contraction_certified": bool(q < 1), "point_roundoff_drift_upper": drift.tolist(),
              "self_map_available_radius_lower": available.tolist(), "branch_margins": margins,
              "point_branch_margins": point_margins,
              "all_forty_equations_solved": False, "native_record_recovery_certified": False,
              "rigor_assumption": "ivx A-fp; no libm or BLAS assumption used"}
    allowance = coefficient_noise_allowance(result, epsilon=epsilon, caps=coefficient_caps)
    result["noise_allowance"] = allowance
    result["coefficient_eta_requested"] = float(coefficient_eta)
    result["self_map_certified"] = bool(q < 1 and np.all(available > 0)
                                         and coefficient_eta <= allowance["coefficient_eta_max"])
    return result
