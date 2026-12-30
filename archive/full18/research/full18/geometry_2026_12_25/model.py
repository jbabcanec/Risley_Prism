"""Timed three-prism rays, with independently specified vertex thicknesses.

The 18 entries of a scanner vector, in physical beam order within each group:
    N[3] (signed Hz), alpha[3] (wedge magnitude, rad), phi[3] (initial
    thick-side azimuth, rad), n[3] (index relative to air), d, g (mm),
    beta_x, beta_y (launch tilts, rad), b_x, b_y (launch offsets, mm).

The first entrance is z=0. The offsets refer to the plane z=-launch_distance.
All three entrances are axial, the exit vertices are h_j mm downstream, and
the next planes are g, g, d mm beyond those vertices. The six faces are
frozen at each specified time in seconds. Strict tests apply at those times
only. No aperture, mechanical-clearance, rate or sampling prior is imposed.
These binary64 calculations are numerical evaluations, not interval proofs.
"""

from dataclasses import dataclass

import numpy as np


LENGTH_NAMES = ("bx", "by", "g", "d", "h1", "h2", "h3")
TRAVEL_NAMES = ("glass1", "air1", "glass2", "air2", "glass3", "air3")


class PhysicalError(ValueError):
    """A strictly forward, transmitted ray was required but not obtained."""


def _real(values, name, shape=None):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if shape is not None and values.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    return values


def _positive(values, slot, what):
    invalid = ~np.isfinite(values) | (values <= 0)
    if invalid.any():
        i = np.flatnonzero(invalid)[0]
        raise PhysicalError(f"sample {i}, slot {slot + 1}: {what}")


def _require_lengths(lengths):
    for name, value in zip(LENGTH_NAMES[2:], lengths[2:]):
        if value <= 0:
            raise PhysicalError(f"{name} must be positive")


def _require_travel(distances):
    invalid = ~np.isfinite(distances) | (distances <= 0)
    if invalid.any():
        i, j = np.argwhere(invalid)[0]
        raise PhysicalError(f"sample {i}: nonpositive or nonfinite {TRAVEL_NAMES[j]} travel")


@dataclass(frozen=True)
class AffineDesign:
    """Screen and traversal maps at fixed ray directions and launch plane.

    The common length vector is (bx, by, g, d, h1, h2, h3), all in mm.
    For m exposures the screen matrix is (m, 2, 7) and the travel matrix
    is (m, 6, 7). The last axis contracts against the length vector. Each
    travel row gives an actual axial distance in TRAVEL_NAMES order.
    Strict positivity is required on every row, as well as on g, d and h.
    Raw evaluations are available even outside this feasible set.
    """

    matrix: np.ndarray
    intercept: np.ndarray
    travel_matrix: np.ndarray
    travel_intercept: np.ndarray

    def predict(self, lengths):
        """Return (m, 2) signed screen coordinates without checking travel."""
        return self.intercept + self.matrix @ _real(lengths, "lengths", (7,))

    def travel(self, lengths):
        """Return (m, 6) signed axial glass and air distances."""
        return self.travel_intercept + self.travel_matrix @ _real(lengths, "lengths", (7,))

    def require_physical(self, lengths):
        """Raise PhysicalError on invalid nominal lengths or failed strict travel."""
        lengths = _real(lengths, "lengths", (7,))
        _require_lengths(lengths)
        _require_travel(self.travel_intercept + self.travel_matrix @ lengths)


def _propagate(parameters, times, launch_distance, columns):
    """Propagate one physical length vector or all affine coefficients at once.

    Each column supplies (bx, by, g, d, h1, h2, h3, L0). Directions depend
    only on the remaining parameters. Therefore the same intersections act
    linearly on every column, even when a basis vector itself is nonphysical.
    """
    t = _real(times, "times")
    if t.ndim != 1 or t.size == 0:
        raise ValueError("times must be a nonempty 1-D sequence of seconds")
    L0 = _real(launch_distance, "launch_distance", ()).item()
    if L0 < 0:
        raise ValueError("launch_distance must be nonnegative")
    rates, alpha, phi, indices = parameters[:12].reshape(4, 3)
    beta = parameters[14:16]
    if (alpha < 0).any() or (alpha >= np.pi / 2).any():
        raise ValueError("wedge magnitudes must be in [0, pi/2) radians")
    if (np.abs(beta) >= np.pi / 2).any():
        raise ValueError("launch tilts must be in (-pi/2, pi/2) radians")
    if (indices < 1).any():
        raise ValueError("relative indices must be at least one")

    # The last column carries L0 for the affine intercept or the single ray.
    columns[7, -1] = L0
    s = np.tan(beta)
    p0 = columns[:2] + s[:, None] * columns[7]
    q0 = s / np.sqrt(1.0 + s @ s)
    p = np.broadcast_to(p0, (t.size, *p0.shape))
    q = np.broadcast_to(q0, (t.size, 2))
    travel = []
    for j, n in enumerate(indices):
        theta = phi[j] + 2 * np.pi * rates[j] * t
        u = np.tan(alpha[j]) * np.column_stack((np.cos(theta), np.sin(theta)))
        q2 = np.sum(q * q, axis=1)
        _positive(1 - q2, j, "nonforward entrance ray")
        _positive(n * n - q2, j, "critical or reflecting entrance")
        H = np.sqrt(n * n - q2)
        P = H - np.sum(u * q, axis=1)
        _positive(P, j, "backward or grazing incidence on exit")
        contrast = (n - 1) * (n + 1)
        E2 = P * P - (1 + np.sum(u * u, axis=1)) * contrast
        _positive(E2, j, "critical incidence or total internal reflection")
        jump = contrast / (P + np.sqrt(E2))
        Z = H - jump
        _positive(Z, j, "nonforward exit ray")

        # z = h + u.x, x = p + z*q/H. Eliminate z without clipping roots.
        height = columns[4 + j] + np.einsum("ti,tik->tk", u, p)
        step = height / P[:, None]
        x = p + q[:, :, None] * step[:, None, :]
        nominal = columns[3 if j == 2 else 2]
        air = nominal - np.einsum("ti,tik->tk", u, x)
        travel.extend((H[:, None] * step, air))
        q = q + jump[:, None] * u
        v = q / Z[:, None]
        p = x + v[:, :, None] * air[:, None, :]
    distances = np.stack(travel, axis=1)
    if not np.isfinite(p).all() or not np.isfinite(distances).all():
        raise FloatingPointError("nonfinite propagation result")
    return p, distances


def trace(parameters, times, thicknesses, launch_distance=0):
    """Return (m, 2) spot coordinates in mm for m instantaneous exposures.

    thicknesses is a required vector of three positive axial lengths in mm.
    With the default launch plane, the offsets are first-entrance coordinates.
    A failed physical test at any exposure rejects the full trace.
    """
    par = _real(parameters, "parameters", (18,))
    h = _real(thicknesses, "thicknesses", (3,))
    lengths = np.r_[par[16:18], par[13], par[12], h]
    _require_lengths(lengths)
    columns = np.r_[lengths, 0.0][:, None]
    spots, distances = _propagate(par, times, launch_distance, columns)
    _require_travel(distances[:, :, 0])
    return spots[:, :, 0]


def affine_design(parameters, times, launch_distance=0):
    """Build an AffineDesign without selecting or fitting any unknown lengths.

    The 18-vector positions for d, g, bx, by are ignored, including NaNs.
    Incidence, transmission and forward directions are checked here. Check
    nominal lengths and strict traversal with design.require_physical later.
    """
    par = np.asarray(parameters)
    if par.shape != (18,):
        raise ValueError("parameters must have shape (18,)")
    directions = np.zeros(18)
    directions[:12] = _real(par[:12], "rotor parameters")
    directions[14:16] = _real(par[14:16], "launch tilts")
    spots, distances = _propagate(directions, times, launch_distance, np.eye(8))
    return AffineDesign(spots[:, :, :7], spots[:, :, 7],
                        distances[:, :, :7], distances[:, :, 7])
