"""Three general wedges, 24 unknowns: fast forward model for fitting.

Every prism has two tilted faces. Parameter vector (the order of audit_2026_12_29/wedge.py):

    x[0:3]    signed turns per second of the three rotors
    x[3:9]    entrance face slopes at t = 0: a1x, a1y, a2x, a2y, a3x, a3y
    x[9:15]   exit face slopes at t = 0:     b1x, b1y, b2x, b2y, b3x, b3y
    x[15:18]  glass indices
    x[18]     last exit vertex to screen (mm)
    x[19]     air gap between prisms on the axis (mm)
    x[20:22]  slopes of the incident ray
    x[22:24]  offset of the incident ray on the plane L0 = 6 mm before the first vertex (mm)

Given, not fitted: axial thickness 3 mm of every prism and L0. A face of prism j at time t is the
plane z = c + (R(2 pi N_j t) s) . x with c its vertex on the axis and s its slope at t = 0.

forward_batch works on a batch of parameter vectors and stays valid for complex steps, so the
Jacobian is exact to rounding. Outside the physical branch the radicand is clipped, which keeps
trial points finite and proves nothing: a caller must check a result with the exact tracer.
"""
import numpy as np

TIMES = np.arange(200) / 20
H = 3.0
L0 = 6.0
NP = 24


def forward_batch(parameters, check_physical=False, times=TIMES):
    """Screen points for a batch of setups. parameters: (batch, 24). Returns (2 len(times), batch)."""
    p = parameters.T
    tx, ty = p[20], p[21]
    Z = 1 / np.sqrt(1 + tx * tx + ty * ty)
    qx, qy = Z * tx, Z * ty
    x, y = p[22] + 0 * times[:, None], p[23] + 0 * times[:, None]
    z = -L0 + 0 * x
    Z = Z + 0 * x
    qx, qy = qx + 0 * x, qy + 0 * x
    physical = np.ones(len(parameters), dtype=bool) if check_physical else None
    vertex = 0.0
    for j in range(3):
        angle = 2 * np.pi * times[:, None] * p[j]
        c, s = np.cos(angle), np.sin(angle)
        n = p[15 + j]
        for face in range(2):
            base = 3 + 2 * j if face == 0 else 9 + 2 * j
            sx, sy = c * p[base] - s * p[base + 1], s * p[base] + c * p[base + 1]
            cz = vertex if face == 0 else vertex + H
            step = (n * n - 1) if face == 0 else (1 - n * n)
            rx, ry = qx / Z, qy / Z
            den = 1 - (sx * rx + sy * ry)
            tau = (cz - z + sx * x + sy * y) / den
            x, y, z = x + tau * rx, y + tau * ry, z + tau
            P = Z - (sx * qx + sy * qy)
            D = 1 + p[base] ** 2 + p[base + 1] ** 2
            rad = P * P + D * step
            root = np.sqrt(np.where(rad.real < 1e-10, 1e-10, rad))
            mu = step / (P + root)
            qx, qy, Z = qx - mu * sx, qy - mu * sy, Z + mu
            if check_physical:
                physical &= np.all((den.real > 0) & (tau.real > 0) & (P.real > 0) & (rad.real >= 1e-10) & (Z.real > 0), axis=0)
        vertex = vertex + H + (p[19] if j < 2 else p[18])
    tau = vertex - z
    if check_physical:
        physical &= np.all(tau.real > 0, axis=0)
    x, y = x + tau * qx / Z, y + tau * qy / Z
    screen = np.stack((x, y), axis=1).reshape(2 * len(times), -1)
    return (screen, physical) if check_physical else screen


def forward(x):
    return forward_batch(x[None, :])[:, 0]


def jacobian(x):
    return forward_batch(x + 1e-22j * np.eye(NP)).imag / 1e-22


def is_physical(x):
    screen, ok = forward_batch(np.asarray(x, float)[None, :], check_physical=True)
    return bool(ok[0]) and bool(np.isfinite(screen).all())


def from18(x18):
    """A square-entrance setup in the 18-number chart of feasibility_2026_11_18/blind_fit.py
    (speeds, signed wedge slopes, start angles, indices, d, g, launch slopes, offset) as 24 numbers."""
    x18 = np.asarray(x18, float)
    out = np.zeros(NP)
    out[0:3] = x18[0:3]
    for j in range(3):
        out[9 + 2 * j] = x18[3 + j] * np.cos(x18[6 + j])
        out[10 + 2 * j] = x18[3 + j] * np.sin(x18[6 + j])
    out[15:18] = x18[9:12]
    out[18:24] = x18[12:18]
    return out
