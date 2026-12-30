"""Coupled vector-Snell stock model in the coordinates used by the guarantee note.

Same optics as practical_2026_11_18/timed_trace.trace_rays and
feasibility_2026_11_18/blind_fit.forward_batch (flat entry face, tilted exit face,
3 mm axial thickness, source 6 mm before the first face, lengths in mm).

Parameter vector theta (15 real numbers, float or complex for complex-step):
    f1 f2 f3    rotor speeds in Hz
    p1 p2 p3    rotor angles in radians at the reference time tc
    r1 r2 r3    wedge slopes (tan of the wedge angle); a zero slope is a flat plate
    tx ty       launch slopes
    bx by       source offset in mm
    g  d        common gap and screen distance in mm
"""
import numpy as np

INDEX = 1.51509
THICK = 3.0
SOURCE = 6.0
NAMES = ("f1", "f2", "f3", "p1", "p2", "p3", "r1", "r2", "r3", "tx", "ty", "bx", "by", "g", "d")


def trace(theta, times, tc=0.0, index=INDEX, guards=False):
    """Screen positions, shape (len(times), 2) + theta.shape[1:].

    theta has shape (15,) or (15, m); every operation is real-analytic, so a complex
    step in theta gives derivatives.
    """
    th = np.asarray(theta)
    lead = th.shape[1:]
    t = np.asarray(times, dtype=float).reshape((-1,) + (1,) * len(lead))
    f, p, r = th[0:3], th[3:6], th[6:9]
    tx, ty, bx, by, g, d = th[9], th[10], th[11], th[12], th[13], th[14]
    zeta = 1 / np.sqrt(1 + tx * tx + ty * ty)
    qx, qy = zeta * tx, zeta * ty
    x = bx + SOURCE * tx + 0 * t
    y = by + SOURCE * ty + 0 * t
    n2 = index * index
    ok = True
    for j in range(3):
        ang = 2 * np.pi * f[j] * (t - tc) + p[j]
        ux, uy = r[j] * np.cos(ang), r[j] * np.sin(ang)
        h = np.sqrt(n2 - qx * qx - qy * qy)
        inc = h - ux * qx - uy * qy
        disc = inc * inc - (1 + r[j] * r[j]) * (n2 - 1)
        kick = (n2 - 1) / (inc + np.sqrt(disc))
        zout = h - kick
        glass = (THICK + ux * x + uy * y) / inc
        x, y = x + glass * qx, y + glass * qy
        air_h = (d if j == 2 else g) - ux * x - uy * y
        qx, qy = qx + kick * ux, qy + kick * uy
        if guards:
            ok = ok & np.all((np.real(inc) > 0) & (np.real(disc) > 0) & (np.real(zout) > 0)
                             & (np.real(glass) > 0) & (np.real(air_h) > 0), axis=0)
        air = air_h / zout
        x, y = x + air * qx, y + air * qy
    out = np.stack((x, y), axis=1)
    return (out, ok) if guards else out


def jacobian(theta, times, tc=0.0, index=INDEX, cols=None):
    """Complex-step Jacobian, shape (len(times), 2, len(cols))."""
    theta = np.asarray(theta, dtype=float)
    cols = np.arange(15) if cols is None else np.asarray(cols)
    step = 1e-30
    pert = theta[:, None] + 1j * step * np.eye(15)[:, cols]
    return trace(pert, times, tc, index).imag / step


def to_codex(theta, tc=0.0):
    """Vector for blind_fit.forward_batch: phases referred to t = 0."""
    th = np.asarray(theta, dtype=float)
    out = np.zeros(18)
    out[0:3] = th[0:3]
    out[3:6] = th[6:9]
    out[6:9] = th[3:6] - 2 * np.pi * th[0:3] * tc
    out[9:12] = INDEX
    out[12], out[13] = th[14], th[13]
    out[14:16] = th[9:11]
    out[16:18] = th[11:13]
    return out
