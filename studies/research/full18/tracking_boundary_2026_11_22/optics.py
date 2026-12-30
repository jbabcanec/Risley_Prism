"""Float copy of the centered three-wedge Snell bench used in tracking_limits_2026_11_20.

Same recursion as optical_tracking.trace (flat entrance face, tilted exit face,
3 mm vertex thickness, 8 mm gaps, 120 mm to the screen, slope 0.0679, index 1.51509).
Angles in radians, lengths in mm.  This module is for numerical work; certified
statements use the interval replay in the 2026-11-20 directory.
"""
import numpy as np

INDEX = 1.51509
SLOPE = 0.0679
GAP, DISTANCE, CLEAR = 8.0, 120.0, 10.04
THICK = 3.0


def trace(q, slopes=(SLOPE, SLOPE, SLOPE), want_faces=False):
    """Screen spot for shaft angles q (..., 3).  Vectorised over leading axes."""
    q = np.asarray(q, dtype=float)
    c, s = np.cos(q), np.sin(q)
    x = np.zeros(q.shape[:-1]); y = np.zeros_like(x)
    px = np.zeros_like(x); py = np.zeros_like(x)
    n2 = INDEX * INDEX
    face2 = np.zeros_like(x)
    for j in range(3):
        r = slopes[j]
        ux, uy = c[..., j] * r, s[..., j] * r
        h = np.sqrt(n2 - px * px - py * py)
        incoming = h - px * ux - py * uy
        discr = incoming * incoming - (1 + r * r) * (n2 - 1)
        kick = (n2 - 1) / (incoming + np.sqrt(discr))
        axial = h - kick
        thickness = THICK + x * ux + y * uy
        glass = thickness / incoming
        face2 = np.maximum(face2, x * x + y * y)
        x, y = x + glass * px, y + glass * py
        tilt = x * ux + y * uy
        face2 = np.maximum(face2, x * x + y * y + tilt * tilt)
        air = ((DISTANCE if j == 2 else GAP) - tilt) / axial
        px, py = px + kick * ux, py + kick * uy
        x, y = x + air * px, y + air * py
    out = np.stack([x, y], axis=-1)
    return (out, face2) if want_faces else out


def spot(q):
    return trace(q)


def jac(q, h=1e-6):
    """Central-difference Jacobian (2x3) at one configuration."""
    q = np.asarray(q, dtype=float)
    J = np.zeros((2, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        J[:, j] = (trace(q + e) - trace(q - e)) / (2 * h)
    return J


if __name__ == "__main__":
    R = trace(np.zeros(3))[0]
    print("native radius R =", repr(R))
    # effective first-order kicks: |dF/dq_j| at alignment
    J = jac(np.zeros(3))
    print("J at alignment:\n", J)
    # radius with one rotor reversed
    for j in range(3):
        q = np.zeros(3); q[j] = np.pi
        print("rotor", j + 1, "reversed -> x =", trace(q)[0])
    # depth Hessian at alignment: f(q) = R - F_x(q)
    h = 1e-4
    H = np.zeros((3, 3))
    f = lambda q: R - trace(q)[0]
    for i in range(3):
        for j in range(3):
            ei = np.zeros(3); ei[i] = h
            ej = np.zeros(3); ej[j] = h
            H[i, j] = (f(ei + ej) - f(ei - ej) - f(-ei + ej) + f(-ei - ej)) / (4 * h * h)
    print("Hessian of depth f=R-Fx at alignment:\n", H)
    print("row sums", H.sum(axis=1))
    out, face2 = trace(np.zeros(3), want_faces=True)
    print("max face radius at alignment", np.sqrt(face2))
