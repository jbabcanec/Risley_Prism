"""Three rotating wedge prisms and a screen.

Lengths are counted in prism thicknesses and time in exposures, so a speed is a number of turns
per exposure. Nothing in the model depends on the size of a setup.

A setup is a list of 24 numbers:

    0-2      speed of each prism, signed
    3-8      entrance face slopes   a1x a1y  a2x a2y  a3x a3y    at time 0
    9-14     exit face slopes       b1x b1y  b2x b2y  b3x b3y    at time 0
    15-17    glass index of each prism
    18       distance from the last prism to the screen
    19       air gap between neighboring prisms
    20-21    slope of the incoming beam
    22-23    position of the incoming beam, two thicknesses before the first prism

Prisms are listed in the order the beam meets them. A face with slope s is the plane
z = c + s . (x, y) and turns with its prism. The point (0, 0, c) lies on the rotation axis.
"""
import numpy as np

THICKNESS = 1.0
LAUNCH = 2.0          # the beam position is reported this far before the first prism
NUMBERS = 24
NAMES = (["speed %d" % j for j in (1, 2, 3)]
         + ["entrance slope %d%s" % (j, c) for j in (1, 2, 3) for c in "xy"]
         + ["exit slope %d%s" % (j, c) for j in (1, 2, 3) for c in "xy"]
         + ["glass %d" % j for j in (1, 2, 3)]
         + ["screen distance", "gap", "beam slope x", "beam slope y", "beam position x", "beam position y"])


def trace(setups, times):
    """Ray trace of a batch of setups, shape (batch, 24).

    Returns the screen points, shape (2 * len(times), batch), and for each setup whether the light
    passes every face at every time. Works on complex numbers too, which gives exact derivatives.
    """
    p = np.atleast_2d(setups).T
    t = np.asarray(times, float)[:, None]
    Z = 1 / np.sqrt(1 + p[20] ** 2 + p[21] ** 2)
    qx, qy, Z = Z * p[20] + 0 * t, Z * p[21] + 0 * t, Z + 0 * t        # direction of the ray times the index
    x, y = p[22] + 0 * t, p[23] + 0 * t
    z = -LAUNCH + 0 * x
    passes = np.ones(p.shape[1], dtype=bool)
    vertex = 0.0
    for j in range(3):
        c, s = np.cos(2 * np.pi * p[j] * t), np.sin(2 * np.pi * p[j] * t)
        for face, plane, change in ((3 + 2 * j, vertex, p[15 + j] ** 2 - 1),
                                    (9 + 2 * j, vertex + THICKNESS, 1 - p[15 + j] ** 2)):
            sx, sy = c * p[face] - s * p[face + 1], s * p[face] + c * p[face + 1]
            rx, ry = qx / Z, qy / Z
            facing = 1 - (sx * rx + sy * ry)
            travel = (plane - z + sx * x + sy * y) / facing
            x, y, z = x + travel * rx, y + travel * ry, z + travel
            # Snell's law: the ray changes only along the normal (-s, 1) of the face
            P = Z - (sx * qx + sy * qy)
            inside = P * P + (1 + p[face] ** 2 + p[face + 1] ** 2) * change
            root = np.sqrt(np.where(inside.real < 1e-10, 1e-10, inside))
            kick = change / (P + root)
            qx, qy, Z = qx - kick * sx, qy - kick * sy, Z + kick
            passes &= np.all((facing.real > 0) & (travel.real > 0) & (P.real > 0) & (inside.real >= 1e-10) & (Z.real > 0), axis=0)
        vertex = vertex + THICKNESS + (p[19] if j < 2 else p[18])
    travel = vertex - z
    passes &= np.all(travel.real > 0, axis=0)
    points = np.stack((x + travel * qx / Z, y + travel * qy / Z), axis=1)
    return points.reshape(2 * len(t), -1), passes


def spots(setup, times):
    """Screen points of one setup, shape (len(times), 2)."""
    return trace(np.asarray(setup, float), times)[0].reshape(-1, 2)


def light_passes(setup, times):
    """True if the beam gets through all six faces and reaches the screen at every time."""
    points, passes = trace(np.asarray(setup, float), times)
    return bool(passes[0]) and bool(np.isfinite(points).all())
