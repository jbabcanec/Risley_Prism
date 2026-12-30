"""Three general wedges: every prism has two faces, each with its own tilt.

A prism is the glass between two planes that turn rigidly about the axis.
In the frame of the prism the entrance face has slope vector sin_j and the
exit face has slope vector sout_j (two numbers each). At time t the faces are

    entrance:  z = zeta_j       + (R(2 pi N_j t) sin_j)  . x
    exit:      z = zeta_j + h_j + (R(2 pi N_j t) sout_j) . x

so the glass thickness at transverse point x is h_j + (sout_j - sin_j) . x.
The wedge vector sout_j - sin_j points to the thick side. A catalogue wedge
with its square face toward the source has sin_j = 0. The same wedge turned
round has sout_j = 0. A wedge that sits tilted in its mount has both nonzero.

Parameter vector W (24 numbers when the thicknesses are given and the two air
gaps are equal):

    W[0:3]    N_j, signed turns per second
    W[3:9]    sin_1x, sin_1y, sin_2x, sin_2y, sin_3x, sin_3y
    W[9:15]   sout_1x, sout_1y, ..., sout_3y
    W[15:18]  n_j
    W[18]     d, last vertex to screen
    W[19]     g, air gap between successive prisms on the axis
    W[20:22]  launch slopes
    W[22:24]  launch offset b on the plane L0 upstream of the first vertex

The phase of a rotor is the direction of its two slope vectors at t = 0, so
there is no separate phase parameter.
"""
import math

from stack import trace_planes, FL


def rot(v, theta, ops):
    c, s = ops.cos(theta), ops.sin(theta)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def spot_wedges(W, t, h=(3, 3, 3), L0=6, ops=FL, check=True, detail=None, gaps=None):
    """Screen point at time t for three general wedges."""
    g = (W[19], W[19]) if gaps is None else gaps
    surf = []
    z = 0
    for j in range(3):
        theta = 2 * ops.pi * W[j] * t
        sin_j = rot((W[3 + 2 * j], W[4 + 2 * j]), theta, ops)
        sout_j = rot((W[9 + 2 * j], W[10 + 2 * j]), theta, ops)
        surf.append((z, sin_j, W[15 + j]))
        surf.append((z + h[j], sout_j, 1))
        z = z + h[j] + (g[j] if j < 2 else W[18])
    return trace_planes(surf, z, (W[20], W[21]), (W[22], W[23]), L0, ops, check, detail)


def from_word(par, orient):
    """Embed an 18-vector of the one-tilted-face model (stack.spot) as general wedges."""
    W = [0.0] * 24
    W[0:3] = par[0:3]
    for j in range(3):
        a = math.tan(par[3 + j])
        u = (a * math.cos(par[6 + j]), a * math.sin(par[6 + j]))
        if orient[j] == "F":
            W[9 + 2 * j], W[10 + 2 * j] = u
        else:
            W[3 + 2 * j], W[4 + 2 * j] = -u[0], -u[1]
    W[15:18] = par[9:12]
    W[18], W[19] = par[12], par[13]
    W[20], W[21] = math.tan(par[14]), math.tan(par[15])
    W[22], W[23] = par[16], par[17]
    return W


NAMES = (["N1", "N2", "N3"]
         + [f"in{j}{c}" for j in (1, 2, 3) for c in "xy"]
         + [f"out{j}{c}" for j in (1, 2, 3) for c in "xy"]
         + ["n1", "n2", "n3", "d", "g", "tilt_x", "tilt_y", "bx", "by"])
