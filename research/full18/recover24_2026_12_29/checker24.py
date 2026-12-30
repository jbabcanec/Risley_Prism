"""Exact check of a 24-number setup against a timed scan. Separate code from the fitting model.

check(pairs, epsilon, x) returns status YES only if interval arithmetic with outward rounding
(mpmath.iv) proves all of the following for the setup x, whose 24 numbers are taken as the exact
binary fractions they are:

  1. every number lies in the search class below, in exact comparison;
  2. at every exposure the ray passes all six faces: positive denominator, positive travel
     between faces and to the screen, P > 0, positive radicand, forward momentum;
  3. every screen coordinate is within epsilon of the scan.

Anything else returns UNKNOWN. A YES is a proof that the setup reproduces the scan. It says
nothing about whether other setups do.

Search class (limits of the search, the same for every scan):
    rotor rates             at most 3.5 turns per second in magnitude
    each face               tilted by at most 18 degrees, in any direction
    glass index             1.45 to 1.55
    screen distance         50 to 200 mm
    gap                     2 to 15 mm
    incident ray            each slope within 2 degrees, each offset within 5 mm
Given: thickness 3 mm of every prism, offset reported 6 mm before the first vertex, 20 exposures
per second starting at time zero.
"""
from fractions import Fraction as Q

from mpmath import iv

H = 3
L0 = 6
RATE = Q(7, 2)
TAN_FACE = Q(3249196, 10 ** 7)                           # below tan(18 degrees) = 0.324919696...
TAN_TILT = Q(349207, 10 ** 7)                            # below tan(2 degrees) = 0.034920769...
INDEX = (Q(29, 20), Q(31, 20))


def inside(x):
    """Exact membership in the search class. x: 24 Fractions."""
    faces = all(x[i] * x[i] + x[i + 1] * x[i + 1] <= TAN_FACE * TAN_FACE for i in range(3, 15, 2))
    return (all(abs(v) <= RATE for v in x[0:3]) and faces
            and all(INDEX[0] <= v <= INDEX[1] for v in x[15:18])
            and 50 <= x[18] <= 200 and 2 <= x[19] <= 15
            and abs(x[20]) <= TAN_TILT and abs(x[21]) <= TAN_TILT and abs(x[22]) <= 5 and abs(x[23]) <= 5)


def trace(x, count, bits):
    """Interval screen points for exposures 0 .. count-1, or None if a strict test is not proved."""
    iv.prec = bits
    v = [iv.mpf(float(t)) for t in x]                    # doubles are exact binary fractions
    out = []
    for k in range(count):
        t = iv.mpf(k) / 20
        Z = 1 / iv.sqrt(1 + v[20] * v[20] + v[21] * v[21])
        qx, qy = Z * v[20], Z * v[21]
        px, py, z = v[22], v[23], iv.mpf(-L0)
        vertex = iv.mpf(0)
        for j in range(3):
            ang = 2 * iv.pi * v[j] * t
            c, s = iv.cos(ang), iv.sin(ang)
            n = v[15 + j]
            for face in range(2):
                base = 3 + 2 * j if face == 0 else 9 + 2 * j
                sx, sy = c * v[base] - s * v[base + 1], s * v[base] + c * v[base + 1]
                cz = vertex if face == 0 else vertex + H
                step = n * n - 1 if face == 0 else 1 - n * n
                rx, ry = qx / Z, qy / Z
                den = 1 - (sx * rx + sy * ry)
                if not den.a > 0:
                    return None
                tau = (cz - z + sx * px + sy * py) / den
                if not tau.a > 0:
                    return None
                px, py, z = px + tau * rx, py + tau * ry, z + tau
                P = Z - (sx * qx + sy * qy)
                rad = P * P + (1 + v[base] * v[base] + v[base + 1] * v[base + 1]) * step
                if not (P.a > 0 and rad.a > 0):
                    return None
                mu = step / (P + iv.sqrt(rad))
                qx, qy, Z = qx - mu * sx, qy - mu * sy, Z + mu
                if not Z.a > 0:
                    return None
            vertex = vertex + H + (v[19] if j < 2 else v[18])
        tau = vertex - z
        if not tau.a > 0:
            return None
        out.append((px + tau * qx / Z, py + tau * qy / Z))
    return out


def check(pairs, epsilon, x):
    """pairs: list of (Fraction, Fraction) in mm. epsilon: Fraction in mm. x: 24 floats."""
    exact = [Q.from_float(float(t)) for t in x]
    if not inside(exact):
        return {"status": "UNKNOWN", "reason": "a number is outside the search class"}
    for bits in (96, 160, 256):
        spots = trace(x, len(pairs), bits)
        if spots is None:
            continue
        worst = Q(0)
        for hit, row in zip(spots, pairs):
            for interval, target in zip(hit, row):
                low_raw, high_raw = interval._mpi_
                lo, hi = _fraction(low_raw), _fraction(high_raw)
                worst = max(worst, abs(lo - target), abs(hi - target))
        if worst <= epsilon:
            return {"status": "YES", "max_error_mm": float(worst), "bits": bits}
    return {"status": "UNKNOWN", "reason": "the exact trace does not confirm the fit"}


def _fraction(raw):
    """The exact value of an interval endpoint (mpmath raw tuple sign, mantissa, exponent, bits)."""
    sign, man, exp, _ = raw
    num = -int(man) if sign else int(man)
    return Q(num * (1 << exp), 1) if exp >= 0 else Q(num, 1 << (-exp))
