"""Proof that a setup redraws a scan.

The setup is traced again with interval arithmetic and outward rounding (mpmath.iv), in code that
shares nothing with the solver. A positive answer is a proof that the light passes every face at
every exposure and that every coordinate is within the tolerance. It says nothing about whether
another setup does the same.
"""
from fractions import Fraction

from mpmath import iv

THICKNESS, LAUNCH = 1, 2


def _exact(raw):
    sign, mantissa, exponent, _ = raw
    value = Fraction(-int(mantissa) if sign else int(mantissa))
    return value * Fraction(2) ** exponent


def _trace(v, k):
    """Interval screen point at exposure k, or None if some strict test is not proved."""
    Z = 1 / iv.sqrt(1 + v[20] * v[20] + v[21] * v[21])
    qx, qy = Z * v[20], Z * v[21]
    px, py, z, vertex = v[22], v[23], iv.mpf(-LAUNCH), iv.mpf(0)
    for j in range(3):
        angle = 2 * iv.pi * v[j] * k
        c, s, n = iv.cos(angle), iv.sin(angle), v[15 + j]
        for face, plane, change in ((3 + 2 * j, vertex, n * n - 1), (9 + 2 * j, vertex + THICKNESS, 1 - n * n)):
            sx, sy = c * v[face] - s * v[face + 1], s * v[face] + c * v[face + 1]
            rx, ry = qx / Z, qy / Z
            facing = 1 - (sx * rx + sy * ry)
            if not facing.a > 0:
                return None
            travel = (plane - z + sx * px + sy * py) / facing
            if not travel.a > 0:
                return None
            px, py, z = px + travel * rx, py + travel * ry, z + travel
            P = Z - (sx * qx + sy * qy)
            inside = P * P + (1 + v[face] * v[face] + v[face + 1] * v[face + 1]) * change
            if not (P.a > 0 and inside.a > 0):
                return None
            kick = change / (P + iv.sqrt(inside))
            qx, qy, Z = qx - kick * sx, qy - kick * sy, Z + kick
            if not Z.a > 0:
                return None
        vertex = vertex + THICKNESS + (v[19] if j < 2 else v[18])
    travel = vertex - z
    if not travel.a > 0:
        return None
    return px + travel * qx / Z, py + travel * qy / Z


def check(setup, points, tolerance=None):
    """Largest error over all coordinates, proved, or None if the light is not proved to pass.

    setup      24 floating-point numbers, read as the exact binary fractions they are.
    points     pairs of numbers or decimal strings, one per exposure, read exactly.
    tolerance  if given, return True or False instead.
    """
    rows = [(Fraction(a), Fraction(b)) for a, b in points]
    worst = None
    for bits in (96, 160, 256):
        iv.prec = bits
        v = [iv.mpf(float(t)) for t in setup]
        worst = Fraction(0)
        for k, row in enumerate(rows):
            hit = _trace(v, k)
            if hit is None:
                worst = None
                break
            for interval, seen in zip(hit, row):
                low, high = (_exact(raw) for raw in interval._mpi_)
                worst = max(worst, abs(low - seen), abs(high - seen))
        if worst is not None and (tolerance is None or worst <= Fraction(tolerance)):
            break
    if tolerance is None:
        return None if worst is None else float(worst)
    return worst is not None and worst <= Fraction(tolerance)
