"""A necessary diameter bound on every speed/phase when the wedge sizes are bounded."""

from fractions import Fraction as Q
from local_projection import CTX

U = Q(13, 40)
NMIN, NMAX = Q(13, 10), Q(9, 5)
Q0 = Q(5, 9)


def sqrt_lower(x):
    return CTX.interval(x).sqrt().lower


def diameter_upper(wedges, screen_distance):
    """Bound the distance of two physical readings for fixed scanner hardware."""
    wedges = tuple(map(Q, wedges))
    if len(wedges) != 3 or min(wedges) < 0 or max(wedges) > U:
        raise ValueError("expected three upper bounds on absolute wedge slopes")
    if not Q(50) <= screen_distance <= 200:
        raise ValueError("expected a native screen-distance upper bound")
    deviation, radius, displacement = Q(0), Q(12), Q(0)
    base_gap = Q0 * (1 / sqrt_lower(1 - Q0**2) - 1 / NMAX)
    for r, length in zip(wedges, (18, 18, 3 + screen_distance)):
        q = Q0 + deviation
        lower_glass = sqrt_lower(NMIN**2 - q**2)
        incoming = lower_glass - r * q
        delta = 1 - q**2 - 2 * NMAX * r * q - r**2 * (NMAX**2 - 1)
        if incoming <= 0 or delta <= 0:
            return None
        next_deviation = deviation + r * (NMAX**2 - 1) / (incoming + sqrt_lower(delta))
        # Compress the increasingly long rational endpoints outward.
        next_deviation = CTX.interval(next_deviation).upper
        outgoing = Q0 + next_deviation
        if outgoing >= 1:
            return None
        lower_air = sqrt_lower(1 - outgoing**2)
        glass_slope = q / lower_glass
        air_slope = outgoing / lower_air
        # The Jacobian norm of q/sqrt(n²-|q|²) decreases with n.
        glass_error = NMIN**2 * deviation / lower_glass**3
        air_error = next_deviation / lower_air**3
        exit_radius = radius + length * glass_slope
        displacement += length * max(glass_error, air_error) + r * exit_radius * base_gap
        displacement = CTX.interval(displacement).upper
        radius = CTX.interval(radius + length * max(glass_slope, air_slope)).upper
        deviation = next_deviation
    return 2 * displacement


def diameter_lower(pairs, eps, i, j):
    dx, dy = (Q(pairs[i][a]) - Q(pairs[j][a]) for a in (0, 1))
    numerator = dx * dx + dy * dy - 2 * eps * (abs(dx) + abs(dy))
    if numerator <= 0:
        return Q(0)
    return numerator / CTX.interval(dx * dx + dy * dy).sqrt().upper


def coverage(pairs, eps, divisions=64):
    """Exhaust a partition of the bounding wedge and distance prior.

    The receipt stores only maximal pruned prefixes for wedge #3; their
    complements describe the explicit remaining search set.
    """
    # Select a far-apart measured pair. The rigorous lower bound uses its
    # exact rational coordinates and requires no optimal-pair assertion.
    import numpy as np

    data = np.asarray(pairs, float)
    d = np.sum((data[:, None, :] - data[None, :, :]) ** 2, axis=2)
    i, j = (int(k) for k in np.unravel_index(d.argmax(), d.shape))
    lower = diameter_lower(pairs, eps, i, j)
    step = U / divisions
    removed, sections = 0, []
    for dh in range(75, 201, 25):
        slabs = []
        for a in range(1, divisions + 1):
            for b in range(1, divisions + 1):
                low, high = 0, divisions
                while low < high:
                    m = (low + high + 1) // 2
                    upper = diameter_upper((a * step, b * step, m * step), dh)
                    if upper is not None and upper < lower:
                        low = m
                    else:
                        high = m - 1
                if low == 0:
                    break
                slabs.append([a, b, low])
                removed += low
            if not slabs or slabs[-1][0] != a:
                break
        sections.append({"distance_upper": dh, "excluded_first_two_cells_and_third_prefix": slabs})
    return {
        "rows": [i, j],
        "lower": str(lower),
        "divisions": divisions,
        "signed_wedge_envelope": str(U),
        "sections": sections,
        "excluded_envelope_fraction": str(Q(removed, 6 * divisions**3)),
    }
