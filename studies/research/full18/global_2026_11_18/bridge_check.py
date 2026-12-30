"""Cross-check the sound sign test and volumetric accounting by an alternate calculation."""

from fractions import Fraction as Q
from itertools import product

from bridge_cone import DEFAULT_RECORD, grid_proof, read_record, sign_over_interval, witness


def wrap_check(k, left, right, positive):
    # Include phase uncertainty first. Use explicit translated half-circles,
    # retaining the endpoints. The tested bands cover every possible k*v.
    angular_left = k * left - 1
    angular_right = k * right + 1
    origin = 0 if positive else 10
    return any(20 * n + origin <= angular_left <= angular_right <= 20 * n + origin + 10
               for n in range(-36, 36))


def direct_counts(readings, noise, denominator):
    cells = list(range(-7 * denominator // 2, 7 * denominator // 2))
    high = []
    low = []
    for j in cells:
        left, right = Q(j, denominator), Q(j + 1, denominator)
        high.append({k for k, y in enumerate(readings)
                     if y > 5 + noise and wrap_check(k, left, right, False)})
        low.append({k for k, y in enumerate(readings)
                    if y < -5 - noise and wrap_check(k, left, right, True)})
    pos = neg = both = 0
    for i, j, k in product(range(len(cells)), repeat=3):
        above = bool(high[i] & high[j] & high[k])
        below = bool(low[i] & low[j] & low[k])
        pos += above
        neg += below
        both += above and below
    return pos, neg, both


def main():
    readings, noise = read_record(DEFAULT_RECORD)
    denominator = 6
    coarse = grid_proof(readings, noise, denominator)
    assert direct_counts(readings, noise, denominator) == (
        coarse["beam_positive_forced_cells"], coarse["beam_negative_forced_cells"],
        coarse["excluded_speed_cells"],
    )

    # Angular endpoint acceptance, wraparound, stationary and point rotors.
    for k in (0, 1, 39, 47, 161, 199):
        for j in range(-42, 42):
            for width in (0, 1):
                span = (Q(j, 12), Q(j + width, 12))
                for positive in (False, True):
                    assert sign_over_interval(k, span, positive) == wrap_check(k, *span, positive)

    boxes = [(Q("-3.05"), Q("-2.85")), (Q("-2.53"), Q("-2.34")),
             (Q("-2.02"), Q("-1.83"))]
    assert witness(readings, noise, boxes) == (1, 39)
    assert witness(readings, Q("0.379190"), boxes) == (1, 39)
    assert witness(readings, Q("0.379191"), boxes) == (1, None)
    assert witness([Q(0)] * 200, Q(0), boxes) == (None, None)

    # Recompute the published large count and check the exact fractions.
    actual = grid_proof(readings, noise, 200)
    assert actual["excluded_speed_cells"] == 406222015
    assert Q(actual["native_rectangle_volume_excluded_lower"]) == Q(3003912101, 5488000000)
    print("Passed explicit half-circle, Cartesian volume, exact endpoint, and saved-record checks.")


if __name__ == "__main__":
    main()
