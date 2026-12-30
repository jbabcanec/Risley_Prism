"""Exact screen-radius guard and necessary rotor-return tests on the original full18 prior.

Input is a JSON object with 200 observations [[x,y], ...] in ideal clock order.
Coordinates can be JSON decimals or fraction strings. Supply a componentwise
error allowance on the command line. Calibration or candidate fields are unused.
"""

import argparse
import json
from fractions import Fraction as Q
from pathlib import Path


U = Q(13, 40)  # tan(18 degrees) < U
KICK = Q(93, 200)
H_MIN = Q(83, 100)
N_MAX = Q(9, 5)
TRIGGER = Q(23, 25)
SOURCE_RADIUS = Q(283, 40)
DEFAULT_RECORD = (
    Path(__file__).resolve().parents[1] / "certificate_engine" / "spotcheck"
    / "synthetic_fullvector_record.json"
)


def check_prior_inequalities():
    """Verify the rational relaxations in the proof by sign and squaring."""
    assert (1 - U**2)**2 < Q(4, 5)  # tan(18)^2 = 1 - 2/sqrt(5)
    assert 5 < (1 + 4*KICK/Q(3, 2))**2  # sin(18) = (sqrt(5)-1)/4
    assert H_MIN**2 < Q(13, 10)**2 - 1
    assert N_MAX**2 - 1 < Q(3, 2)**2 and 50 < SOURCE_RADIUS**2
    assert Q(3, 4)**2 < Q(3, 5)  # beam angles <30 degrees

    # First adverse projection after a large transverse direction.
    h = Q(21, 100)
    t = 1 + h*TRIGGER/Q(3, 2)
    d = 1 + U**2
    assert Q(3, 2)*h <= Q(8, 25)
    assert t**2 - d > Q(2, 5)**2
    assert Q(3, 2)*U/(t + Q(2, 5)) < Q(8, 25)

    # Second adverse projection, including the out-of-plane kick.
    h = Q(7, 25)
    assert U**2 - h**2 == Q(33, 200)**2
    assert h*Q(3, 5) - Q(33, 200)*KICK >= Q(9, 100)
    t = 1 + Q(9, 100)/Q(3, 2)
    assert Q(3, 2)*h == Q(21, 50)
    assert t**2 - d > Q(13, 100)**2
    assert Q(3, 2)*U/(t + Q(13, 100)) < Q(21, 50)

    first = TRIGGER - KICK
    following = TRIGGER - Q(8, 25)
    final = following - Q(21, 50)
    lower1 = (-SOURCE_RADIUS + 6*first + 5*first/N_MAX
              + 5*TRIGGER/N_MAX + 53*final)
    assert min(first/N_MAX, TRIGGER) == first/N_MAX
    assert min(TRIGGER/N_MAX, following) == TRIGGER/N_MAX
    assert min(following/N_MAX, final) == final
    assert lower1 == Q(8113, 900) > 9
    before = TRIGGER - 2*KICK
    # Eliminate the final air-flight length against the observed screen.
    # For |X2| >= TRIGGER and e along X2, v_e >= 59/100 and
    # c/R * (v_e + e.u) >= 7/40. Each exact comparison covers an entire
    # glass-index interval and is monotone in its endpoints.
    c_floor = Q(7, 40)
    assert TRIGGER**2 > Q(59, 100)**2*(N_MAX**2-TRIGGER**2)
    for index_hundredths in range(130, 180):
        lo = Q(index_hundredths, 100)
        hi = lo + Q(1, 100)
        projected_slope = U + c_floor*(1+U**2)/(lo-1)
        assert TRIGGER**2 > projected_slope**2 * (hi**2 - TRIGGER**2)
    lower2 = (-SOURCE_RADIUS + 6*before/Q(3, 4) + 18*before/H_MIN
              + 5*first/N_MAX + 53*Q(59, 100) + c_floor*(50-U*32))
    assert before < 0 and lower2 == Q(1198637, 37350) > 32

    assert 1 - TRIGGER**2 > Q(39, 100)**2
    assert Q(39, 100) - U*TRIGGER > Q(9, 100)
    m = Q(7, 8)
    assert (50 - U*9)/53 > m
    z = Q(1, 4)
    assert N_MAX**2 - 1 + m**2*z**2 < Q(38, 25)**2
    assert ((1-m)**2 + m**2)*z**2 + 2*(1-m)*z*Q(38, 25) < Q(39, 100)**2
    return lower1, lower2


def return_constant():
    """Endpoint Lipschitz bound when each face slope changes by at most 1/100."""
    # v=X/H and w=B/Z have Lipschitz constants n^2/H^3 and 1/Z^3.
    # n^2/(n^2-1)^(3/2) decreases for n>1.
    n0 = Q(13, 10)
    assert n0**4 < 9*(n0**2 - 1)**3
    assert 1 - U/H_MIN > Q(3, 5)
    dx, dp = Q(0), Q(0)
    pos = Q(13)  # |b|+6 sqrt(2) tan(25 deg) <13
    assert 6**2*Q(2, 3) < (13-SOURCE_RADIUS)**2
    for length, rho, z in [(18, Q(9, 100), Q(39, 100))]*2 + [
        (203, Q(7, 32), Q(1, 4))
    ]:
        dv = 3*dx
        dc = ((1 + 1/H_MIN)*dx + Q(3, 2))/(rho-Q(1, 200))
        db = dx + Q(3, 2) + U*dc
        dw = db/z**3
        exit_pos = pos + length/H_MIN
        dh = (U*dp + exit_pos + length*U*dv)/Q(3, 5)
        dp += length*max(dv, dw) + (1/H_MIN + 1/z)*dh
        pos += length*max(1/H_MIN, 1/z)
        dx = db
    return dp


def radius_certificate(observations, epsilon, include_widths=False):
    if len(observations) != 200 or any(len(row) != 2 for row in observations):
        raise ValueError("Expected 200 pairs on the ideal k/20 clock")
    if epsilon < 0:
        raise ValueError("The error allowance must be nonnegative")
    squared = [sum((abs(v) + epsilon)**2 for v in row) for row in observations]
    good = [value <= 81 for value in squared]
    count = sum(good)
    result = {"radius_test_passed": count == 200,
              "maximum_squared_radius_upper": str(max(squared)),
              "samples_with_all_three_guards": count,
              "samples_with_prism2_guard_at_least": sum(value <= 32**2 for value in squared)}
    second_only = [k for k, value in enumerate(squared) if 81 < value <= 32**2]
    if second_only:
        result["additional_prism2_guard_sample_indices"] = second_only
        result["bounds_at_radius_32_samples"] = {
            "R2_lower_strict": "9/100", "Z2_lower_strict": "39/100"
        }
    if not count:
        return result
    result["bounds_at_radius_9_samples"] = {
        "R1_R2_lower_strict": "9/100", "Z1_Z2_lower_strict": "39/100",
        "R3_lower_strict": "7/32", "Z3_lower_strict": "1/4"
    }
    if count != 200:
        result["radius_9_sample_indices"] = [k for k, passed in enumerate(good) if passed]
    lip = return_constant()
    result["screen_return_lipschitz_upper"] = str(lip)
    # Unit is Hz. A strict open tube uses the smallest L-infinity distance
    # of the signed speed triple to the full lattice (20/lag)*Z^3.
    widths = {}
    for lag in range(1, 200):
        size = max((abs(bi-ai) for k in range(200-lag) if good[k] and good[k+lag]
                    for ai, bi in zip(observations[k], observations[k+lag])),
                   default=Q(0)) - 2*epsilon
        if size > 0:
            widths[lag] = min(Q(1, 100), size/lip)*20/(2*Q(22, 7)*U*lag)
    result["positive_return_lags"] = len(widths)
    if include_widths:
        result["open_lattice_halfwidths_Hz_by_lag"] = {
            str(lag): str(width) for lag, width in widths.items()
        }
    if widths:
        strongest = max(widths, key=widths.get)
        result["largest_proved_halfwidth"] = {
            "lag": strongest, "Hz": str(widths[strongest]),
            "display_Hz": float(widths[strongest])
        }
    if 20 in widths:
        result["integer_speed_lattice_halfwidth_Hz"] = str(widths[20])
        result["integer_speed_lattice_display_Hz"] = float(widths[20])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", nargs="?", type=Path, default=DEFAULT_RECORD)
    parser.add_argument("--epsilon", type=Q, default=Q(1, 100000))
    parser.add_argument("--all-lags", action="store_true",
                        help="Include the exact signed-speed lattice width for each passing lag")
    args = parser.parse_args()
    check_prior_inequalities()
    data = json.loads(args.record.read_text(encoding="utf8"), parse_float=Q)
    if "model" in data and data["model"] != "coupled_vector_snell_three_prism":
        raise ValueError("An explicitly labelled model must be coupled_vector_snell_three_prism")
    if "timestamps" in data and list(map(Q, data["timestamps"])) != [Q(k,20) for k in range(200)]:
        raise ValueError("Expected the original ideal k/20 timestamps")
    rows = [tuple(map(Q, row)) for row in data["observations"]]
    result = radius_certificate(rows, args.epsilon, include_widths=args.all_lags)
    print(json.dumps({"epsilon": str(args.epsilon), **result}, indent=2))


if __name__ == "__main__":
    main()
