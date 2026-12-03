"""Exact data-only speed exclusions for the coupled-vector k/20 clock.

The only geometric priors used by this filter are positive transmission and
sequential travel, positive glass contrast, a +/-5 vertical source offset, the
full +/-18 degree initial phase range, and the +/-3.5 Hz native speed range.
"""

import argparse
import json
from fractions import Fraction as Q
from pathlib import Path


DEFAULT_RECORD = (
    Path(__file__).resolve().parents[1]
    / "continuation_2026_10_13/roundtrip_demo/scan_input.json"
)
SPEED_LIMIT = Q(7, 2)


def read_record(path):
    record = json.loads(path.read_text(encoding="utf-8"), parse_float=Q)
    rows = record["samples"]
    if len(rows) != 200 or any(
        row["sample"] != k or Q(row["time_exact"]) != Q(k, 20)
        for k, row in enumerate(rows)
    ):
        raise ValueError("the filter expects the 200 ordered samples at exact k/20")
    noise = Q(record["observation_error_per_coordinate_exact"])
    if noise < 0:
        raise ValueError("the observation error must be nonnegative")
    return [Q(row["y"]) for row in rows], noise


def sign_over_interval(sample, speed, positive):
    """Check the weak sign on a closed signed-speed interval and all phases."""
    left, right = speed
    if not -SPEED_LIMIT <= left <= right <= SPEED_LIMIT:
        raise ValueError("speed interval lies outside the native prior")
    # Phase in twentieths of a turn is k*v + [-1,1]. Each allowed
    # half-circle therefore has an eroded center interval of length eight.
    start = 1 if positive else 11
    turn = (sample * left - start) // 20
    return sample * right <= 20 * turn + start + 8


def witness(readings, noise, speeds):
    """Return timestamps forcing each sign of beam_y over the supplied box.

    speeds are intervals for sign(wedge_j) * N_j. If both timestamps are
    returned the entire native cylinder has no compatible system.
    """
    if len(speeds) != 3 or noise < 0:
        raise ValueError("expected three signed-speed intervals and nonnegative noise")
    high = next((
        k for k, y in enumerate(readings)
        if y - noise > 5 and all(sign_over_interval(k, s, False) for s in speeds)
    ), None)
    low = next((
        k for k, y in enumerate(readings)
        if y + noise < -5 and all(sign_over_interval(k, s, True) for s in speeds)
    ), None)
    return high, low


def grid_proof(readings, noise, cells_per_hz):
    """Exact lower counts, using integer masks for whole cells in signed speed."""
    if cells_per_hz < 2 or cells_per_hz % 2 or noise < 0:
        raise ValueError("use a positive even number of cells per Hz and nonnegative noise")
    count = 7 * cells_per_hz

    def speed_cells(k, start):
        # Multiply the eroded interval condition by cells_per_hz. The
        # integer remainder is the left endpoint's displacement from the
        # periodic arc start. Add k to account for the full closed cell.
        return sum(
            1 << i for i in range(count)
            if (k * (i - count // 2) - start * cells_per_hz) % (20 * cells_per_hz)
            + k <= 8 * cells_per_hz
        )

    high = [speed_cells(k, 11) for k, y in enumerate(readings) if y - noise > 5]
    low = [speed_cells(k, 1) for k, y in enumerate(readings) if y + noise < -5]

    def by_first_cell(masks):
        return [[m for m in masks if m & (1 << i)] for i in range(count)]

    high_by_first = by_first_cell(high)
    low_by_first = by_first_cell(low)

    def third_cells(masks, second):
        result = 0
        for mask in masks:
            if mask & second:
                result |= mask
        return result

    positive = negative = both = 0
    for i in range(count):
        for j in range(i, count):
            third_high = third_cells(high_by_first[i], 1 << j)
            third_low = third_cells(low_by_first[i], 1 << j)
            multiplicity = 1 if i == j else 2
            positive += multiplicity * third_high.bit_count()
            negative += multiplicity * third_low.bit_count()
            both += multiplicity * (third_high & third_low).bit_count()
    return dict(
        cells_per_hz=cells_per_hz, high_samples=len(high), low_samples=len(low),
        ordered_speed_cells=count**3, beam_positive_forced_cells=positive,
        beam_negative_forced_cells=negative, excluded_speed_cells=both,
        signed_speed_volume_excluded_lower=str(Q(both, count**3)),
        native_rectangle_volume_excluded_lower=str(Q(positive + negative, 2 * count**3)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", nargs="?", type=Path, default=DEFAULT_RECORD)
    parser.add_argument("--cells-per-hz", type=int, default=200)
    parser.add_argument("--noise", type=Q, help="replace the record allowance for a sensitivity check")
    parser.add_argument("--speeds", type=Q, nargs=6, metavar=("L1", "U1", "L2", "U2", "L3", "U3"),
                        help="certify a single folded-speed box, endpoints in Hz")
    args = parser.parse_args()
    readings, given_noise = read_record(args.record)
    noise = given_noise if args.noise is None else args.noise
    if args.speeds is None:
        out = grid_proof(readings, noise, args.cells_per_hz)
    else:
        boxes = list(zip(args.speeds[::2], args.speeds[1::2]))
        high, low = witness(readings, noise, boxes)
        out = dict(positive_beam_witness=high, negative_beam_witness=low,
                   excluded=high is not None and low is not None)
    print(json.dumps(dict(noise=str(noise), **out), indent=2))


if __name__ == "__main__":
    main()
