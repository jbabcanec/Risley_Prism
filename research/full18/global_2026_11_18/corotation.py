"""Exact coupled-vector synchronous-rotor exclusion and ambiguity checks.

Run with --help. Inputs are on the ideal k/20 clock in native screen units.
"""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path


FULL18 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FULL18 / "certificate_engine"))
from interval import I, precision


def plus(a, b):
    return a[0] + b[0], a[1] + b[1]


def minus(a, b):
    return a[0] - b[0], a[1] - b[1]


def times(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def hankel_minor(points):
    """Enclose the complex order-three minor of five consecutive differences."""
    a, b, c, d, e = [minus(v, u) for u, v in zip(points, points[1:])]
    term_a = times(a, minus(times(c, e), times(d, d)))
    term_b = times(b, minus(times(b, e), times(c, d)))
    term_c = times(c, minus(times(b, d), times(c, c)))
    return plus(minus(term_a, term_b), term_c)


def exact_number(value):
    if isinstance(value, (float, bool)):
        raise ValueError("Use an integer or exact rational string.")
    return Fraction(value)


def exclude_resonance(observations, eta, stride):
    """Return one excluding minor if every noise-compatible trace fails the identity."""
    eta = exact_number(eta)
    if eta < 0 or not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("Expected a nonnegative allowance and a positive integer stride.")
    if len(observations) <= 5 * stride:
        raise ValueError("Six stride-spaced observations are required.")
    if any(len(row) != 2 for row in observations):
        raise ValueError("Each sample needs both screen coordinates.")
    intervals = [
        tuple(I(exact_number(v) - eta, exact_number(v) + eta) for v in row)
        for row in observations
    ]
    for k in range(len(intervals) - 5 * stride):
        minor = hankel_minor([intervals[k + j * stride] for j in range(6)])
        for axis, value in zip(("real", "imaginary"), minor):
            if value.lo > 0 or value.hi < 0:
                return {"start": k, "stride": stride, "component": axis,
                        "lower": str(value.lo), "upper": str(value.hi)}
    return None


def aligned_coefficients():
    """Enclose the meridional coefficients and traversals for this witness subfamily."""
    indices = [I("7/5"), I("3/2"), I("8/5")]
    slopes = [I("1/20"), I("1/16"), I("1/24")]
    q = I(0)
    offset_gain, constant, gap_gain = I(1), I(0), I(0)
    # The transverse offset has each native component in [-1,1].
    position = I(-2, 2)
    for j, (n, slope) in enumerate(zip(indices, slopes)):
        h = (n.square() - q.square()).sqrt()
        v = q / h
        k = q + slope * h
        normal_square = 1 + slope.square() - k.square()
        assert normal_square.lo > 0 and (h - slope * q).lo > 0
        z = (slope * k + normal_square.sqrt()) / (1 + slope.square())
        assert z.lo > 0
        q = k - slope * z
        w = q / z
        gain = (1 - slope * w) / (1 - slope * v)
        assert gain.lo > 0
        inside = (3 + slope * position) / (1 - slope * v)
        length = I(3, 13) if j < 2 else I(50, 200)
        assert inside.lo > 0 and (3 + length - inside).lo > 0
        position = gain * (position + 3 * v) + length * w
        offset_gain *= gain
        constant = gain * (constant + 3 * v)
        gap_gain *= gain
        if j < 2:
            gap_gain += w
    return offset_gain, constant, gap_gain, w


def aligned_family():
    offset_gain, constant, gap_gain, distance_gain = aligned_coefficients()
    assert distance_gain.lo > 0
    ratio = gap_gain / distance_gain
    assert ratio.lo > Fraction(4, 5) and ratio.hi < Fraction(6, 5)
    assert (constant + 8 * gap_gain + 100 * distance_gain).lo > 1
    assert offset_gain.hi < 1
    return {"gap_to_distance_ratio": [str(ratio.lo), str(ratio.hi)],
            "positive_fundamental": True, "nonzero_second_harmonic_if_offset_nonzero": True,
            "gap_endpoints": [3, 13], "distance_separation_lower": 8}


def replay():
    family = aligned_family()
    # An exact three-tone trace must never trigger an exclusion. Nontrivial
    # coefficients exercise all three characters in the theorem.
    lam = Fraction(3, 5), Fraction(4, 5)
    rotor = Fraction(1), Fraction(0)
    record = []
    for _ in range(45):
        record.append(plus(plus((2, -1), times((1, 2), rotor)),
                           times((-3, 2), times(rotor, rotor))))
        rotor = times(lam, rotor)
    assert exclude_resonance(record, 0, 4) is None
    file = FULL18 / "certificate_engine" / "spotcheck" / "synthetic_fullvector_record.json"
    fixture = json.loads(file.read_text(encoding="utf-8"))
    eta = "1/6000"
    assert Fraction(eta) > Fraction(fixture["box_validation_allowance"])
    assert [Fraction(v) for v in fixture["timestamps"]] == [Fraction(k, 20) for k in range(200)]
    # At stride 39 this also excludes differences that are multiples of 20/39 Hz.
    result = exclude_resonance(fixture["observations"], eta, 39)
    assert result is not None
    return {"ambiguity_family": family, "synthetic_fixture": file.name,
            "fixture_allowance": eta, "excluding_minor": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="JSON with observations and exact timestamps k/20")
    parser.add_argument("--eta", help="uniform component error, as an exact rational")
    parser.add_argument("--stride", default=1, type=int)
    args = parser.parse_args()
    with precision(100):
        if args.record is None:
            if args.eta is not None or args.stride != 1:
                parser.error("--eta and --stride apply to --record")
            result = replay()
        else:
            if args.eta is None:
                parser.error("--record requires --eta")
            data = json.loads(args.record.read_text(encoding="utf-8"))
            samples = data["observations"]
            if [exact_number(t) for t in data["timestamps"]] != [Fraction(k, 20) for k in range(len(samples))]:
                raise ValueError("This check requires the ideal k/20 clock.")
            witness = exclude_resonance(samples, args.eta, args.stride)
            result = {"axial_modular_resonance_excluded": witness is not None, "witness": witness}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
