"""Find and verify distant full18 explanations from a timed workpiece record."""

import argparse
import json
from fractions import Fraction as Q
from pathlib import Path

from corotation import I, aligned_coefficients, exact_number, plus, precision, times
from interval import tan_pi_fraction


def rotor(half_tangent):
    t = half_tangent
    return I((1-t*t)/(1+t*t)), I(2*t/(1+t*t))


def scale(value, pair):
    return value*pair[0], value*pair[1]


def verify_proposal(pairs, epsilon, proposal):
    """Prove compatibility of the entire length segment, using rational enclosures."""
    epsilon = exact_number(epsilon)
    if epsilon < 0 or len(pairs) != 200 or any(len(row) != 2 for row in pairs):
        raise ValueError("Expected 200 planar samples and a nonnegative hard error.")
    v, p, bx, by, d8 = (exact_number(proposal[key])
                         for key in ("speed_chart", "phase_chart", "b_x", "b_y", "d_at_gap_8"))
    undecided = {"status": "undecided"}
    with precision(200):
        if abs(v) > tan_pi_fraction(7, 40).lo or abs(p) > tan_pi_fraction(1, 20).lo:
            return undecided
        if max(abs(bx), abs(by)) > 1 or not 50 <= d8 <= 200:
            return undecided
        offset, constant, gap, distance = aligned_coefficients()
        ratio = gap / distance
        if ratio.lo <= Q(4, 5):
            return undecided
        d3, d13 = I(d8) + 5*ratio, I(d8) - 5*ratio
        if d3.hi > 200 or d13.lo < 50:
            return undecided
        radial = constant + 8*gap + I(d8)*distance
        base = scale((offset+1)/2, (I(bx), I(by)))
        second = scale((offset-1)/2, (I(bx), I(-by)))
        step, direction = rotor(v), rotor(p)
        maximum = Q(0)
        for row in pairs:
            y = plus(plus(base, scale(radial, direction)), times(second, times(direction, direction)))
            for measured, predicted in zip(row, y):
                observed = exact_number(measured)
                bound = max(abs(observed-predicted.lo), abs(observed-predicted.hi))
                if bound > epsilon:
                    return undecided
                maximum = max(maximum, bound)
            direction = times(direction, step)
    return {"status": "global_no_0.001", "physical_existence": "verified",
            "proposal": {key: str(exact_number(proposal[key])) for key in
                         ("speed_chart", "phase_chart", "b_x", "b_y", "d_at_gap_8")},
            "eps": str(epsilon), "checked_components": 400,
            "maximum_component_residual_upper": str(maximum),
            "same_witness_record_perturbation_radius": str(epsilon-maximum),
            "endpoint_distance_enclosures": {"gap_3": [str(d3.lo), str(d3.hi)],
                                             "gap_13": [str(d13.lo), str(d13.hi)]},
            "gap_minimax_error_lower": "5", "distance_minimax_error_strictly_exceeds": "4"}


def find_proposal(pairs):
    """Estimate the spin and common phase from complex screen coordinates."""
    import numpy as np
    from scipy.optimize import least_squares

    with precision(100):
        offset, constant, gap, distance = [float((i.lo+i.hi)/2) for i in aligned_coefficients()]
    y = np.array([complex(float(x), float(z)) for x, z in pairs])
    if not np.all(np.isfinite(y)):
        return None
    k = np.arange(len(y))
    spectrum = np.fft.fft(y-y.mean(), n=4096)
    angles = 2*np.pi*np.fft.fftfreq(len(spectrum))
    allowed = np.abs(angles) <= 2*np.pi*3.5/20
    omega = angles[np.argmax(np.where(allowed, np.abs(spectrum), -1))]
    if omega == 0:
        return None
    unit = np.exp(1j*omega*k)
    dc, first = np.linalg.lstsq(np.column_stack([np.ones(len(y)), unit]), y, rcond=None)[0]
    beam = 2*dc/(offset+1)
    phase = np.angle(first)
    d8 = (abs(first)-constant-8*gap)/distance

    def residual(x):
        angle, phase, bx, by, d8 = x
        z = np.exp(1j*(angle*k+phase))
        b = complex(bx, by)
        predicted = ((offset+1)*b/2 + (constant+8*gap+d8*distance)*z
                     + (offset-1)*b.conjugate()*z*z/2)
        delta = predicted-y
        return np.concatenate([delta.real, delta.imag])

    # These exploratory guardrails allow boundary-rounding proposals. Only
    # the subsequent interval check enforces physical and observation bounds.
    limits = np.array([1.11, 0.33, 1.02, 1.02, 201.0])
    lower = -limits.copy()
    lower[-1] = 49
    initial = np.clip([omega, phase, beam.real, beam.imag, d8], lower, limits)
    fit = least_squares(residual, initial, bounds=(lower, limits), x_scale="jac",
                        ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=100)
    angle, phase, bx, by, d8 = fit.x
    values = (np.tan(angle/2), np.tan(phase/2), np.clip(bx, -1, 1), np.clip(by, -1, 1), d8)
    names = ("speed_chart", "phase_chart", "b_x", "b_y", "d_at_gap_8")
    return {key: str(Q.from_float(float(value))) for key, value in zip(names, values)}


def decide_ambiguity(pairs, epsilon):
    """An accepted output proves a global negative answer for this input record."""
    if len(pairs) != 200 or any(len(row) != 2 for row in pairs) or exact_number(epsilon) < 0:
        raise ValueError("Expected 200 planar samples and a nonnegative hard error.")
    try:
        proposal = find_proposal(pairs)
    except (ValueError, ArithmeticError, RuntimeError):
        proposal = None
    if proposal is None:
        return {"status": "undecided"}
    return verify_proposal(pairs, epsilon, proposal)


def main():
    from screen_record import read_scan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--epsilon", type=Q, help="override the declared component error")
    parser.add_argument("--witness", type=Path, help="verify JSON output from an earlier accepted run")
    args = parser.parse_args()
    pairs, epsilon = read_scan(args.record, args.epsilon)
    if args.witness is None:
        result = decide_ambiguity(pairs, epsilon)
    else:
        witness = json.loads(args.witness.read_text(encoding="utf-8-sig"))
        result = verify_proposal(pairs, epsilon, witness["proposal"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
