#!/usr/bin/env python3
"""Exact rational scalar envelopes for the full18 weak-phase theorem.

This module imports no optical code, reads no archive, and performs no optical
forward evaluation or inverse decision. It evaluates inequalities from
paper/OUTSIDE_PHASE_ENVELOPES_2026_09_17.md. An uncertified envelope is not a
physical exclusion. All JSON decimal values are display approximations only.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import json
from math import factorial, isqrt
from pathlib import Path


N_LO = Q(13, 10)
N_HI = Q(181, 100)
GAPS = (Q(15), Q(15), Q(200))
ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / "paper" / "OUTSIDE_PHASE_ENVELOPES_2026_09_17.md"


def sqrt_bracket(value: Q, bits: int = 64) -> tuple[Q, Q]:
    """Exact dyadic bracket: lower**2 <= value <= upper**2."""
    value = Q(value)
    if value < 0:
        raise ValueError("A nonnegative square-root radicand is required")
    if not isinstance(bits, int) or not 4 <= bits <= 256:
        raise ValueError("root precision must be an integer from 4 through 256")
    scale = 1 << bits
    k = isqrt((value.numerator * scale * scale) // value.denominator)
    lower = Q(k, scale)
    upper = lower if lower * lower == value else Q(k + 1, scale)
    return lower, upper


def dyadic_up(value: Q, bits: int) -> Q:
    value = Q(value)
    scale = 1 << bits
    return Q(-((-value.numerator * scale) // value.denominator), scale)


def dyadic_down(value: Q, bits: int) -> Q:
    value = Q(value)
    scale = 1 << bits
    return Q((value.numerator * scale) // value.denominator, scale)


def atan_bracket(x: Q, terms: int = 12) -> tuple[Q, Q]:
    """Alternating-series enclosure on 0 <= x <= 1; no floating functions."""
    x = Q(x)
    if not 0 <= x <= 1 or terms < 1:
        raise ValueError("Require 0 <= x <= 1 and a positive term count")
    partial = sum(((-1) ** k * x ** (2 * k + 1) / (2 * k + 1)
                   for k in range(terms)), Q(0))
    other = partial + (-1) ** terms * x ** (2 * terms + 1) / (2 * terms + 1)
    return min(partial, other), max(partial, other)


@lru_cache(maxsize=1)
def pi_bracket() -> tuple[Q, Q]:
    """Machin's identity pi=16 atan(1/5)-4 atan(1/239)."""
    a_lo, a_hi = atan_bracket(Q(1, 5))
    b_lo, b_hi = atan_bracket(Q(1, 239))
    return 16 * a_lo - 4 * b_hi, 16 * a_hi - 4 * b_lo


def sine_upper_degrees(degrees: Q, bits: int = 64) -> Q:
    """Outward sine-amplitude bound for an angle cap between 0 and 25 degrees."""
    degrees = Q(degrees)
    if not 0 <= degrees <= 25:
        raise ValueError("Angle cap must lie between 0 and 25 degrees")
    r = degrees * pi_bracket()[1] / 180
    # Here r < 1/2. Sine is increasing, and its degree-nine alternating
    # Taylor partial sum ends in a positive term and is an upper bound.
    assert 0 <= r < Q(1, 2)
    upper = sum(((-1) ** k * r ** (2 * k + 1) / factorial(2 * k + 1)
                 for k in range(5)), Q(0))
    return dyadic_up(upper, bits)


def build_envelope(normal_bounds, beam_sine_bound, bits: int = 64) -> dict:
    """Bound arbitrary projected normals in three independent symmetric boxes.

    All glass indices, gap, workpiece distance and beam-position priors remain
    free. The unknown beam angles are bounded through |sin beta| <= X0.
    Normal bounds and X0 are outer bounds; they may conservatively enlarge the
    original angular prior. Original physical-coordinate priors are retained.
    """
    if not isinstance(bits, int) or not 4 <= bits <= 256:
        raise ValueError("root precision must be an integer from 4 through 256")
    supplied_s = tuple(Q(s) for s in normal_bounds)
    supplied_x = Q(beam_sine_bound)
    if len(supplied_s) != 3 or any(s < 0 or s > Q(1, 3) for s in supplied_s):
        raise ValueError("Require three normal bounds in [0,1/3]")
    if not 0 <= supplied_x <= Q(1, 2):
        raise ValueError("Require a beam sine bound in [0,1/2]")
    up = lambda value: dyadic_up(value, bits)
    s_caps = tuple(up(s) for s in supplied_s)
    x = up(supplied_x)
    result = {
        "status": "uncertified_envelope",
        "root_bits": bits,
        "normal_bounds": s_caps,
        "beam_sine_bound": x,
        "index_bounds": [N_LO, N_HI],
        "gap_upper_bounds": GAPS,
        "stages": [],
        "contract": "Scalar sufficient envelopes only; no optical evaluation or archive input.",
    }

    def refuse(stage, reason, **values):
        result.update({"refusal_stage": stage, "reason": reason, "refusal_values": values})
        return result

    z0, _ = sqrt_bracket(1 - x * x, bits)
    if z0 <= 0:
        return refuse(0, "Initial vertical lower bound did not remain positive", z0=z0)
    p = up(5 + 6 * x / z0)

    for i, (s, gap) in enumerate(zip(s_caps, GAPS), 1):
        c_lo, c_hi = sqrt_bracket(1 - s * s, bits)
        b_lo, _ = sqrt_bracket(N_LO * N_LO - x * x, bits)
        _, b_corner_hi = sqrt_bracket(N_HI * N_HI - x * x, bits)
        if c_lo <= 0 or b_lo <= 0 or N_LO * c_lo <= x:
            return refuse(i, "Monotone-corner sufficient condition did not close",
                          x=x, s=s, c_lo=c_lo, b_lo=b_lo)
        h = up(c_hi * x + s * b_corner_hi)
        if h >= 1:
            return refuse(i, "Entire normal/input box lacks a positive transmitted-root bound",
                          x=x, s=s, h_upper=h)
        chi, _ = sqrt_bracket(1 - h * h, bits)
        if chi <= 0:
            return refuse(i, "Root precision did not retain a positive transmitted lower bound",
                          h_upper=h)
        x_next = up(c_hi * h - s * chi)
        if not 0 <= x_next < 1:
            return refuse(i, "Outgoing horizontal upper bound did not lie in [0,1)",
                          x_next=x_next)
        z, _ = sqrt_bracket(1 - x_next * x_next, bits)
        if z <= 0:
            return refuse(i, "Root precision did not retain a positive forward lower bound",
                          x_next=x_next)

        m = up(s / c_lo)
        g = up(x / b_lo)
        den = dyadic_down(1 - m * g, bits)
        if den <= 0:
            return refuse(i, "Propagation denominator lower bound did not remain positive",
                          normal_slope=m, glass_slope=g, denominator=den)
        e = up((p + 3 * g) / den)
        q = up(x_next / z)
        p_next = up(e + q * (gap + m * e))

        gx = up(N_LO * N_LO / b_lo ** 3)
        mc = up(1 / c_lo ** 3)
        a = up(1 + s * x / b_lo)
        b = up(N_HI + s * x / c_lo)
        k = up(h / chi)
        ux = up((1 + s * k) * a)
        us = up((1 + s * k) * b + 1 + h * s / c_lo)
        vx = up((s + k) * a)
        vs = up((s + k) * b + h + s / c_lo)
        qx = up(ux / z + x_next * vx / z ** 2)
        qs = up(us / z + x_next * vs / z ** 2)
        wp = up(1 / den)
        wx = up((3 + e * m) * gx / den)
        ws = up(e * g * mc / den)
        ap = up((1 + q * m) * wp)
        ax = up((1 + q * m) * wx + (gap + m * e) * qx)
        ass = up((1 + q * m) * ws + (gap + m * e) * qs + q * e * mc)

        result["stages"].append({
            "prism": i, "X_in": x, "S": s, "C_lower": c_lo,
            "C_upper": c_hi, "B_lower": b_lo, "B_corner_upper": b_corner_hi,
            "H_upper": h, "chi_lower": chi, "X_out": x_next,
            "Z_lower": z, "normal_slope_upper": m, "glass_slope_upper": g,
            "denominator_lower": den, "position_in_upper": p,
            "exit_position_upper": e, "air_slope_upper": q,
            "position_out_upper": p_next, "glass_difference_x": gx,
            "normal_slope_difference_s": mc, "h_difference_x": a,
            "h_difference_s": b, "root_difference_h": k,
            "u_difference_x": ux, "u_difference_s": us,
            "v_difference_x": vx, "v_difference_s": vs,
            "q_difference_x": qx, "q_difference_s": qs,
            "position_difference_p": ap, "position_difference_x": ax,
            "position_difference_s": ass,
        })
        x, p = x_next, p_next

    constants = []
    for j in range(3):
        u = v = Q(0)
        for i, stage in enumerate(result["stages"]):
            d = int(i == j)
            v_next = up(stage["position_difference_p"] * v
                        + stage["position_difference_x"] * u
                        + stage["position_difference_s"] * d)
            u_next = up(stage["u_difference_x"] * u + stage["u_difference_s"] * d)
            u, v = u_next, v_next
        constants.append(v)
    result.update({"status": "certified_envelope", "normal_output_constants": constants})
    return result


def from_degrees(wedge_caps, beam_cap, bits: int = 64) -> dict:
    caps = tuple(Q(d) for d in wedge_caps)
    beam = Q(beam_cap)
    if len(caps) != 3 or any(d < 0 or d > 18 for d in caps):
        raise ValueError("Require three wedge caps in [0,18] degrees")
    if not 0 <= beam <= 25:
        raise ValueError("Require beam angle cap in [0,25] degrees")
    result = build_envelope([sine_upper_degrees(d, bits) for d in caps],
                            sine_upper_degrees(beam, bits), bits)
    result["wedge_caps_degrees"] = caps
    result["beam_cap_degrees"] = beam
    return result


def with_phase_thresholds(result: dict, eta=Q(1, 100000), phase_step=Q(3, 1000)) -> dict:
    eta, step = Q(eta), Q(phase_step)
    if eta < 0 or not 0 < step <= 18:
        raise ValueError("Require eta >= 0 and a phase step in (0,18] degrees")
    result = dict(result)
    result.update({"eta": eta, "phase_step_degrees": step,
                   "native_error_lower_bound": step / 2,
                   "observation_contract": "Ideal y=F(theta); for discrepancy epsilon use eta-epsilon."})
    if result["status"] == "certified_envelope":
        pi_hi = pi_bracket()[1]
        threshold = [dyadic_down(eta / (m * (pi_hi / 180) ** 2 * step), result["root_bits"])
                     for m in result["normal_output_constants"]]
        result["phase_wedge_thresholds_degrees"] = threshold
    return result


def encode(value):
    if isinstance(value, Q):
        return {"rational": str(value), "approx_display_only": float(value)}
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def scalar_controls() -> dict:
    """Synthetic scalar inequalities only: no scan data and no optical calls."""
    checks = 0

    def check(condition):
        nonlocal checks
        if not condition:
            raise AssertionError("Scalar envelope control failed")
        checks += 1

    for value in [Q(0), Q(1), Q(2), Q(69, 100), Q(1, 10**30), Q(17, 13)]:
        previous = None
        for bits in [8, 32, 64, 128]:
            lo, hi = sqrt_bracket(value, bits)
            check(0 <= lo <= hi and lo * lo <= value <= hi * hi)
            if previous is not None:
                check(previous[0] <= lo <= hi <= previous[1])
            previous = lo, hi
    for value in [Q(-17, 13), Q(0), Q(17, 13), Q(1, 10**30)]:
        check(dyadic_down(value, 32) <= value <= dyadic_up(value, 32))
    pi_lo, pi_hi = pi_bracket()
    check(Q(333, 106) < pi_lo < pi_hi < Q(355, 113))
    check(sine_upper_degrees(0) == 0)
    # sin(18 degrees)=(sqrt(5)-1)/4; independently enclosed algebraic value.
    root5_lo, root5_hi = sqrt_bracket(Q(5), 128)
    sin18 = sine_upper_degrees(18)
    check(sin18 > (root5_hi - 1) / 4)
    check(sin18 < (root5_lo - 1) / 4 + Q(1, 10**9))

    zero = build_envelope([Q(0)] * 3, Q(1, 4))
    check(zero["status"] == "certified_envelope")
    for stage in zero["stages"]:
        check(stage["X_in"] == stage["X_out"] == Q(1, 4))
        check(stage["H_upper"] == Q(1, 4) and stage["denominator_lower"] == 1)

    # Predetermined angle envelopes, unrelated to any archived specification.
    cases = [
        ([Q(2), Q(2), Q(2)], Q(5)),
        ([Q(1, 4), Q(4), Q(8)], Q(12)),
        ([Q(8), Q(4), Q(1, 4)], Q(12)),
        ([Q(0), Q(0), Q(18)], Q(25)),
        ([Q(18), Q(18), Q(18)], Q(25)),
    ]
    reports = []
    for caps, beam in cases:
        report = with_phase_thresholds(from_degrees(caps, beam))
        if report["status"] == "certified_envelope":
            check(len(report["stages"]) == len(report["normal_output_constants"]) == 3)
            for stage in report["stages"]:
                check(stage["H_upper"] < 1 and stage["Z_lower"] > 0
                      and stage["chi_lower"] > 0 and stage["denominator_lower"] > 0)
            for m, cap in zip(report["normal_output_constants"],
                              report["phase_wedge_thresholds_degrees"]):
                check(m * (pi_hi / 180) ** 2 * cap * Q(3, 1000) <= Q(1, 100000))
        else:
            check("normal_output_constants" not in report)
            check("phase_wedge_thresholds_degrees" not in report)
        reports.append(report)
    check(reports[0]["status"] == "certified_envelope")
    for report in reports[1:4]:
        check(report["status"] == "certified_envelope")
    check(reports[-1]["status"] == "uncertified_envelope")

    invalid = [lambda: sqrt_bracket(Q(-1)),
               lambda: sqrt_bracket(Q(1), 3),
               lambda: build_envelope([Q(1, 2)] * 3, Q(0)),
               lambda: build_envelope([Q(0)] * 2, Q(0)),
               lambda: from_degrees([Q(-1), Q(0), Q(0)], Q(0)),
               lambda: from_degrees([Q(0)] * 3, Q(26)),
               lambda: with_phase_thresholds(zero, eta=Q(-1)),
               lambda: with_phase_thresholds(zero, phase_step=Q(19))]
    for action in invalid:
        try:
            action()
        except ValueError:
            check(True)
        else:
            check(False)
    return {"passed": True, "exact_scalar_checks": checks,
            "optical_evaluations": 0, "archive_records_read": 0,
            "predetermined_envelopes": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--wedge-caps", nargs=3)
    parser.add_argument("--beam-cap")
    parser.add_argument("--eta", default="1/100000")
    parser.add_argument("--phase-step", default="3/1000")
    parser.add_argument("--root-bits", type=int, default=64)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.self_test:
        if args.wedge_caps or args.beam_cap:
            parser.error("Choose scalar controls or an explicit envelope")
        report = scalar_controls()
    else:
        if args.wedge_caps is None or args.beam_cap is None:
            parser.error("Provide --self-test or both --wedge-caps and --beam-cap")
        report = with_phase_thresholds(from_degrees(args.wedge_caps, args.beam_cap, args.root_bits),
                                       Q(args.eta), Q(args.phase_step))
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["source_sha256"] = source_hash
    report["source_hashes"] = {Path(__file__).relative_to(ROOT).as_posix(): source_hash}
    if PROOF.exists():
        proof_hash = hashlib.sha256(PROOF.read_bytes()).hexdigest()
        report["proof_sha256"] = proof_hash
        report["source_hashes"][PROOF.relative_to(ROOT).as_posix()] = proof_hash
    payload = json.dumps(encode(report), indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        print(json.dumps({"output": str(output.resolve()),
                          "passed": report.get("passed"),
                          "status": report.get("status"),
                          "exact_scalar_checks": report.get("exact_scalar_checks")}, sort_keys=True))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
