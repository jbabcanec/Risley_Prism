"""Record-specific necessary global cuts, without optical-domain subdivision.

The nominal record is the exact October 12 witness, enclosed by its saved
interval forward evaluation. Observation error remains exactly 1/100000000.
All saved endpoint arithmetic and the final inequalities use Fraction. The
only fresh transcendental bound is mpmath.iv's enclosure of tan(pi/10).

This does not certify complete exterior exclusion. It instantiates the
last-stage theorem in theory/data_dependent_critical_margin.md and records
two exact consequences of this particular record's range and magnitude.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import mpmath as mp
import numpy as np


HERE = Path(__file__).resolve().parent
FULL18 = HERE.parents[1]
LOCAL = FULL18 / "continuation_2026_10_12" / "curvature_certificate"
ETA = Fraction(1, 100_000_000)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mpf_fraction(raw: tuple[int, int, int, int]) -> Fraction:
    """Convert a finite mpmath internal binary endpoint to its exact value."""
    sign, mantissa, exponent, bit_count = raw
    if bit_count < 0:
        raise ValueError("nonfinite interval endpoint")
    answer = Fraction(mantissa)
    answer = answer * (2 ** exponent) if exponent >= 0 else answer / (2 ** -exponent)
    return -answer if sign else answer


def rational_record() -> tuple[list[list[Fraction]], list[list[Fraction]], dict]:
    path = LOCAL / "interval_optics_enclosures.npz"
    certificate = json.loads((LOCAL / "passed_certificate.json").read_text())
    digest = sha256(path)
    assert digest == certificate["input_sha256"][path.name]
    assert certificate["eta_exact"] == str(ETA)
    with np.load(path, allow_pickle=False) as saved:
        lo = saved["center_value_lo"].reshape(200, 2)
        hi = saved["center_value_hi"].reshape(200, 2)
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        assert np.all(lo <= hi)
        lower = [[Fraction(float(value)) for value in row] for row in lo]
        upper = [[Fraction(float(value)) for value in row] for row in hi]
    return lower, upper, {path.name: digest}


def evaluate() -> dict:
    lower, upper, hashes = rational_record()
    # Exact rational screen envelopes include the original, unchanged eta.
    amplitude = [
        [max(abs(lower[k][axis]), abs(upper[k][axis])) + ETA for axis in range(2)]
        for k in range(200)
    ]
    mp.iv.dps = 90
    tangent = mp.iv.tan(mp.iv.pi / 10)
    tangent_lo = mpf_fraction(tangent._mpi_[0])
    tangent_hi = mpf_fraction(tangent._mpi_[1])
    assert 0 < tangent_lo <= tangent_hi < Fraction(13, 40)
    radial_upper_sq = [tangent_hi ** 2 * sum(a * a for a in row) for row in amplitude]
    maximum_sq = max(radial_upper_sq)
    worst_sample = radial_upper_sq.index(maximum_sq)

    # Find the largest micro-unit rational mu passing the exact strict test.
    # This is a scalar twenty-step search, not a parameter-space search.
    denominator = 1_000_000

    def passes(numerator: int) -> bool:
        c = Fraction(50) - 53 * Fraction(numerator, denominator)
        return c > 0 and c * c > maximum_sq

    first, stop = 0, (50 * denominator) // 53 + 1
    assert passes(first) and not passes(stop)
    while stop - first > 1:
        middle = (first + stop) // 2
        if passes(middle):
            first = middle
        else:
            stop = middle
    mu = Fraction(first, denominator)
    c_mu = 50 - 53 * mu
    sample_slack = [c_mu * c_mu - a for a in radial_upper_sq]
    assert c_mu > 0 and all(a > 0 for a in sample_slack)
    assert not passes(first + 1)
    # sqrt(1.3^2-1)>4/5 and tan(18 degrees)<13/40 give
    # det(source transport 3) > mu * (4/5)/(4/5+13/40).
    assert Fraction(13, 10) ** 2 - 1 > Fraction(4, 5) ** 2
    determinant_lower = mu * Fraction(32, 45)

    channel_cuts = []
    for axis in range(2):
        k_high = max(range(200), key=lambda k: lower[k][axis])
        k_low = min(range(200), key=lambda k: upper[k][axis])
        width_lower = lower[k_high][axis] - upper[k_low][axis]
        residual_lower = width_lower / 2
        assert residual_lower > ETA
        channel_cuts.append({
            "channel": "xy"[axis],
            "high_sample": k_high,
            "low_sample": k_low,
            "record_range_lower_exact": str(width_lower),
            "constant_record_minimax_residual_lower_exact": str(residual_lower),
            "constant_record_minimax_residual_lower_display": float(residual_lower),
            "exceeds_eta": True,
        })

    record_maximum = max(
        max(abs(lower[k][axis]), abs(upper[k][axis]))
        for k in range(200) for axis in range(2)
    )
    assert record_maximum < 17000
    for name in ("data_dependent_critical_margin.md", "full_prior_spectral_cover.md"):
        hashes["theory/" + name] = sha256(FULL18 / "theory" / name)
    hashes["data_structural_certificate.py"] = sha256(Path(__file__))
    return {
        "scope": "Original full physical prior; necessary global cuts only",
        "record": "Exact October 12 nominal witness y0=F(theta0), 200 times k/20",
        "eta_exact": str(ETA),
        "input_sha256": hashes,
        "arithmetic_contract": (
            "Saved nominal-record interval endpoints are exact dyadics. "
            "mpmath.iv at 90 decimal digits encloses tan(pi/10). "
            "All polynomial inequalities thereafter use exact Fraction arithmetic. "
            "This replay relies on the already certified optical enclosures and "
            "the cited mathematical theorems; it is not a formal proof of mpmath."
        ),
        "last_prism_global_guard": {
            "statement": "Every compatible original-prior system has R3(k)/Z3(k)>mu for every k",
            "mu_exact": str(mu),
            "mu_display": float(mu),
            "grid_step_exact": "1/1000000",
            "grid_maximal_for_this_disk_bound": True,
            "tan18_lower_exact": str(tangent_lo),
            "tan18_upper_exact": str(tangent_hi),
            "worst_sample": worst_sample,
            "C_mu_exact": str(c_mu),
            "minimum_polynomial_slack_exact": str(min(sample_slack)),
            "minimum_polynomial_slack_display": float(min(sample_slack)),
            "samples_verified": len(sample_slack),
            "source_transport_determinant_lower_exact": str(determinant_lower),
            "source_transport_determinant_lower_display": float(determinant_lower),
            "excluded_set": "Any original-prior system with R3(k)<=mu*Z3(k) at at least one sample",
            "proof": (
                "Weak traversal gives 0<=B<=3+d and d-u.F=(R/Z)B. "
                "If R/Z<=mu, d>=50 implies u.F>=50-53mu>0. "
                "But u.F<=tan(18deg)*sqrt((|y0_x|+eta)^2+(|y0_y|+eta)^2), "
                "strictly below 50-53mu by the 200 exact squared inequalities."
            ),
        },
        "constant_record_exclusion": {
            "excluded_native_strata": "For each prism i, a_i=0 OR N_i=0 (eight possibly overlapping strata)",
            "proof": "Every instantaneous wedge vector is then time-independent, so the complete sampled trace is constant. Two record entries differing by D force any constant trace to have residual at least D/2.",
            "channel_certificates": channel_cuts,
        },
        "absolute_tail_spectral_vacuity": {
            "nominal_record_max_abs_upper_exact": str(record_maximum),
            "nominal_record_max_abs_upper_display": float(record_maximum),
            "formal_wedge_orders": [1, 2, 3, 4],
            "imported_lower_bound_on_each_valid_full_prior_absolute_tail": 17000,
            "statement": "A normalized-annihilator test using only a single whole-prior absolute Taylor tail retains every frequency triple for this record.",
            "proof": "Its coefficient l1 norm is one, hence every score is <=||y0||inf<17000<tau_m<=eta+tau_m. This says nothing about sharper data-conditioned or directly filtered tails.",
            "source_theorem": "theory/full_prior_spectral_cover.md, section 4",
        },
        "all_reported_cuts_verified": True,
        "complete_exterior_exclusion": False,
        "unresolved": "Other physical exterior branches, including upstream critical possibilities and distinct nonconstant records inside the original noise tube",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "data_structural_certificate.json")
    args = parser.parse_args()
    result = evaluate()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "last_prism_ratio_lower": result["last_prism_global_guard"]["mu_exact"],
        "source_transport_determinant_lower": result["last_prism_global_guard"]["source_transport_determinant_lower_display"],
        "constant_record_residual_lower": result["constant_record_exclusion"]["channel_certificates"][0]["constant_record_minimax_residual_lower_display"],
        "full_prior_absolute_tail_orders_1_to_4_vacuous": True,
        "all_reported_cuts_verified": True,
        "complete_exterior_exclusion": False,
    }, indent=2))


if __name__ == "__main__":
    main()
