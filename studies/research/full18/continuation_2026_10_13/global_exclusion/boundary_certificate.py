"""Exact rational shell/data separation from the existing fixed-box proof.

No optical evaluation, new candidate, altered domain, or new input allowance.
All binary64 certificate entries are interpreted as exact dyadics. The optical
derivative enclosures retain their separate validated-numerics obligation.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]/"continuation_2026_10_12"/"curvature_certificate"
ETA = Q(1, 100000000)
SCALE = Q(1, 1000)


def dyadic(value):
    return Q.from_float(float(value))


def rat(value):
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def floor_decimal(value, digits=20):
    """Finite decimal rounded downward using integer arithmetic only."""
    scale = 10**digits
    integer = (value.numerator*scale)//value.denominator
    sign = "-" if integer < 0 else ""
    integer = abs(integer)
    return f"{sign}{integer//scale}.{integer%scale:0{digits}d}"


def derive():
    certificate_path = SOURCE/"passed_certificate.json"
    data = json.loads(certificate_path.read_text())
    assert data["passes"] is True
    assert data["eta_exact"] == "1/100000000"
    assert data["scale_exact"] == "1/1000"
    assert data["contraction_weights_change_domain"] is False
    assert data["radial_order"] == 3
    for name, expected in data["input_sha256"].items():
        assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() == expected, name
    C = np.load(SOURCE/data["projection_file"])[data["projection_key"]]
    assert C.shape == (18, 400) and np.isfinite(C).all()
    L = [sum(abs(dyadic(c)) for c in row) for row in C]
    K = [[dyadic(v) for v in row] for row in data["derivative_majorant"]]
    w = [dyadic(v) for v in data["weights"]]
    q = dyadic(data["q_upper"])
    noise = [dyadic(v) for v in data["noise"]]
    e = [dyadic(v) for v in data["normalized_fixed_point_error"]]
    native = [dyadic(v) for v in data["native_fixed_point_error"]]
    assert len(K) == len(e) == len(w) == 18 and all(v > 0 for v in w)
    assert all(v > 0 for v in e) and 0 <= q < 1
    parts = ["noise", "Z", "quadratic_image", "cubic_image", "quartic_image", "tail_image"]
    for a in range(18):
        assert len(K[a]) == 18 and all(v >= 0 for v in K[a])
        assert sum(K[a][j]*w[j] for j in range(18)) <= q*w[a]
        assert ETA*L[a] <= noise[a]
        assert noise[a]+sum(K[a][j]*e[j] for j in range(18)) <= e[a]
        assert e[a]*SCALE <= native[a]
        image = dyadic(data["selfmap_rows"][a])
        assert sum(dyadic(data[k][a]) for k in parts) <= image <= 1

    emax = max(e)
    assert emax < Q(1, 2)
    boundary_lower = ETA/emax
    half_box_shell_lower = ETA/(2*emax)
    assert boundary_lower > ETA and half_box_shell_lower > ETA
    face_rows = []
    for name, radius in zip(data["coordinate_order"], e):
        lower = ETA/radius
        face_rows.append({"coordinate": name,
                          "normalized_uncertainty_upper_exact": rat(radius),
                          "native_uncertainty_upper_exact": rat(SCALE*radius),
                          "either_original_face_residual_lower_exact": rat(lower),
                          "either_original_face_residual_lower_decimal_down": floor_decimal(lower)})
    return {
        "schema": "exact-local-shell-data-separation-v1",
        "passed": True,
        "source_certificate": str(certificate_path.relative_to(HERE.parents[2])).replace("\\", "/"),
        "source_certificate_sha256": hashlib.sha256(certificate_path.read_bytes()).hexdigest(),
        "source_input_hashes_replayed": data["input_sha256"],
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": "coupled full-vector Snell, original ideal k/20 clock",
        "nominal_record": "y0=F(theta0) from the unchanged October 12 witness",
        "proof_domain": "theta0+(1/1000)*[-1,1]^18; unchanged",
        "noise_allowance_exact": rat(ETA),
        "native_scale_exact": rat(SCALE),
        "new_optical_evaluations": 0,
        "new_recovery_trials": 0,
        "q_exact": rat(q),
        "maximum_normalized_uncertainty_upper_exact": rat(emax),
        "theorem": "For every x in the original unit cube, ||f(x)-f(0)||_inf >= eta*max_i(|x_i|/e_i).",
        "boundary": {"normalized_domain": "||x||_inf=1",
                     "residual_lower_exact": rat(boundary_lower),
                     "residual_lower_decimal_down": floor_decimal(boundary_lower),
                     "ratio_to_eta_exact": rat(boundary_lower/ETA),
                     "strict_margin_above_eta_exact": rat(boundary_lower-ETA),
                     "excluded_at_original_eta": True},
        "closed_half_box_shell": {"normalized_domain": "1/2 <= ||x||_inf <= 1",
                                  "residual_lower_exact": rat(half_box_shell_lower),
                                  "residual_lower_decimal_down": floor_decimal(half_box_shell_lower),
                                  "strict_margin_above_eta_exact": rat(half_box_shell_lower-ETA),
                                  "excluded_at_original_eta": True,
                                  "note": "Derived shell exclusion inside the already certified domain; no smaller domain is substituted for its proof."},
        "closed_anisotropic_shell": {"normalized_domain": "x in [-1,1]^18 and some |x_i| >= 2e_i",
                                     "residual_lower_exact": rat(2*ETA),
                                     "strict_margin_above_eta_exact": rat(ETA),
                                     "excluded_at_original_eta": True},
        "per_coordinate": face_rows,
        "connected_component_consequence": "Every connected subset of the eta-compatible set that meets this box is contained in its interior; no compatible path can cross its boundary.",
        "global_exclusion": False,
        "limits": "The complement of the original box remains unaudited by this result. Disconnected distant compatible components are not excluded. The optical derivative bounds are inherited from the saved interval certificate, not re-proved by this rational replay."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"boundary_certificate.json")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = derive()
    if args.verify:
        assert json.loads(args.verify.read_text()) == result
        print("PASS: exact certificate replay and all derived shell/boundary exclusions.")
    else:
        args.output.write_text(json.dumps(result, indent=2)+"\n")
        print("Saved", args.output)
    print("Boundary residual >=", result["boundary"]["residual_lower_decimal_down"])
    print("Half-box shell residual >=", result["closed_half_box_shell"]["residual_lower_decimal_down"])
    print("Original allowance:", result["noise_allowance_exact"])
    print("No global exterior exclusion is claimed.")


if __name__ == "__main__":
    main()
