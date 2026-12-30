"""Exclude distant shared geometry for every optical point in the saved box.

This is a new deduction from the saved full-box certificate and the exact
affine geometry identity. No new optical evaluations or search are performed.
The noise remains exactly 1/100000000, and all original geometry prior values
are considered. Rational arithmetic proves the four-dimensional enclosure.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

from boundary_certificate import SOURCE, HERE, ETA, SCALE, dyadic, rat, derive as replay_source


def solve_exact(A, b):
    """Gauss-Jordan over exact Fractions; all identities checked afterward."""
    original_A, original_b = [row[:] for row in A], b[:]
    n = len(b)
    aug = [row[:]+[value] for row, value in zip(A,b)]
    for j in range(n):
        pivot = next(i for i in range(j,n) if aug[i][j] != 0)
        aug[j], aug[pivot] = aug[pivot], aug[j]
        divisor = aug[j][j]
        aug[j] = [x/divisor for x in aug[j]]
        for i in range(n):
            if i != j:
                factor = aug[i][j]
                aug[i] = [x-factor*y for x,y in zip(aug[i],aug[j])]
    result = [row[-1] for row in aug]
    assert all(sum(original_A[i][j]*result[j] for j in range(n)) == original_b[i] for i in range(n))
    return result


def derive():
    source_replay = replay_source()
    certificate_path = SOURCE/"passed_certificate.json"
    data = json.loads(certificate_path.read_text())
    names = data["coordinate_order"]
    assert names[14:] == ["b_x","b_y","g","d"]
    K = [[dyadic(v) for v in row] for row in data["derivative_majorant"]]
    Kgg = [row[14:] for row in K[14:]]
    w = [dyadic(v) for v in data["weights"][14:]]
    q = dyadic(data["q_upper"])
    s = [dyadic(v) for v in data["selfmap_rows"][14:]]
    assert all(sum(Kgg[i][j]*w[j] for j in range(4)) <= q*w[i] for i in range(4))
    assert q < 1 and all(v > 0 for v in w)
    A = [[Q(i == j)-Kgg[i][j] for j in range(4)] for i in range(4)]
    v = solve_exact(A,s)
    assert all(0 <= value < 1 for value in v)
    assert all(s[i]+sum(Kgg[i][j]*v[j] for j in range(4)) == v[i] for i in range(4))
    final_e = [dyadic(x) for x in data["normalized_fixed_point_error"]]
    prior_native = [[-5,5],[-5,5],[2,15],[50,200]]
    center_geometry = [Q(1),Q(2),Q(3),Q(100)]
    normalized_prior = [[(Q(low)-c)/SCALE,(Q(high)-c)/SCALE]
                        for (low,high),c in zip(prior_native,center_geometry)]
    return {
        "schema": "exact-affine-geometry-cylinder-exclusion-v1",
        "passed": True,
        "source_certificate": source_replay["source_certificate"],
        "source_certificate_sha256": source_replay["source_certificate_sha256"],
        "source_input_hashes_replayed": source_replay["source_input_hashes_replayed"],
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "boundary_replay_code_sha256": hashlib.sha256((HERE/"boundary_certificate.py").read_bytes()).hexdigest(),
        "noise_allowance_exact": rat(ETA),
        "native_scale_exact": rat(SCALE),
        "optical_domain": "The same 14 optical coordinate intervals theta0_i+[-1/1000,1/1000], including speeds, wedges, phases, indices, and beam angles.",
        "geometry_domain": "The entire original prior bx,by in[-5,5], g in[2,15], d in[50,200].",
        "normalized_original_geometry_prior": [[rat(a),rat(b)] for a,b in normalized_prior],
        "coordinate_order_geometry": names[14:],
        "affine_identity": "Phi_g(x_o,x_g)=Phi_g(x_o,0)+D_g Phi_g(x_o)*x_g, valid as an algebraic optical extension wherever the local optical guards hold.",
        "geometry_derivative_majorant_exact": [[rat(x) for x in row] for row in Kgg],
        "center_geometry_image_upper_exact": [rat(x) for x in s],
        "positive_contraction_weights_exact": [rat(x) for x in w],
        "inherited_contraction_upper_exact": rat(q),
        "normalized_geometry_enclosure_exact": [rat(x) for x in v],
        "normalized_geometry_enclosure_decimal_information_only": [float(x) for x in v],
        "native_geometry_enclosure_exact": [rat(x*SCALE) for x in v],
        "all_geometry_enclosure_components_strictly_below_one": True,
        "consequence": "Every eta-compatible physical system with optics in the saved local optical box and geometry anywhere in the original prior lies in the original full18 local box. Thus the entire distant-geometry part of this cylinder is excluded.",
        "stronger_original_uncertainty_then_applies": True,
        "final_native_uncertainty_exact": [rat(x*SCALE) for x in final_e],
        "new_optical_evaluations": 0,
        "new_recovery_trials": 0,
        "global_exclusion": False,
        "unresolved_exterior": "Systems with at least one optical coordinate outside the original 14-coordinate local optical box are not excluded by this certificate.",
        "proof_obligations_inherited": "The whole-box derivative majorant and self-map bound are inherited from the replayed October 12 validated optical certificate. Affine geometry follows from the exact coupled 2x2 position transfer; nonphysical extension points are not claimed physical."
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"cylinder_certificate.json")
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    result=derive()
    if args.verify:
        assert json.loads(args.verify.read_text()) == result
        print("PASS: exact replay of full original geometry cylinder exclusion.")
    else:
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        print("Saved",args.output)
    print("Normalized geometry bounds:",result["normalized_geometry_enclosure_decimal_information_only"])
    print("All <1; original eta retained; exterior optical branches remain unresolved.")


if __name__=="__main__":
    main()
