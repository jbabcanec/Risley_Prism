"""Exact budgets for the two-window full-record three-prism theorem.

Reuses the convolution window of A, with a two-centre pairwise phase
argument and R's global rotor matching. No optical records are generated.
The analytic arguments are in W_two_window_record.md; not a Lean proof.
"""
from fractions import Fraction as Q
from pathlib import Path
import json
import sympy as sp


def ceilq(x):
    return -((-x.numerator)//x.denominator)


def even_power_exponent(x):
    p = 2
    while (1 << p)*x.denominator < x.numerator:
        p += 2
    return p


def symbolic_checks():
    n = sp.Symbol("n", integer=True, positive=True)
    j = sp.Symbol("j", integer=True, nonnegative=True)
    variance = sp.summation((j-(n-1)/2)**2, (j, 0, n-1))/n
    assert sp.factor(variance-(n*n-1)/12) == 0
    # Cauchy majorants follow from S's arbitrary sine-tilt perturbations.
    assert Q(400)/Q(31, 1900) < 25000
    assert 2*25000 == 50000
    assert Q(31, 100)*50000 == 15500
    assert 6*Q(22, 7) < 19  # Phase drift over the two windows.
    assert 3*15500*19 < 10**6
    # Coarse frequency confinement removes wrap ambiguity between centres.
    assert Q(3, 100) < Q(1, 16)
    # R's integer relation and inherited candidate-separation arithmetic.
    q = sp.Symbol("q", integer=True, positive=True)
    assert sp.expand(6*q**3*Q(1, 24)/q**3+36*q**3*Q(1, 256)/q**3) == Q(25, 64)
    assert Q(25, 64) < 1 and Q(1, 24) > Q(4, 256)
    return {"uniform_box_variance": str(variance), "checks": "exact"}


def build_budget(shape_epsilon=Q(1, 10**45), native_target=Q(1, 1000), a0=Q(1, 10)):
    M, CA, C = 800, 50000, 1000001
    aT = a0/4
    ac = aT/(4*CA)
    s0, mu0 = ac/4, ac/16
    tail = Q(169444800)*Q(20, 21)**3
    for q in range(2, 100000):
        L, B = (2*q+1)**3, (2*q+1)**2
        alpha = min(Q(1, 1000), native_target/720, shape_epsilon/(8*C*B))
        p = even_power_exponent(6*L*M/(s0*alpha))
        if (tail <= s0*alpha/12 and tail <= shape_epsilon/(16*B)
                and 100*p*alpha <= 1):
            break
        tail *= Q(20, 21)
    else:
        raise RuntimeError("Budget search exhausted: no theorem claimed")
    relation_order = 64*q**3
    delta = Q(1, 10000*relation_order**3)
    r = delta/(256*q**3)
    n = ceilq(20/r)
    D = p*(n-1)
    K = 2*D+1
    eta = s0*alpha/9
    leak = Q(2*L*M, 2**p)
    e = 3*eta+2*tail+leak
    assert n >= 2 and p >= 2 and p % 2 == 0 and D % 2 == 0
    assert Q(10)/(n*r) <= Q(1, 2)
    assert leak <= s0*alpha/3
    assert e <= s0*alpha
    assert e <= min(mu0/4, s0/32)
    assert 100*p*alpha <= 1
    assert K >= 40/delta
    assert 6*q <= relation_order and 1+9*q*q <= relation_order
    assert 6*q*q*r < delta and (3*q+1)*r < delta
    # The bound B >= sqrt(L) avoids any irrational budget arithmetic.
    assert B*B >= L
    phase_radians_upper = 2*Q(22, 7)*alpha
    phase_degrees_upper = 360*alpha
    speed_upper = 20*alpha/D
    torus_upper = 2*tail+2*B*(3*eta+10**6*alpha+2*tail)
    assert torus_upper < shape_epsilon
    assert phase_degrees_upper <= native_target/2
    assert speed_upper < native_target/2
    # Rounded native output still meets .001, using V's proved shape bound.
    assert Q(573, 10**6)+Q(1, 2500) < Q(1, 1000)
    assert native_target/2+Q(1, 2500) < Q(1, 1000)
    excluded_fraction = 33*delta*relation_order**3
    assert excluded_fraction == Q(33, 10000)
    # A simple rational upper bound is saved rather than a multi-thousand-
    # digit tail denominator. The exact tail was used in all checks above.
    tail_upper = s0*alpha/12
    torus_short_upper = 2*tail_upper+2*B*(3*eta+10**6*alpha+2*tail_upper)
    assert torus_upper <= torus_short_upper < shape_epsilon
    # Rectangular-window leakage at the SAME r and e target would need this
    # sufficient K from R13. This is a proof-budget comparison, not a lower
    # bound on any algorithm or a runtime benchmark.
    rectangular_K = ceilq(120*L*M/(r*s0*alpha))
    reduction = Q(rectangular_K, K)
    return {"q": q, "retained_line_count": L, "p": p, "box_length_n": n,
            "centre_separation_D": D, "sample_count_K": K,
            "sample_rate_Hz": 20, "record_last_timestamp_seconds": str(Q(K-1, 20)),
            "truth_wedge_sine_floor": str(a0), "truth_relation_order_Q": relation_order,
            "truth_minimum_alias_separation_Hz": str(delta),
            "pairwise_line_match_radius_Hz": str(r),
            "per_axis_observation_and_fit_allowance": str(eta),
            "phase_ratio_alpha": str(alpha), "candidate_wedge_floor_ac": str(ac),
            "minimum_matched_generator_s0": str(s0),
            "tail_formula": f"169444800*(20/21)^{q+1}",
            "verified_tail_upper": str(tail_upper),
            "verified_torus_discrepancy_upper": str(torus_short_upper),
            "shape_input_allowance": str(shape_epsilon),
            "phase_radian_error_upper": str(phase_radians_upper),
            "phase_degree_error_upper": str(phase_degrees_upper),
            "speed_error_Hz_upper": str(speed_upper),
            "excluded_speed_volume_fraction_upper": str(excluded_fraction),
            "rectangular_sufficient_K_same_target": rectangular_K,
            "display_only": {"eta": float(eta), "K": float(K),
                "years": float(Q(K-1, 20*36525*864)),
                "delta_Hz": float(delta), "torus_upper": float(torus_short_upper),
                "phase_degrees": float(phase_degrees_upper), "speed_Hz": float(speed_upper),
                "rectangular_budget_reduction_factor": float(reduction)}}


def main():
    result = {"status": "EXACT_BUDGET_PASSED", "symbolic": symbolic_checks(),
              "budget": build_budget(),
              "scope": "Full 18-coordinate R5 finite-record theorem given T/U/V, S, B and the W proof; NOT practical K=200 or Lean",
              "record_generated": False, "optical_solver_run": False}
    path = Path("experiments/results/p3_broad_2026_09_30/two_window_record.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    b = result["budget"]
    print(json.dumps({"status": result["status"], "q": b["q"], "p": b["p"],
        "K": b["sample_count_K"], "relation_order": b["truth_relation_order_Q"],
        "display_only": b["display_only"]}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
