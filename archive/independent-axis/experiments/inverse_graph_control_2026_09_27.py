"""Exact reverse-ray curvature/transfer controls; no optical evaluations."""
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import sympy as S


def main():
    root = Path(__file__).resolve().parents[1]
    h, R, s, c, T = S.symbols("h R s c T")
    P, Pprime, G = S.symbols("P Pprime G")
    V = s*h+c*R
    u = c*h-s*R
    B = s*h+c*T
    a = c*h-s*T
    lam = T*T+h*h
    circle = S.groebner((h*h+R*R-1, s*s+c*c-1),
                        h, R, s, c, T, P, Pprime, G, domain="QQ")

    def du(expr):
        return (S.diff(expr, h)*R/V-S.diff(expr, R)*h/V
                -S.diff(expr, T)*h*R/(V*T))

    def dlambda(expr):
        return S.diff(expr, T)/(2*T)

    def is_zero(expr):
        numerator = S.cancel(expr).as_numer_denom()[0]
        return circle.reduce(S.expand(numerator))[1] == 0

    checks = {}

    def prove(name, expr):
        checks[name] = is_zero(expr)
        assert checks[name], name

    gu = B*R/(V*T)
    C = B*T*T-lam*R*R*V
    guu = -s*C/(V**3*T**3)
    gl = -s/(2*T)
    gll = s/(4*T**3)
    gul = -s*h*R/(2*V*T**3)
    prove("reverse_first_derivative", du(a)-gu)
    prove("reverse_outgoing_curvature", du(du(a))-guu)
    prove("reverse_squared_index_derivative", dlambda(a)-gl)
    prove("reverse_squared_index_curvature", dlambda(dlambda(a))-gll)
    prove("reverse_mixed_curvature", du(dlambda(a))-gul)
    prove("reverse_mixed_derivatives_commute", du(dlambda(a))-dlambda(du(a)))
    prove("strict_curvature_positive_decomposition",
          C-c*T*T*(T-R)-(lam-1)*h*h*V)
    prove("squared_index_hessian_determinant",
          guu*gll-gul**2+s*s*(B-R*R*V)/(4*V**3*T**4))
    # n-chain rule: g_nn=2*g_lambda+4*n^2*g_lambdalambda,
    # and (g_un)^2=4*n^2*(g_ulambda)^2.
    prove("native_index_hessian_determinant",
          guu*(2*gl+4*lam*gll)-4*lam*gul**2
          +s*s*h*h*B/(V**3*T**4))
    prove("weight_less_than_one_decomposition",
          T*T-lam*R*R-(lam-1)*h*h)

    next_position = gu*P+3*a*gu/B+G*u/V
    # P is a function of incoming a. Differentiate it using da/du=gu.
    differentiated_position = du(next_position)+S.diff(next_position, P)*gu*Pprime
    kappa = lam*R*R*V/(B*T*T)
    mE = s*(B*P+3*a)/T
    compact = V**3*gu**2*Pprime+G+3*kappa-(1-kappa)*mE
    signed_lengths = V**3*gu**2*Pprime+(G-mE)+kappa*(3+mE)
    prove("entry_position_chain_rule", S.diff(next_position, P)*gu-gu**2)
    prove("screen_shooting_derivative", V**3*differentiated_position-compact)
    prove("signed_length_shooting_identity", compact-signed_lengths)
    prove("tilted_exit_from_intersection",
          c*(B*P+3*a)/T-(P+3*a/B)/(1-(s/c)*a/B))
    exit_position = c*(B*P+3*a)/T
    prove("screen_side_position_identity",
          next_position*V-exit_position*R/c-G*u)
    screen_air_length = V*(c*G-s*next_position)/R
    prove("screen_side_air_length", screen_air_length-(G-mE))
    screen_derivative = (V**3*gu**2*Pprime+kappa*(G+3)
                         +(1-kappa)*screen_air_length)
    prove("screen_side_shooting_derivative", screen_derivative-compact)

    rejected = {
        "wrong_outgoing_curvature_sign": not is_zero(du(du(a))+guu),
        "wrong_mixed_curvature_sign": not is_zero(du(dlambda(a))+gul),
        "omitted_entry_ray_family_derivative": not is_zero(
            V**3*differentiated_position-(compact-V**3*gu**2*Pprime)),
    }
    assert all(rejected.values())
    note = root/"paper/INVERSE_GRAPH_ATTACK_2026_09_27.md"
    source = Path(__file__)
    report = {
        "status": "PASS",
        "symbolic_identities": checks,
        "symbolic_identity_count": len(checks),
        "negative_controls_rejected": rejected,
        "control_kind": "direct symbolic differentiation and exact circle-ideal reduction",
        "physical_state_evaluations": 0,
        "optical_record_evaluations": 0,
        "inverse_iterations": 0,
        "full18_recovery_claimed": False,
        "whole_prior_screen_monotonicity_claimed": False,
        "joint_reverse_graph_convexity_disproved_on_nonflat_interior_branch": True,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "note_sha256": hashlib.sha256(note.read_bytes()).hexdigest(),
    }
    output = root/"experiments/results/constructive_turbo_2026_09_27/inverse_graph_control.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "identities": len(checks),
                      "negative_controls": len(rejected), "report": str(output)}))


if __name__ == "__main__":
    main()
