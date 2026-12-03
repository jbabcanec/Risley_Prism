"""Exact all-active 200-sample obstruction INSIDE W's declared speed class.

Algebraic ray cancellation, a whole-curve interval cover, and universal
derivative/volume bounds.
No sampled optical trajectory, fitting experiment, or probability model.
"""
from fractions import Fraction as Q
from pathlib import Path
import json
from T_scale_invariant_inverse import Interval as I, SCALE
from W_two_window_record import build_budget


def direction_bounds():
    B = (Q(129, 100), Q(128, 100), Q(5, 4))
    R = (Q(22, 25), Q(79, 100), Q(33, 50))
    H = (Q(121, 100), Q(29, 25), Q(27, 25))
    nmax, wmin, vmin, amax = Q(7, 5), Q(19, 20), Q(43, 50), Q(31, 100)
    incoming = [nmax/(b*r) for b, r in zip(B, R)]
    face = [(nmax*nmax-1)/(wmin*r*(h+r)) for h, r in zip(H, R)]
    angle_gains = []
    for j in range(3):
        gain = face[j]
        for k in range(j+1, 3):
            gain *= incoming[k]
        angle_gains.append(amax*gain/vmin**3)
    assert sum(angle_gains) < 2
    return angle_gains


def cancellation():
    n = I.lift(Q(4, 3))
    a = I.lift(0)
    s = I.lift(Q(1, 10))
    w = (1-s*s).sqrt()
    stages = []
    for _ in range(2):
        B = (n*n-a*a).sqrt()
        q = a*w+B*s
        R = (1-q*q).sqrt()
        a = q*w-R*s
        stages.append([str(Q(a.lo, SCALE)), str(Q(a.hi, SCALE))])
    B = (n*n-a*a).sqrt()
    assert Q(B.lo, SCALE) > 1
    last = -a/(a*a+(B-1)**2).sqrt()
    assert last.within(Q(-1, 4), Q(-1, 10))
    assert Q(last.lo, SCALE) > Q(-1, 4) and Q(last.hi, SCALE) < Q(-1, 10)
    # |A3|<1/4<sin(18deg)=(sqrt(5)-1)/4 follows from sqrt(5)>2.
    assert I.lift(5).sqrt().lo > 2*SCALE
    return {"glass": "4/3", "first_two_wedge_sines": ["1/10", "1/10"],
            "incoming_components": stages,
            "last_wedge_sine_interval": [str(Q(last.lo, SCALE)), str(Q(last.hi, SCALE))],
            "last_wedge_sine_display_only": [float(Q(last.lo, SCALE)), float(Q(last.hi, SCALE))],
            "last_wedge_exact_definition": "-a/sqrt(a^2+(sqrt((4/3)^2-a^2)-1)^2)",
            "zero_exit_proof": "Exact face-from-two-rays identity with outgoing horizontal component zero"}, last


def coherent_cover(last):
    """Enclose the ENTIRE coherent direction curve, not time samples."""
    n = I.lift(Q(4, 3))
    amplitudes = (I.lift(Q(1, 10)), I.lift(Q(1, 10)), last)
    stack, leaves, visited = [(I(0, SCALE), "")], [], 0
    worst = Q(0)
    def direction(u):
        a = I.lift(0)
        for A in amplitudes:
            s = A*u
            w = (1-s*s).sqrt()
            B = (n*n-a*a).sqrt()
            q = a*w+B*s
            R = (1-q*q).sqrt()
            a = q*w-R*s
        return a/(1-a*a).sqrt()
    while stack:
        if visited >= 100000:
            raise RuntimeError("INCONCLUSIVE: coherent-curve cover budget exhausted")
        u, path = stack.pop()
        visited += 1
        try:
            value = direction(u)
            bound = value.magnitude()
        except (ValueError, ZeroDivisionError):
            bound = Q(1)
        if bound < Q(1, 4000):
            leaves.append({"path": path, "upper": str(bound)})
            worst = max(worst, bound)
        else:
            if len(path) >= 24:
                raise RuntimeError("INCONCLUSIVE: coherent-curve depth exhausted")
            mid = (u.lo+u.hi)//2
            stack.extend(((I(mid, u.hi), path+"1"), (I(u.lo, mid), path+"0")))
    paths = sorted(item["path"] for item in leaves)
    assert all(not b.startswith(a) for a, b in zip(paths, paths[1:]))
    assert sum(Q(1, 2**len(p)) for p in paths) == 1
    for item in leaves:
        u = I(0, SCALE)
        for bit in item["path"]:
            mid = (u.lo+u.hi)//2
            u = I(u.lo, mid) if bit == "0" else I(mid, u.hi)
        assert direction(u).magnitude() == Q(item["upper"]) < Q(1, 4000)
    return {"visited": visited, "leaves": len(leaves), "upper": str(worst),
            "declared_upper": "1/4000", "coverage_replayed": True, "certificate": leaves}


def main():
    gains = direction_bounds()
    hardware, last = cancellation()
    coherent = coherent_cover(last)
    wb = build_budget()
    order = wb["truth_relation_order_Q"]
    delta = Q(wb["truth_minimum_alias_separation_Hz"])
    slow_cap = Q(1, 100*order)
    rejected_fraction = 26*delta*order**2/slow_cap
    assert rejected_fraction == Q(13, 50) < 1
    assert order*slow_cap == Q(1, 100) < 10
    eta = Q(1, order)
    horizon = Q(199, 20)
    midpoint_noise = Q(22, 7)*horizon*slow_cap*sum(gains)
    assert midpoint_noise < eta
    # A cube around 1 Hz has exactly the same strip-volume bound: aliases
    # whose integer centre is not a multiple of 20 are at least .99 away.
    assert 1-order*slow_cap > delta
    assert 1-slow_cap > Q(9, 10) and 1+slow_cap < Q(11, 10)
    gap = Q(3, 1000)
    fast_eta = Q(1, 10**6)
    fast_noise = gap/2*(Q(1, 4000)+2*Q(22, 7)*horizon*slow_cap*sum(gains))
    assert fast_noise < fast_eta
    assert gap/2 > Q(1, 1000)
    # A distance gap of one defeats an error target smaller than one half.
    assert Q(1, 1000) < Q(1, 2)
    result = {"status": "PROVED_OBSTRUCTION", "hardware": hardware,
              "top_level_example": "Slow speeds; the fast example has its own fast_coherent_obstruction object",
              "source_angles_and_positions": [0, 0, 0, 0], "phases_degrees": [0, 0, 0],
              "gap": 5, "two_workpiece_distances": [100, 101],
              "K": 200, "sample_rate_Hz": 20,
              "W_speed_relation_order_Q": order, "W_minimum_alias_separation_Hz": str(delta),
              "allowed_slow_speed_cube": [str(-slow_cap), str(slow_cap)],
              "fraction_of_slow_cube_excluded_by_W_speed_test_at_most": str(rejected_fraction),
              "phase_direction_derivative_bounds": list(map(str, gains)),
              "derivative_sum_upper": str(sum(gains)),
              "midpoint_observation_error_upper": str(midpoint_noise),
              "per_axis_noise_allowance_with_impossible_uniform_accuracy": str(eta),
              "native_distance_minimax_error_at_least": "1/2",
              "display_only": {"speed_cap_Hz": float(slow_cap), "eta": float(eta),
                  "direction_gain_sum": float(sum(gains)), "midpoint_noise": float(midpoint_noise)},
              "fast_coherent_obstruction": {"speed_cube_centre_Hz": [1, 1, 1],
                  "speed_cube_radius_Hz": str(slow_cap), "coherent_curve": coherent,
                  "distances": ["100", str(100+gap)], "noise_allowance": str(fast_eta),
                  "midpoint_noise_upper": str(fast_noise), "minimax_distance_error_at_least": str(gap/2),
                  "midpoint_noise_display_only": float(fast_noise)},
              "scope": "Existence of two R5/W-compatible all-active systems, even with rationally independent speeds; not failure of every fast system",
              "synthetic_scan_generated": False}
    path = Path("experiments/results/p3_broad_2026_09_30/short_record_obstruction.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "display_only": result["display_only"],
        "last_wedge_sine": hardware["last_wedge_sine_display_only"],
        "fast_obstruction": {"noise": float(fast_eta), "midpoint_noise": float(fast_noise),
            "distance_error_floor": float(gap/2), "cover_leaves": coherent["leaves"]}}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
