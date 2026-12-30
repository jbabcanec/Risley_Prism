"""Exact synthetic controls and scalar complexity constants; no optical calls."""

from fractions import Fraction as Q
import hashlib
import json
from math import isqrt, log10
from pathlib import Path
from random import Random
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments/results/attack_global_2026_09_17/exclusion_control.json"
NOTE = ROOT / "paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md"


def sqrt_upper_integer(value):
    """A deliberately coarse exact upper bound, used only for width constants."""
    root = isqrt(value.numerator // value.denominator)
    if root * root < value:
        root += 1
    assert Q(root) ** 2 >= value
    return Q(root)


def width_constant(T):
    """Evaluate the UNCLIPPED positive width recurrence at normalized rho=1."""
    pi = Q(22, 7)
    degree = pi / 180
    nu = Q(181, 100)
    delta = [Q(1, 2), Q(1, 12), Q(1, 440)]
    abar = [Q(11, 8), Q(2), Q(2)]
    bbar = [Q(5, 4) * a for a in abar]
    tbar = [1 / d for d in delta]
    ws = degree * 36 + (2 * pi * T * 7 + degree * 36) / 3
    wn = Q(1, 2)
    wx = degree * 50
    wb = Q(5, 4) * degree * 50
    stages = []
    for i in range(3):
        wB = Q(5, 4) * wx + Q(13, 8) * wn
        wh = Q(17, 12) * wx + Q(437, 200) * ws + Q(13, 24) * wn
        wchi = 5 * wh if i == 0 else sqrt_upper_integer(2 * wh)
        wX = wh + wchi / 3 + Q(11, 8) * ws
        wZ = wh / 3 + wchi + Q(11, 8) * ws
        wd = Q(5, 4) * wh + Q(13, 8) * wn
        wA = Q(5, 4) / delta[i] * (wB + nu * wchi + abar[i] * (nu * wZ + wd))
        wT = wX / delta[i] + wZ / delta[i] ** 2
        # Direct range of g(x,n)=x/sqrt(n^2-x^2), not dependency-losing x/[B].
        wg = 3 * wx + Q(23, 10) * wn
        wBtr = abar[i] * wg + Q(5, 4) * wA
        stages.append(dict(wB=wB, wh=wh, wchi=wchi, wX=wX, wZ=wZ, wd=wd, wA=wA, wT=wT, wg=wg, wBtr=wBtr))
        wx = wX
    wA = [s["wA"] for s in stages]
    wT = [s["wT"] for s in stages]
    wBtr = [s["wBtr"] for s in stages]
    k2bar = abar[1] * abar[0]
    kbar = abar[2] * k2bar
    h2bar = abar[1] * bbar[0] + bbar[1]
    j2bar = abar[1] * tbar[0] + tbar[1]
    wK2 = abar[1] * wA[0] + abar[0] * wA[1]
    wK = abar[2] * wK2 + k2bar * wA[2]
    wH2 = abar[1] * wBtr[0] + bbar[0] * wA[1] + wBtr[1]
    wH = abar[2] * wH2 + h2bar * wA[2] + wBtr[2]
    wJ2 = abar[1] * wT[0] + tbar[0] * wA[1] + wT[1]
    wJ = abar[2] * wJ2 + j2bar * wA[2]
    wBeta = 6 * (kbar * wb + wK / 2) + 3 * wH
    result = wBeta + 200 * wT[2] + 15 * wJ + 5 * wK
    assert result > 0
    return result, dict(T=T, ws=ws, beam_momentum_width=degree * 50,
                        beam_tangent_width=wb, stages=stages,
                        wK=wK, wH=wH, wJ=wJ, wBeta=wBeta, C_F=result)


def exact_dyadic_level(constant, gap):
    target = (2 * constant / gap) ** 4
    level = max(0, target.numerator.bit_length() - target.denominator.bit_length())
    while Q(1 << level) < target:
        level += 1
    while level > 0 and Q(1 << (level - 1)) >= target:
        level -= 1
    assert Q(1 << level) >= target
    assert level == 0 or Q(1 << (level - 1)) < target
    return level


def zero_aware_projection_controls():
    random = Random(2026091701)
    rows = []
    for case in range(100):
        size = 1 + case % 6
        hs = [Q(random.randint(0, 8), random.randint(1, 9)) for _ in range(size)]
        if case % 10 == 0:
            hs = [Q(0)] * size
        elif case % 10 == 1:
            hs[0] = Q(1, 10 ** 15)
        ws = [Q(random.randint(-30, 30), random.randint(1, 9)) for _ in range(size)]
        low, high = Q(-5), Q(5)
        lines = [(sign * h, -sign * w) for h, w in zip(hs, ws) for sign in (-1, 1)]
        candidates = {low, high}
        for j, (a, b) in enumerate(lines):
            for c, d in lines[:j]:
                if a != c:
                    point = (d - b) / (a - c)
                    if low <= point <= high:
                        candidates.add(point)
        direct = min(max(a * point + b for a, b in lines) for point in candidates)
        pair_terms = [abs(hs[j] * ws[i] - hs[i] * ws[j]) / (hs[i] + hs[j])
                      for i in range(size) for j in range(size) if hs[i] + hs[j] > 0]
        projected = max([Q(0)] + pair_terms + [h * low - w for h, w in zip(hs, ws)]
                        + [w - h * high for h, w in zip(hs, ws)])
        assert projected == direct, case
        rows.append(dict(case=case, coefficients=hs, targets=ws,
                         direct_residual=direct, projected_residual=projected))
    return rows


def encode(value):
    if isinstance(value, Q):
        return {"numerator": str(value.numerator), "denominator": str(value.denominator)}
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserve the previous exact control result")
    start = time.perf_counter()
    projection = zero_aware_projection_controls()
    complexities = []
    for T in (Q(10), Q(80)):
        constant, recurrence = width_constant(T)
        grids = []
        for gap in (Q(1), Q(1, 100000)):
            level = exact_dyadic_level(constant, gap)
            grids.append(dict(illustrative_gap=gap, exact_dyadic_level=level,
                              exact_leaf_count_expression=f"2^{14 * level}",
                              log10_leaf_count_display_only=14 * level * log10(2)))
        complexities.append(dict(recurrence=recurrence, C_F_display_only=float(constant), grid_bounds=grids))

    # Exact cancellation control: equal h=1+q and equal other coefficients.
    # Targets +1,-1 give c=2h, k=2h on q in [-1/2,1/2]. At eta=1/2,
    # forming c-eta*k first gives minimum 1/2, whereas separate intervals
    # give lower(c)-eta*upper(k) = -1/2 and fail to prove exclusion.
    eta = Q(1, 2)
    threshold_first_margin = 2 * (1 - eta) * Q(1, 2)
    separated_margin = Q(1) - eta * Q(3)
    assert threshold_first_margin > 0 and separated_margin < 0
    # The lower residual bound eta+Gamma/k_upper is valid for the true optimum1.
    residual_lower = eta + threshold_first_margin / 3
    assert eta < residual_lower <= 1

    report = dict(
        passed=True, zero_aware_projection_checks=len(projection),
        threshold_first_cancellation_checks=2, exact_dyadic_grid_checks=4,
        zero_aware_projection_cases=projection,
        cancellation_control=dict(threshold_first_margin=threshold_first_margin,
                                  separate_interval_margin=separated_margin,
                                  certified_residual_lower=residual_lower,
                                  exact_residual=Q(1)),
        scalar_width_complexity=complexities,
        source_hashes={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__).resolve(), NOTE)},
        elapsed_seconds=time.perf_counter() - start,
        optical_evaluations=0, optical_inverse_decisions=0, archived_records_read=0,
        scope="Exact synthetic affine algebra and conservative scalar modulus constants; no optical performance or actual residual-gap claim.",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(encode(report), stream, indent=2)
        stream.write("\n")
    print(json.dumps({"passed": True, "projection_controls": len(projection),
                      "complexities": [{"T": float(item["recurrence"]["T"]),
                                        "C_F": item["C_F_display_only"], "grids": encode(item["grid_bounds"])}
                                       for item in complexities]}))


if __name__ == "__main__":
    main()
