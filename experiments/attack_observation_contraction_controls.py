"""Exact scalar width calculus only; no optical model imports or evaluations."""
from fractions import Fraction as Q
import hashlib
import json
from math import log10
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "paper/ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md"
OUTPUT = ROOT / "experiments/results/attack_observation_2026_09_17/contraction_controls.json"


def width_constant(horizon, rho=Q(1)):
    """Unclipped positive recurrence with data-implied root margins."""
    degree, pi, nu = Q(11, 630), Q(22, 7), Q(181, 100)
    delta = [Q(1, 2), Q(1, 12), Q(1, 440)]
    kappa = [Q(1, 5), Q(3, 3250), Q(1, 25)]
    abar = [Q(11, 8), Q(2), Q(2)]
    bbar = [Q(5, 4) * a for a in abar]
    tbar = [1 / d for d in delta]
    ws = (degree * 36 + (2 * pi * horizon * 7 + degree * 36) / 3) * rho
    wn, wx, wb = Q(1, 2) * rho, degree * 50 * rho, Q(5, 4) * degree * 50 * rho
    stages = []
    for i in range(3):
        wB = Q(5, 4) * wx + Q(13, 8) * wn
        wh = Q(17, 12) * wx + Q(437, 200) * ws + Q(13, 24) * wn
        wchi = wh / kappa[i]
        wX = wh + wchi / 3 + Q(11, 8) * ws
        wZ = wh / 3 + wchi + Q(11, 8) * ws
        wd = Q(5, 4) * wh + Q(13, 8) * wn
        wA = Q(5, 4) / delta[i] * (wB + nu * wchi + abar[i] * (nu * wZ + wd))
        wT = wX / delta[i] + wZ / delta[i] ** 2
        wg = 3 * wx + Q(23, 10) * wn
        wBtr = abar[i] * wg + Q(5, 4) * wA
        stages.append(dict(wB=wB, wh=wh, wchi=wchi, wX=wX, wZ=wZ,
                           wd=wd, wA=wA, wT=wT, wg=wg, wBtr=wBtr))
        wx = wX
    wA, wT, wBtr = ([s[key] for s in stages] for key in ("wA", "wT", "wBtr"))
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
    return wBeta + 200 * wT[2] + 15 * wJ + 5 * wK, dict(
        horizon=horizon, rho=rho, kappa=kappa, ws=ws, stages=stages,
        wK=wK, wH=wH, wJ=wJ, wBeta=wBeta)


def level_for(constant, gap):
    target = 2 * constant / gap
    level = 0
    while Q(1 << level) < target:
        level += 1
    assert Q(1 << level) >= target
    assert level == 0 or Q(1 << (level - 1)) < target
    return level


def encode(value):
    if isinstance(value, Q):
        return {"numerator": str(value.numerator), "denominator": str(value.denominator)}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    return value


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserve existing report")
    scalar_checks = 0
    for kap in (Q(1, 5), Q(3, 3250), Q(1, 25)):
        points = []
        for a in range(-10, 11):
            t = Q(a, 11)
            h, chi = 2 * t / (1 + t*t), (1 - t*t) / (1 + t*t)
            if chi >= kap:
                assert h*h + chi*chi == 1
                points.append((h, chi))
        for i, (h, chi) in enumerate(points):
            for hh, cc in points[:i]:
                assert abs(chi - cc) <= abs(h - hh) / kap
                scalar_checks += 1
    results = []
    for horizon in (Q(10), Q(80)):
        constant, recurrence = width_constant(horizon)
        for rho in (Q(1, 7), Q(1, 1024)):
            scaled, details = width_constant(horizon, rho)
            assert scaled == rho * constant
            for a, b in zip(details["stages"], recurrence["stages"]):
                assert all(a[key] == rho * b[key] for key in a)
        grids = []
        for gap in (Q(1), Q(1, 100000)):
            level = level_for(constant, gap)
            grids.append(dict(illustrative_gap=gap, level=level,
                              sufficient_leaf_count=f"2^{14 * level}",
                              log10_leaf_count_display_only=14 * level * log10(2)))
        results.append(dict(constant=constant, constant_display_only=float(constant),
                            recurrence=recurrence, grids=grids))
    dependencies = [Path(__file__).resolve(), NOTE,
                    ROOT / "paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md"]
    # The new margin theorem is identified by the note's local link and added
    # explicitly before report freeze; no optical code is imported.
    import re
    for linked in re.findall(r'\]\((ATTACK_[^)]+\.md)\)', NOTE.read_text(encoding="utf-8")):
        path = NOTE.parent / linked
        if path not in dependencies:
            dependencies.append(path)
    report = dict(passed=True, root_scalar_checks=scalar_checks,
                  recurrence_scaling_checks=4, exact_grid_level_checks=4,
                  results=results, optical_evaluations=0, optical_inverse_decisions=0,
                  archived_records_read=0,
                  source_hashes={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in dependencies},
                  scope="Data-implied interval-width theorem and illustrative sufficient partitions, not optical performance.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(encode(report), stream, indent=2)
        stream.write("\n")
    print(json.dumps({"passed": True, "root_scalar_checks": scalar_checks,
                      "results": [{"T": float(r["recurrence"]["horizon"]),
                                   "C": r["constant_display_only"], "grids": encode(r["grids"])} for r in results]}))


if __name__ == "__main__":
    main()
