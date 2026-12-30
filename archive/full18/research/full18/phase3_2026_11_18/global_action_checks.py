"""Reconstruct the timed tests and verify the signed and Fejer gate receipts."""

import argparse
import json
import sys
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
for folder in ("practical_2026_11_18", "total_decision_2026_11_18", "feasibility_2026_11_18"):
    sys.path.insert(0, str(FULL / folder))

import global_action as gate
from decide_workpiece import header, read_workpiece
from impossibility_checks import flat_witness, support_check
from oscillation import oscillation_no
from spectral_support import find as spectral_no
from timed_trace import timed_result, trace


def small_circle():
    tau, n = Q(1, 400), Q(9, 5)
    chart = {"tx": 0, "ty": 0, "bx": 0, "by": 0, "d": 200*(1-tau*tau), "g": 8}
    for j in (1, 2, 3):
        chart.update({f"p{j}": 0, f"v{j}": Q(1, 8) if j == 3 else 0,
                      f"r{j}": 2*tau/((n-1)+(n+1)*tau*tau) if j == 3 else 0,
                      f"n{j}": n if j == 3 else Q(3, 2)})
    return chart


def isolated_point():
    chart = {"tx": Q(".1734"), "ty": Q(".4571"), "bx": 0, "by": 0, "g": 15, "d": 200}
    for j, (r, p) in enumerate(zip((".324", "-.2993", "-.3117"),
                                    (".15548", "-.124231", "-.142632")), 1):
        chart.update({f"p{j}": Q(p), f"v{j}": 0, f"r{j}": Q(r), f"n{j}": Q("1.79")})
    return chart


def readings(times, chart):
    hits, _ = trace(times, chart, 128)
    return [tuple(Q(round((v.lower+v.upper)*10**7/2), 10**7) for v in hit)
            for hit in hits]


def compare(times, pairs, eps):
    start = perf_counter()
    cert = gate.find(times, pairs, eps)
    searched = perf_counter()-start
    assert cert
    start = perf_counter()
    assert gate.replay(times, pairs, eps, cert)
    replayed = perf_counter()-start
    baseline = {k: bool(fn(times, pairs, eps)) for k,fn in
                (("coordinate_support", support_check), ("quarter_turn", oscillation_no),
                 ("grid_spectral", spectral_no))}
    assert not any(baseline.values()), baseline
    return {**header(times, pairs, eps), "status": "NO", "receipt": cert,
            "phase2_NO_found": baseline, "search_seconds": searched, "replay_seconds": replayed}


def witness(times, pairs, eps, chart):
    yes = timed_result(times, pairs, eps, chart)
    assert yes and yes["status"] == "YES"
    return {"max_component_error_upper": yes["max_component_error_upper"], "chart": yes["chart"]}


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--write", action="store_true")
    args = arg.parse_args()
    eps = Q(1, 100000)
    results = {}
    phase = tuple(Q(i-100, 20) for i in range(200))
    quiet, extreme = small_circle(), isolated_point()
    original = readings(phase, quiet)
    replacement = readings((Q(0),), extreme)
    altered = list(original)
    altered[100] = replacement[0]
    fejer = compare(phase, altered, eps)
    assert fejer["receipt"]["kind"] == "phase_origin_fejer_v1"
    assert not gate.replay(phase, original, eps, fejer["receipt"])
    assert not gate.replay(tuple(t+5 for t in phase), altered, eps, fejer["receipt"])
    assert not gate.replay(phase, altered, eps, dict(fejer["receipt"], minimum_gap="1"))
    fejer["original_witness"] = witness(phase, original, eps, quiet)
    fejer["replacement_witness"] = witness((Q(0),), replacement, eps, extreme)
    fejer["replacement_xy"] = list(map(str, replacement[0]))
    looser = gate.find(phase, altered, Q(1))
    assert looser and gate.replay(phase, altered, Q(1), looser)
    fejer["minimum_gap_at_epsilon_one"] = looser["minimum_gap"]
    high_eps = Q(102)
    flat = flat_witness(altered, high_eps-Q(1, 10))
    fejer["whole_record_flat_witness_at_102"] = witness(phase, altered, high_eps, flat["chart"])
    results["one_changed_reading_straddling_time_zero"] = fejer

    times, original, _ = read_workpiece(FULL/"certificate_engine/spotcheck/synthetic_fullvector_record.json", eps)
    stored = json.loads((FULL/"feasibility_2026_11_18/small_radius_witness.json").read_text())
    baseline_witness = witness(times, original, eps, stored["chart"])
    burst = list(original)
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
    for k in range(48):
        scale = 65*min(Q(k+1, 5), Q(48-k, 5), 1)
        x,y = original[76+k]
        a,b = directions[k % 4]
        burst[76+k] = x+scale*a, y+scale*b
    rec = compare(times, burst, eps)
    rec["original_witness"] = baseline_witness
    assert not gate.replay(times, original, eps, rec["receipt"])
    irregular = list(times)
    irregular[3] += Q(1, 200)
    irregular_proof = gate.find(irregular, burst, eps)
    assert irregular_proof and gate.replay(irregular, burst, eps, irregular_proof)
    rec["irregular_clock_also_excluded"] = True
    results["localized_48_reading_burst"] = rec

    card = [tuple(Q(55*c) for c in directions[k%4]) for k in range(200)]
    cert = compare(times, card, Q(1, 10))
    assert cert["receipt"]["kind"] == "signed_action_probe_v1"
    for p in set(card):
        flat = flat_witness([p], Q(0))
        assert flat and flat["status"] == "YES"
    # Bisection on this fixed probe only. The boundary of the actual optical range
    # has a separate, generally larger upper bound from a feasible flat stack.
    proof = cert["receipt"]
    def at(value):
        return gate.checked(times, card, value, proof["rows"], proof["family"],
                            proof["span"], proof["order"], proof["axis"], proof["sense"])
    lo, hi = Q(1, 10), Q(55)
    for _ in range(47):
        mid = (lo+hi)/2
        if at(mid):
            lo = mid
        else:
            hi = mid
    assert at(lo) and at(hi) is None
    cert["same_probe_epsilon_switch"] = [str(lo), str(hi)]
    cert["flat_witness_at_55"] = witness(times, card, Q(55), flat_witness(card, Q(55))["chart"])
    results["radius55_quarter_turn"] = cert

    times, original, error = read_workpiece(FULL/"continuation_2026_10_13/roundtrip_demo/scan_input.json")
    edited = list(original)
    edited[97] = edited[97][0]+Q(3, 100000), edited[97][1]
    assert gate.find(times, original, error) is None and gate.find(times, edited, error) is None
    results["original_archived_scan_one_small_edit"] = {**header(times, edited, error),
        "changed_x_row": 97, "change": "3/100000", "signed_action_NO_found": False}
    if args.write:
        (HERE/"global_action_results.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    for name, case in results.items():
        if "receipt" in case:
            receipt = case["receipt"]
            print(name, receipt["kind"], len(receipt["rows"]),
                  round(case["search_seconds"], 4), round(case["replay_seconds"], 4),
                  float(Q(receipt.get("full_prior_projection_upper",receipt.get("minimum_gap")))))
        else:
            print(name, "no separation")
    print("radius55 same-probe switch", float(lo), float(hi))


if __name__ == "__main__":
    main()
