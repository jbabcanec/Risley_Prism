"""Reproduce synthetic benchtop observations, blind witness timings, and receipt replay.

python study.py --output study_results.json
python study.py --prospective --output fresh_results.json
python study.py --replay study_results.json
python study.py --export three_wedges --replay study_results.json --directory PATH
"""

import argparse
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
import json
from math import pi, radians, tan
import os
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
EPSILON = Q(1, 100)
N_BK7 = "1.51509"
PS810_ANGLE = 3 + 53 / 60


def libraries():
    sys.path[:0] = [str(FULL18 / name) for name in
                    ("total_decision_2026_11_18", "practical_2026_11_18")]
    import decide_workpiece
    import timed_trace
    return decide_workpiece, timed_trace


def cases():
    """Fixed independently of the proposal method. All angles below are physical degrees."""
    return {
        "slow_pair": dict(count=144, period="5/6", jitter_us=0, start="0", noise_um=2, limit_hz="5/72",
                          seed=810, rates=[0.050, -0.030, 0], angles=[PS810_ANGLE, PS810_ANGLE, 0],
                          phases=[8, -12, 0], n=[N_BK7]*3, d="120", g="8",
                          tilt=[0.2, -0.15], offset=["0.25", "-0.35"]),
        "three_wedges": dict(count=257, period="1/16", jitter_us=1500, start="3/40", noise_um=2, limit_hz="2",
                             seed=812, rates=[0.53, -0.84, 1.17], angles=[PS810_ANGLE]*3,
                             phases=[-9, 5, 14], n=[N_BK7]*3, d="120", g="8",
                             tilt=[-0.18, 0.23], offset=["-0.22", "0.27"]),
        "slow_pair_holdout": dict(count=183, period="3/4", jitter_us=31000, start="1/3", limit_hz="5/72",
                                  noise_um=6, seed=371, rates=[-0.042, 0.062, 0],
                                  angles=[PS810_ANGLE - 0.006, PS810_ANGLE + 0.005, 0],
                                  phases=[-13, 11, 0], n=[N_BK7]*3, d="104", g="7.25",
                                  tilt=[-0.26, 0.31], offset=["0.73", "-0.48"]),
        "three_wedges_holdout": dict(count=319, period="1/20", jitter_us=3200, start="7/50", limit_hz="2",
                                     noise_um=6, seed=375, rates=[-0.68, 1.34, 0.38],
                                     angles=[PS810_ANGLE + s for s in (0.007, -0.008, 0.004)],
                                     phases=[5, -15, -3], n=[N_BK7]*3, d="143", g="10.5",
                                     tilt=[0.31, 0.09], offset=["-0.62", "0.53"]),
    }


def prospective_cases(seed):
    """Draw one fixed sample without screening rotor spacing, errors or outcome."""
    rng = Random(seed)
    draws = {}
    for active in (2, 3):
        pair = active == 2
        for index in range(3):
            rates = [rng.choice((-1, 1))*round(rng.uniform(.025, .065) if pair else rng.uniform(.25, 1.65), 6)
                     for _ in range(active)]
            angles = [PS810_ANGLE + rng.uniform(-29, 29)/3600 for _ in range(active)]
            phases = [rng.uniform(-15, 15) for _ in range(active)]
            suffix = [0] if pair else []
            name = ("pair" if pair else "triple") + f"_{index+1}"
            draws[name] = {
                "count": rng.randint(145, 200) if pair else rng.randint(225, 320),
                "period": "3/4" if pair else "1/16", "jitter_us": 20000 if pair else 2400,
                "start": str(Q(rng.randint(1, 499), 1000)), "noise_um": rng.randint(4, 6),
                "limit_hz": "5/72" if pair else "2", "seed": rng.randrange(2**32),
                "rates": rates + suffix, "angles": angles + suffix, "phases": phases + suffix,
                "n": [N_BK7]*3, "d": f"{rng.uniform(100,150):.6f}", "g": f"{rng.uniform(6,11):.6f}",
                "tilt": [rng.uniform(-.35,.35) for _ in range(2)],
                "offset": [f"{rng.uniform(-.7,.7):.6f}" for _ in range(2)]}
    return draws


def chart(case):
    cols = {"d": case["d"], "g": case["g"], "bx": case["offset"][0], "by": case["offset"][1]}
    for axis, value in zip(("tx", "ty"), case["tilt"], strict=True):
        cols[axis] = f"{tan(radians(value)):.15f}"
    for j, (rate, angle, phase, n) in enumerate(
        zip(case["rates"], case["angles"], case["phases"], case["n"], strict=True), 1
    ):
        cols[f"v{j}"] = f"{tan(pi*rate/20):.15f}"
        cols[f"r{j}"] = f"{tan(radians(angle)):.15f}"
        cols[f"p{j}"] = f"{tan(radians(phase)/2):.15f}"
        cols[f"n{j}"] = n
    return cols


def workpiece(case, source):
    api, optics = libraries()
    rng = Random(case["seed"])
    width = case["jitter_us"]
    times = [Q(case["start"]) + i*Q(case["period"])
             + (Q(rng.randint(-width, width), 10**6) if i and width else 0)
             for i in range(case["count"])]
    assert all(b > a for a, b in zip(times, times[1:]))
    enclosed = optics.trace(times, source, 80)
    if enclosed is None:
        raise ValueError("reference scanner fails a physical guard")
    positions = []
    for ray in enclosed[0]:
        xy = []
        for interval in ray:
            center_mm = (interval.lower + interval.upper)/2
            noise_um = rng.randint(-case["noise_um"], case["noise_um"])
            xy.append(Q(round(1000*center_mm) + noise_um, 1000))
        positions.append(tuple(xy))
    true = optics.timed_result(times, positions, EPSILON, source, 80)
    if true is None or not api.verify_result(times, positions, EPSILON, api.header(times, positions, EPSILON) | true):
        raise ArithmeticError("could not certify the generating scanner against the exported workpiece")
    record = {"timestamps": list(map(str, times)), "observations": [list(map(str, xy)) for xy in positions],
              "epsilon": str(EPSILON)}
    return record, true["max_component_error_upper"]


@lru_cache(maxsize=None)
def tangent_bounds(turns):
    _, optics = libraries()
    sine, cosine = optics.DyadicContext(128).sincos_turns(turns)
    slope = sine / cosine
    return slope.lower, slope.upper


def hardware_check(chart, case):
    """Check returned chart against stated angular and speed specs in exact arithmetic."""
    center, tol = Q(233, 60), Q(30, 3600)
    lower = tangent_bounds((center - tol)/360)[1]
    upper = tangent_bounds((center + tol)/360)[0]
    active = [j for j in (1, 2, 3) if Q(chart[f"r{j}"])]
    limit_hz = Q(case["limit_hz"])
    speed_cap = tangent_bounds(limit_hz/40)[0]
    return {"all_active_wedges_within_30_arcsec": all(lower <= abs(Q(chart[f"r{j}"])) <= upper for j in active),
            "glass_matches_nominal_index": all(Q(chart[f"n{j}"]) == Q(N_BK7) for j in (1, 2, 3)),
            "active_wedge_count": len(active), "selected_speed_limit_Hz": str(limit_hz),
            "rotors_within_selected_speed_limit": all(abs(Q(chart[f"v{j}"])) <= speed_cap for j in (1, 2, 3))}


def blind(repetitions):
    """The child receives only the exact timed observations and epsilon on stdin."""
    record = json.load(sys.stdin)
    api, optics = libraries()
    from fast_yes import propose
    times, positions, epsilon = api.normalize(record["timestamps"], record["observations"], record["epsilon"])
    for _ in range(repetitions):
        start = perf_counter()
        proposal = propose(times, positions, epsilon)
        proposed = perf_counter()
        receipt = None if proposal is None else optics.timed_result(times, positions, epsilon, proposal)
        if receipt is not None:
            receipt = api.header(times, positions, epsilon) | receipt
        complete = perf_counter()
        print(json.dumps({"decision": receipt, "proposal_s": proposed - start,
                          "verification_s": complete - proposed, "algorithm_s": complete - start}),
              flush=True)


def run_blind(record):
    # The first line is available as soon as the cold worker finishes its first
    # certificate. Later iterations use the same warmed interpreter.
    env = os.environ | {k: "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
    request = json.dumps(record)
    start = perf_counter()
    with subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--blind", "3"],
                          env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding="utf-8") as worker:
        worker.stdin.write(request)
        worker.stdin.close()
        first = worker.stdout.readline()
        cold = perf_counter() - start
        subsequent = worker.stdout.readlines()
        if worker.wait() or not first or len(subsequent) != 2:
            raise RuntimeError("blind worker failed")
    attempts = [json.loads(line) for line in [first, *subsequent]]
    api, _ = libraries()
    times, positions, eps = api.normalize(record["timestamps"], record["observations"], record["epsilon"])
    for attempt in attempts:
        accepted = attempt["decision"]
        if accepted is not None and not api.verify_result(times, positions, eps, accepted):
            raise ArithmeticError("blind worker returned a receipt that failed public verification")
    return {"cold_wall_s_to_first_decision": cold,
            "warm_median_s": median(a["algorithm_s"] for a in attempts[1:]),
            "timings_s": [{k: v for k, v in a.items() if k != "decision"} for a in attempts],
            "verified_repetitions": sum(a["decision"] is not None for a in attempts),
            "decision": attempts[0]["decision"]}


def run(prospective=False):
    result = {"model": "synthetic ordered coupled three-prism scanner", "bench_scale": "1 model length unit = 1 mm",
              "wavelength_nm": "632.8", "glass": "N-BK7", "epsilon_mm": str(EPSILON),
              "quantum_mm": "1/1000",
              "timing": {"platform": platform.platform(), "python": platform.python_version(),
                         "openblas_mkl_omp_threads": 1, "cold_runs_per_case": 1, "warm_runs_per_case": 2,
                         "cold_scope": "new Python process to first serialized decision, including imports",
                         "warm_scope": "proposal plus complete timed verification; median of subsequent runs",
                         "fast_yes_py_sha256": sha256((HERE / "fast_yes.py").read_bytes()).hexdigest()},
              "cases": {}}
    if prospective:
        seed = 20261118
        selected = prospective_cases(seed)
        result["sampling"] = {"seed": seed, "draws": "three slow pairs followed by three faster triples",
                              "sampling_rule": "independent signed rates and stock angle errors; no rejection or resampling"}
    else:
        selected = cases()
    api, _ = libraries()
    for name, case in selected.items():
        source = chart(case)
        record, source_bound = workpiece(case, source)
        times, positions, eps = api.normalize(record["timestamps"], record["observations"], record["epsilon"])
        item = {"configuration": case, "reference_chart": source, "reference_error_mm_upper": source_bound,
                "record": api.header(times, positions, eps), **run_blind(record)}
        if item["decision"] is not None:
            item["witness_component_checks"] = hardware_check(item["decision"]["chart"], case)
            found = item["decision"]["scanner_native_approximate"]["wedge_angles_degrees"]
            active = [abs(a) for a in found if a]
            item["witness_active_wedges"] = len(active)
            item["witness_max_active_wedge_difference_from_PS810_arcsec_approx"] = max(
                (abs(a-PS810_ANGLE)*3600 for a in active), default=None)
        result["cases"][name] = item
        error = float(Q(item["decision"]["max_component_error_upper"])) if item["decision"] else None
        print(name, item["verified_repetitions"], "cold", item["cold_wall_s_to_first_decision"],
              "warm", item["warm_median_s"], "error_mm", error, flush=True)
    return result


def replay(results, export=None, directory=None):
    api, _ = libraries()
    if export and (export not in results["cases"] or directory is None):
        raise ValueError("provide a saved case name and --directory for export")
    for name, item in results["cases"].items():
        record, source_bound = workpiece(item["configuration"], item["reference_chart"])
        times, positions, eps = api.normalize(record["timestamps"], record["observations"], record["epsilon"])
        if (api.header(times, positions, eps) != item["record"]
                or source_bound != item["reference_error_mm_upper"]):
            raise ValueError("reference regeneration differs from the saved observations")
        answer = item["decision"]
        if answer is not None and not api.verify_result(times, positions, eps, answer):
            raise ValueError("saved witness failed full replay")
        if answer is not None and hardware_check(answer["chart"], item["configuration"]) != item.get("witness_component_checks"):
            raise ValueError("saved component check differs from the verified chart")
        if name == export:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{name}_workpiece.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
            if answer is not None:
                (directory / f"{name}_yes.json").write_text(json.dumps(answer, indent=2)+"\n", encoding="utf-8")
        print(name, "verified" if answer else "source verified; no blind witness saved")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--prospective", action="store_true", help="use the six fixed-seed post-freeze draws")
    p.add_argument("--replay", type=Path)
    p.add_argument("--export")
    p.add_argument("--directory", type=Path)
    p.add_argument("--blind", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.blind:
        return blind(args.blind)
    if args.replay:
        return replay(json.loads(args.replay.read_text(encoding="utf-8")), args.export, args.directory)
    results = run(prospective=args.prospective)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
