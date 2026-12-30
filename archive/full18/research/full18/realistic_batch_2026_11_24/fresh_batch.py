"""Fresh blind test of the public solver on realistic (stock PS810) Risley scans.

The rule below was fixed before any scan in this batch was drawn. Every draw is kept.

Tier 1, bench-like.  Codex's own post-freeze rule, realistic_yes_2026_11_18/study.py
    prospective_cases(seed), unchanged, with seeds 20261124 .. 20261133 (never used before).
    Each seed gives three slow pairs and three faster triples: 60 scans.

Tier 2, any speed and any orientation.  Same rule, two changes: each active rotor speed is
    uniform over its whole motor range (pair +-5/72 Hz, triple +-2 Hz, no exclusion near
    zero or near another rotor), and each initial phase is uniform over +-179 degrees.
    Seeds 20261224 .. 20261233: 60 scans.

Outcome of tier 2 as first specified: all 60 draws were rejected by the scan generator,
because study.workpiece traces with the narrow original phase prior and cannot represent
a full-turn orientation.  No solver was tested by it.  Those 60 rows stay in the results.

Tier 2b, corrected, fixed before any of its scans was drawn.  Scans are generated with the
full-turn stock tracer that Codex's own stock tests use (yes_guarantee_2026_11_18/stock.py).
For each active rotor the wedge slope, the orientation and the speed are each uniform over
the whole stock range (PS810 angle +-30 arcsec, any orientation through the sign of the
slope and the half-angle tangent in [-1, 1], any speed inside the motor cap), drawn as
k/1024 of the range as in Codex's boundary_record.  A pair uses two of the three slots at
random.  Bench geometry, clock, spot count, 1 um rounding and 4 to 6 um bounded error are
as in tier 1.  Seeds 20261324 .. 20261333: 60 scans.

Every scan is made by tracing a known scanner, rounding to 1 um and adding a bounded
error of 4 to 6 um per coordinate.  The generator certifies that the generating scanner
passes the exported scan at 10 um, so every scan here has a solution.

Solver: the public command, default budget, stock profile, one process, one thread:
    solve_workpiece.py SCAN --stock-profile {pair|triple} --yes-only --output OUT
followed by   --verify OUT   for each YES.  It receives only the scan and the tolerance.
A miss is retried once with --fit-seconds 60.  Both outcomes are reported.
(No scan missed, so the retry never ran.  It would not have worked: the stock-profile
command has no --fit-seconds option, as the weak-spot batch later showed.)

    python -B research/full18/realistic_batch_2026_11_24/fresh_batch.py
"""
from fractions import Fraction as Q
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
sys.path.insert(0, str(FULL18 / "realistic_yes_2026_11_18"))
import study                                             # noqa: E402

SOLVER = FULL18 / "feasibility_2026_11_18" / "solve_workpiece.py"
ENV = os.environ | {k: "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS")}
TIER1_SEEDS = range(20261124, 20261134)
TIER2_SEEDS = range(20261224, 20261234)
TIER2B_SEEDS = range(20261324, 20261334)
EPS = Q(1, 100)


def stock_scans(seed):
    """Tier 2b: yield (name, profile, description, record or None) for three pairs and three triples."""
    sys.path.insert(0, str(FULL18 / "yes_guarantee_2026_11_18"))
    import stock
    from math import radians, tan
    rng = Random(seed)
    for profile in ("pair", "triple"):
        pair = profile == "pair"
        for index in range(3):
            active = rng.choice(((1, 2), (1, 3), (2, 3))) if pair else (1, 2, 3)
            signs = tuple(rng.choice((-1, 1)) for _ in active)
            domain = stock.bounds.stock_domain(active, signs)
            source = domain.chart_at()
            for k in active:
                for key in (f"r{k}", f"p{k}", f"v{k}"):
                    axis = domain.axes[key]
                    source[key] = axis.inner_lo + Q(rng.randrange(1, 1024), 1024) * (axis.inner_hi - axis.inner_lo)
            source.update(d=Q(f"{rng.uniform(100, 150):.6f}"), g=Q(f"{rng.uniform(6, 11):.6f}"),
                          tx=Q(f"{tan(radians(rng.uniform(-.35, .35))):.12f}"), ty=Q(f"{tan(radians(rng.uniform(-.35, .35))):.12f}"),
                          bx=Q(f"{rng.uniform(-.7, .7):.6f}"), by=Q(f"{rng.uniform(-.7, .7):.6f}"))
            count = rng.randint(145, 200) if pair else rng.randint(225, 320)
            period, width = (Q(3, 4), 20000) if pair else (Q(1, 16), 2400)
            start, noise = Q(rng.randint(1, 499), 1000), rng.randint(4, 6)
            times = [start + i * period + (Q(rng.randint(-width, width), 10 ** 6) if i else 0) for i in range(count)]
            name = f"{profile}_{index + 1}"
            from math import atan, pi
            desc = dict(slots=list(active), slope_signs=list(signs),
                        rates_hz=[round(20 * atan(float(source[f"v{k}"])) / pi, 6) for k in active],
                        orientation_deg=[round(2 * 57.29577951308232 * atan(float(source[f"p{k}"])) + (180 if sg < 0 else 0), 2)
                                         for k, sg in zip(active, signs)],
                        spots=count, noise_um=noise)
            traced = stock.timed_trace.trace_rays(times, source, 128)
            if traced is None:
                yield name, profile, desc, None
                continue
            pairs = []
            for hit in traced[0]:
                pairs.append(tuple(Q(round(1000 * (a.lower + a.upper) / 2) + rng.randint(-noise, noise), 1000) for a in hit))
            if not stock.stock_result(times, pairs, EPS, source, profile):
                yield name, profile, desc, None
                continue
            yield name, profile, desc, {"timestamps": list(map(str, times)),
                                        "observations": [list(map(str, xy)) for xy in pairs], "epsilon": str(EPS)}


def run_tier2b():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    out_path = HERE / "fresh_batch_results.json"
    results = [r for r in json.loads(out_path.read_text(encoding="utf-8")) if r["tier"] != "tier2b"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in TIER2B_SEEDS:
            for name, profile, desc, record in stock_scans(seed):
                row = dict(tier="tier2b", seed=seed, name=name, **desc)
                if record is None:
                    row.update(status="GENERATOR_REJECTED", detail="generating scanner fails the stock checks or its own scan")
                    results.append(row)
                    print("tier2b", seed, name, "generator rejected", flush=True)
                    out_path.write_text(json.dumps(results, indent=1) + chr(10), encoding="utf-8")
                    continue
                wp, out = tmp / "scan.json", tmp / "answer.json"
                wp.write_text(json.dumps(record), encoding="utf-8")
                row.update(solve(wp, profile, out))
                if row["status"] != "YES":
                    row["retry_60s"] = solve(wp, profile, out, fit_seconds=60)
                results.append(row)
                print("tier2b", seed, name, desc["rates_hz"], row["status"], row["wall_s"], "s", "verified" if row["verified"] else "",
                      ("retry: " + row["retry_60s"]["status"]) if "retry_60s" in row else "", flush=True)
                out_path.write_text(json.dumps(results, indent=1) + chr(10), encoding="utf-8")
    return results


def wide_cases(seed):
    """Tier 2: study.prospective_cases with full-range speeds and full-turn phases."""
    rng = Random(seed)
    draws = {}
    for active in (2, 3):
        pair = active == 2
        cap = 5 / 72 if pair else 2.0
        for index in range(3):
            rates = [round(rng.uniform(-cap, cap) * 0.999, 6) for _ in range(active)]
            angles = [study.PS810_ANGLE + rng.uniform(-29, 29) / 3600 for _ in range(active)]
            phases = [rng.uniform(-179, 179) for _ in range(active)]
            suffix = [0] if pair else []
            name = ("pair" if pair else "triple") + f"_{index + 1}"
            draws[name] = {
                "count": rng.randint(145, 200) if pair else rng.randint(225, 320),
                "period": "3/4" if pair else "1/16", "jitter_us": 20000 if pair else 2400,
                "start": str(Q(rng.randint(1, 499), 1000)), "noise_um": rng.randint(4, 6),
                "limit_hz": "5/72" if pair else "2", "seed": rng.randrange(2 ** 32),
                "rates": rates + suffix, "angles": angles + suffix, "phases": phases + suffix,
                "n": [study.N_BK7] * 3, "d": f"{rng.uniform(100, 150):.6f}", "g": f"{rng.uniform(6, 11):.6f}",
                "tilt": [rng.uniform(-.35, .35) for _ in range(2)],
                "offset": [f"{rng.uniform(-.7, .7):.6f}" for _ in range(2)]}
    return draws


def solve(path, profile, out, fit_seconds=None):
    cmd = [sys.executable, "-B", str(SOLVER), str(path), "--stock-profile", profile, "--yes-only", "--output", str(out)]
    if fit_seconds:
        cmd += ["--fit-seconds", str(fit_seconds)]
    if out.exists():
        out.unlink()
    start = time.perf_counter()
    proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
    wall = time.perf_counter() - start
    status = None
    if out.exists():
        try:
            status = json.loads(out.read_text(encoding="utf-8")).get("status")
        except json.JSONDecodeError:
            status = "UNREADABLE"
    if status is None:
        status = "NO_WITNESS_FOUND" if proc.returncode == 1 else f"EXIT_{proc.returncode}"
    verified = None
    if status == "YES":
        check = subprocess.run([sys.executable, "-B", str(SOLVER), str(path), "--stock-profile", profile,
                                "--verify", str(out)], env=ENV, capture_output=True, text=True)
        try:
            verified = bool(json.loads(check.stdout).get("verified"))
        except json.JSONDecodeError:
            verified = False
    return dict(status=status, wall_s=round(wall, 3), verified=verified)


def run(limit=None):
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    plan = [("tier1", seed, study.prospective_cases(seed)) for seed in TIER1_SEEDS]
    plan += [("tier2", seed, wide_cases(seed)) for seed in TIER2_SEEDS]
    results = []
    out_path = HERE / "fresh_batch_results.json"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for tier, seed, draws in plan:
            for name, case in draws.items():
                if limit is not None and len(results) >= limit:
                    break
                row = dict(tier=tier, seed=seed, name=name, rates_hz=case["rates"], phases_deg=[round(p, 2) for p in case["phases"]],
                           spots=case["count"], noise_um=case["noise_um"])
                try:
                    record, source_bound = study.workpiece(case, study.chart(case))
                except (ValueError, ArithmeticError) as err:
                    row.update(status="GENERATOR_REJECTED", detail=str(err))
                    results.append(row)
                    print(tier, seed, name, "generator rejected:", err, flush=True)
                    out_path.write_text(json.dumps(results, indent=1) + chr(10), encoding="utf-8")
                    continue
                profile = "pair" if name.startswith("pair") else "triple"
                wp, out = tmp / "scan.json", tmp / "answer.json"
                wp.write_text(json.dumps(record), encoding="utf-8")
                row["generating_scanner_error_mm"] = float(Q(source_bound))
                row.update(solve(wp, profile, out))
                if row["status"] != "YES":
                    row["retry_60s"] = solve(wp, profile, out, fit_seconds=60)
                results.append(row)
                print(tier, seed, name, row["status"], row["wall_s"], "s", "verified" if row["verified"] else "",
                      ("retry: " + row["retry_60s"]["status"]) if "retry_60s" in row else "", flush=True)
                out_path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return results


def summary(results):
    lines = []
    for tier in ("tier1", "tier2", "tier2b"):
        for kind in ("pair", "triple"):
            rows = [r for r in results if r["tier"] == tier and r["name"].startswith(kind) and r["status"] != "GENERATOR_REJECTED"]
            if not rows:
                continue
            yes = [r for r in rows if r["status"] == "YES" and r["verified"]]
            late = [r for r in rows if r["status"] != "YES" and r.get("retry_60s", {}).get("status") == "YES" and r["retry_60s"]["verified"]]
            times = sorted(r["wall_s"] for r in yes)
            med = times[len(times) // 2] if times else None
            lines.append(f"{tier} {kind}: {len(yes)} of {len(rows)} solved at the default budget"
                         f" (median {med} s, slowest {times[-1] if times else None} s); {len(late)} more with 60 s;"
                         f" {len(rows) - len(yes) - len(late)} missed")
    rejected = sum(r["status"] == "GENERATOR_REJECTED" for r in results)
    lines.append(f"generator rejected {rejected} draws (not counted)")
    return lines


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "tier2b":
        results = run_tier2b()
    elif len(sys.argv) > 1 and sys.argv[1] == "summary":
        results = json.loads((HERE / "fresh_batch_results.json").read_text(encoding="utf-8"))
    else:
        results = run(int(sys.argv[1]) if len(sys.argv) > 1 else None)
    for line in summary(results):
        print(line)
