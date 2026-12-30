"""Blind test of the public solver on its known weak spots, stock PS810 hardware, 10 um.

All rules and seeds below were fixed before any scan in this batch was drawn.  Every draw
is kept.  Each condition changes ONE thing relative to the baseline, which is tier 2b of
fresh_batch.py (any rotor speed in the motor range, any orientation, wedge angle within
30 arcsec, bench geometry, regular sampling, 1 um rounding, 4 to 6 um bounded error),
where the solver went 60 of 60.

Conditions, ten pairs and ten triples each:

  geometry   Source and spacing uniform over the WHOLE stock range instead of the bench
             range: screen 50..200 mm, gap 2..15 mm, source offset +-5 mm per axis,
             launch slope +-tan(25 deg) per axis.  Many such scanners clip an aperture;
             draws whose generating scanner fails the stock checks are recorded and
             skipped, and drawing continues until ten valid scans per profile or 400 draws.

  edge_1um   Every coordinate is pushed 9 um from the truth, sign at random, after rounding
             to 1e-5 mm.  The generating scanner sits within 1 um of the 10 um wall
             on every coordinate.

  edge_01um  Same with 9.9 um: within 0.1 um of the wall on every coordinate.

  time_10min Exposure times are 60 to 100 distinct instants uniform at random over ten
             minutes (microsecond resolution), one reading each, instead of a regular clock.

  time_1h    Same over one hour.

  time_6h    Same over six hours.

Solver: the public command, one process, one thread, default 5 s search:
    solve_workpiece.py SCAN --stock-profile {pair|triple} --yes-only --output OUT
then --verify OUT for each YES.  The solver receives only the scan and the tolerance.
Every scan has a solution: the generator certifies that the generating scanner passes it.

Deviation from the rule as first written.  It said the first three misses of each
condition and profile would be retried with --fit-seconds 30.  The stock-profile command
has no time-budget option and rejected that argument, so no retry ever ran.  The retry
was removed.  A miss is reported as a miss, with the solver's own search diagnostics.

    python -B research/full18/realistic_batch_2026_11_24/weak_spots.py
"""
from fractions import Fraction as Q
import json
from math import atan, pi, radians, tan
import os
from pathlib import Path
from random import Random
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fresh_batch as fb                                   # noqa: E402
sys.path.insert(0, str(fb.FULL18 / "yes_guarantee_2026_11_18"))
import stock                                               # noqa: E402

EPS = Q(1, 100)
CONDITIONS = ("geometry", "edge_1um", "edge_01um", "time_10min", "time_1h", "time_6h")
BASE_SEED = {"geometry": 20261424, "edge_1um": 20261524, "edge_01um": 20261624,
             "time_10min": 20261724, "time_1h": 20261824, "time_6h": 20261924}
PER_PROFILE = 10
MAX_DRAWS = 400


def draw(condition, profile, rng):
    """One draw: (description, record or None)."""
    pair = profile == "pair"
    active = rng.choice(((1, 2), (1, 3), (2, 3))) if pair else (1, 2, 3)
    signs = tuple(rng.choice((-1, 1)) for _ in active)
    domain = stock.bounds.stock_domain(active, signs)
    source = domain.chart_at()
    for k in active:
        for key in (f"r{k}", f"p{k}", f"v{k}"):
            axis = domain.axes[key]
            source[key] = axis.inner_lo + Q(rng.randrange(1, 1024), 1024) * (axis.inner_hi - axis.inner_lo)
    if condition == "geometry":
        for key in ("d", "g", "bx", "by", "tx", "ty"):
            axis = domain.axes[key]
            source[key] = axis.inner_lo + Q(rng.randrange(1, 1024), 1024) * (axis.inner_hi - axis.inner_lo)
    else:
        source.update(d=Q(f"{rng.uniform(100, 150):.6f}"), g=Q(f"{rng.uniform(6, 11):.6f}"),
                      tx=Q(f"{tan(radians(rng.uniform(-.35, .35))):.12f}"), ty=Q(f"{tan(radians(rng.uniform(-.35, .35))):.12f}"),
                      bx=Q(f"{rng.uniform(-.7, .7):.6f}"), by=Q(f"{rng.uniform(-.7, .7):.6f}"))
    if condition.startswith("time_"):
        span = {"time_10min": 600, "time_1h": 3600, "time_6h": 21600}[condition]
        count = rng.randint(60, 100)
        ticks = set()
        while len(ticks) < count:
            ticks.add(rng.randrange(0, span * 10 ** 6 + 1))
        times = [Q(t, 10 ** 6) for t in sorted(ticks)]
    else:
        count = rng.randint(145, 200) if pair else rng.randint(225, 320)
        period, width = (Q(3, 4), 20000) if pair else (Q(1, 16), 2400)
        start = Q(rng.randint(1, 499), 1000)
        times = [start + i * period + (Q(rng.randint(-width, width), 10 ** 6) if i else 0) for i in range(count)]
    noise = rng.randint(4, 6)
    desc = dict(slots=list(active), rates_hz=[round(20 * atan(float(source[f"v{k}"])) / pi, 6) for k in active],
                spots=count, span_s=round(float(times[-1] - times[0]), 3),
                d_mm=round(float(source["d"]), 3), g_mm=round(float(source["g"]), 3),
                tilt_deg=[round(57.29577951308232 * atan(float(source[k])), 2) for k in ("tx", "ty")],
                offset_mm=[round(float(source[k]), 3) for k in ("bx", "by")])
    traced = stock.timed_trace.trace_rays(times, source, 128)
    if traced is None:
        return desc, None
    pairs = []
    for hit in traced[0]:
        xy = []
        for a in hit:
            centre = (a.lower + a.upper) / 2
            if condition == "edge_1um":
                xy.append(Q(round(10 ** 5 * centre), 10 ** 5) + rng.choice((-1, 1)) * Q(9, 1000))
            elif condition == "edge_01um":
                xy.append(Q(round(10 ** 5 * centre), 10 ** 5) + rng.choice((-1, 1)) * Q(99, 10000))
            else:
                xy.append(Q(round(1000 * centre) + rng.randint(-noise, noise), 1000))
        pairs.append(tuple(xy))
    if not stock.stock_result(times, pairs, EPS, source, profile):
        return desc, None
    return desc, {"timestamps": list(map(str, times)), "observations": [list(map(str, xy)) for xy in pairs], "epsilon": str(EPS)}


def run(conditions=CONDITIONS):
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    out_path = HERE / "weak_spots_results.json"
    results = []
    if out_path.exists():
        results = [r for r in json.loads(out_path.read_text(encoding="utf-8")) if r["condition"] not in conditions]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for condition in conditions:
            for p_index, profile in enumerate(("pair", "triple")):
                valid = 0
                for index in range(MAX_DRAWS):
                    if valid >= PER_PROFILE:
                        break
                    rng = Random(BASE_SEED[condition] + 1000 * p_index + index)
                    desc, record = draw(condition, profile, rng)
                    row = dict(condition=condition, profile=profile, draw=index, **desc)
                    if record is None:
                        row["status"] = "GENERATOR_REJECTED"
                        results.append(row)
                        continue
                    valid += 1
                    wp, out = tmp / "scan.json", tmp / "answer.json"
                    wp.write_text(json.dumps(record), encoding="utf-8")
                    row.update(fb.solve(wp, profile, out))
                    if row["status"] != "YES" and out.exists():
                        try:
                            row["search"] = json.loads(out.read_text(encoding="utf-8")).get("search")
                        except json.JSONDecodeError:
                            pass
                    results.append(row)
                    print(condition, profile, index, row["status"], row["wall_s"], "s",
                          "verified" if row["verified"] else "",
                          (row.get("search") or {}).get("phase_lift_wide_skipped", ""), flush=True)
                    out_path.write_text(json.dumps(results, indent=1) + chr(10), encoding="utf-8")
                out_path.write_text(json.dumps(results, indent=1) + chr(10), encoding="utf-8")
    return results


def summary(results):
    lines = []
    for condition in CONDITIONS:
        for profile in ("pair", "triple"):
            rows = [r for r in results if r["condition"] == condition and r["profile"] == profile]
            valid = [r for r in rows if r["status"] != "GENERATOR_REJECTED"]
            if not rows:
                continue
            yes = [r for r in valid if r["status"] == "YES" and r["verified"]]
            capped = [r for r in valid if (r.get("search") or {}).get("phase_lift_wide_skipped")]
            times = sorted(r["wall_s"] for r in yes)
            lines.append(f"{condition:10s} {profile:6s}: {len(yes)} of {len(valid)} solved"
                         f" (median {times[len(times) // 2] if times else '-'} s);"
                         f" {len(capped)} misses hit the spectral compute cap;"
                         f" generator rejected {len(rows) - len(valid)} draws")
    return lines


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        results = json.loads((HERE / "weak_spots_results.json").read_text(encoding="utf-8"))
    else:
        results = run(tuple(sys.argv[1:]) or CONDITIONS)
    for line in summary(results):
        print(line)
