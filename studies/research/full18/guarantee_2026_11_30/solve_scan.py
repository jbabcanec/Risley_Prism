"""One command: a scan file in, an answer out.

    python -B solve_scan.py SCAN.csv --class note --tol 0.010
    python -B solve_scan.py SCAN.csv --class note --best
    python -B solve_scan.py SCAN.csv --class bench --tol 0.010 --dt 0.0625 --skip 16

SCAN.csv has a header line. Columns are found by name: the time in seconds (t, t_s, time,
seconds), the spot in millimetres (x or x_mm, y or y_mm). A file without a time column needs
--dt: row k is then given the time k * dt (the row number is taken from a column named index, or
from the position in the file).

--tol MM    answer for this tolerance (mm, per coordinate); may be given several times
--best      bracket the best possible match: the smallest error for which a setting was found and
            checked, and the largest tolerance for which it is proved that no setting exists
--class     bench (three PS810 wedges), pair (two PS810 wedges, stock geometry), note (two PS810
            wedges close to the screen, see real_scans/README.md), wide and wide_pair (three or two
            PS810 wedges, gap 2 to 15 mm, screen 50 to 200 mm, source offset up to 5 mm), or a
            json file with the same keys
--skip N    leave out the first N rows (for example while the motors come up to speed)
--rows A:B  use rows A to B-1 only (counted before --skip)
--effort K  factor on the work limits of the solver (default 10). No proof depends on it.
--seconds S time limit for one run of the solver (default 240); a run that reaches it answers OUT
--airtight  decide in airtight mode (airtight_joint.py): every number of a proof of NO is
            bracketed between two doubles. With --best: the proof of NO at the largest tolerance
            where the ordinary solver answered NO is repeated in airtight mode.
--json F    write the full report to F

The solver reads the times, the spots, the tolerance and the class. Nothing else.

Answers:
    YES        a setting of the class was found, and the check in bracketed arithmetic confirms
               that it puts every spot within the tolerance (airtight.replay)
    NO         it is proved that no setting of the class does (PROOFS.md)
    UNDECIDED  the best possible error is bracketed, and the bracket contains the tolerance
    OUT        no claim
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
import argparse
import csv
from fractions import Fraction
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import airtight                                                   # noqa: E402
import airtight_joint                                             # noqa: E402
import certified                                                  # noqa: E402
import chart                                                      # noqa: E402
import joint                                                      # noqa: E402

CLASSES = dict(bench=certified.BENCH, pair=certified.PAIR, note=certified.NOTE, wide=certified.WIDE,
               wide_pair=certified.WIDE_PAIR)
TIME_NAMES = ("t", "t_s", "time", "time_s", "seconds")


def load_scan(path, dt=None, rows=None, skip=0):
    """(times, spots, note) from a csv file with a header line."""
    with open(path, newline="") as fh:
        table = list(csv.reader(fh))
    head = [h.strip().lower() for h in table[0]]
    body = np.array([[float(v) for v in row] for row in table[1:] if row], dtype=float)
    col = {name: k for k, name in enumerate(head)}
    xk = col.get("x_mm", col.get("x"))
    yk = col.get("y_mm", col.get("y"))
    if xk is None or yk is None:
        raise ValueError("the scan file needs columns x_mm and y_mm (or x and y)")
    tk = next((col[name] for name in TIME_NAMES if name in col), None)
    index = body[:, col["index"]] if "index" in col else np.arange(len(body), dtype=float)
    if tk is not None:
        times, clock = body[:, tk], "times from the file"
    elif dt is not None:
        times, clock = index * float(dt), "one spot every %g s (clock assumed: the file has no times)" % dt
    else:
        raise ValueError("the scan file has no time column; give --dt")
    first, last = 0, len(body)
    if rows:
        a, b = rows.split(":")
        first, last = int(a or 0), int(b or len(body))
    first += int(skip)
    keep = slice(first, last)
    spots = body[keep][:, [xk, yk]].copy()
    note = dict(file=str(path), rows_in_file=int(len(body)), first_row=int(first), last_row=int(last - 1), clock=clock)
    return times[keep].copy(), spots, note


def load_class(name):
    if name in CLASSES:
        return dict(CLASSES[name])
    with open(name) as fh:
        cls = json.load(fh)
    if "radii" in cls:
        cls["radii"] = {k: Fraction(str(v)) for k, v in cls["radii"].items()}
    return cls


def plain(cls):
    """The class as numbers and strings, for a json report."""
    return {k: ({a: str(b) for a, b in v.items()} if isinstance(v, dict) else float(v)) for k, v in cls.items()}


def describe(cls):
    wedges = int(cls.get("wedges", 3))
    deg = np.degrees(np.arctan([cls["r_lo"], cls["r_hi"]]))
    return ("%s PS810 wedges%s, wedge angle %.4f to %.4f deg, gap %g to %g mm, screen %g to %g mm, launch up to %.2f deg, "
            "source offset up to %g mm, speeds up to %.4f turns/s (%.1f deg/s)"
            % ("three" if wedges == 3 else "two", "" if wedges == 3 else " and one flat plate (any of the three places)",
               deg[0], deg[1], cls["g_lo"], cls["g_hi"], cls["d_lo"], cls["d_hi"], np.degrees(np.arctan(cls["t_max"])),
               cls["b_max"], cls["f_cap"], 360 * cls["f_cap"]))


def answer(times, spots, eps, cls, effort=10, seconds=None, airtight_mode=False):
    """One decision. A YES is reported only after the check in bracketed arithmetic.

    seconds: time limit of the run (the answer is then OUT). airtight_mode: the decision is made by
    airtight_joint.decide, where every number of a proof of NO is bracketed."""
    start = time.perf_counter()
    if airtight_mode:
        rep = airtight_joint.decide(times, spots, float(eps), cls, effort=effort, seconds=seconds)
    else:
        rep = joint.decide(times, spots, float(eps), cls, effort=effort, seconds=seconds)
    out = dict(tolerance_mm=float(eps), status=rep["status"], reason=rep.get("reason"), programs=int(rep.get("lps", 0)),
               stage=rep.get("stage"), attempts=rep.get("attempts"))
    if rep["status"] == "YES":
        clock = certified.Clock(times)
        point = np.asarray(rep["chart"], dtype=float)
        check = airtight.replay(times, spots, float(eps), point, cls)
        if not check["ok"]:
            point = airtight.interior(point, cls, clock)          # off the edge of the class by a relative 1e-9
            check = airtight.replay(times, spots, float(eps), point, cls)
        out["check"] = check
        if check["ok"]:
            out.update(chart=[float(v) for v in point], native=[float(v) for v in chart.to_native(point, clock.half, clock.tc)],
                       tc=float(rep["tc"]), error_mm=float(check["error_upper"]))
        else:
            out.update(status="OUT", reason="a proposed setting did not pass the check in bracketed arithmetic")
    elif rep["status"] == "UNDECIDED":
        out.update(error_lower_mm=rep.get("error_lower"), error_upper_mm=rep.get("error_upper"))
    out["seconds"] = time.perf_counter() - start
    return out


def improve(times, spots, cls, x, steps=8):
    """Heuristic: lower the largest error of a fit with a few linear programs around it. Returns a
    chart point of the class and its checked error, or None."""
    clock = certified.Clock(times)
    w_cap = 2 * np.pi * cls["f_cap"] * clock.half * (1 - 1e-12)
    q_in = cls["t_max"] / np.sqrt(1 + 2 * cls["t_max"] ** 2)
    x = np.asarray(x, dtype=float)
    wedge = np.hypot(x[3:6], x[6:9]) > 0
    width = np.r_[np.full(3, 0.02), np.full(6, 0.1), 0.1, 0.1, 2 * q_in, 2 * q_in, 2.0, 8.0]
    width[0:3], width[3:6], width[6:9] = width[0:3] * wedge, width[3:6] * wedge, width[6:9] * wedge
    top = np.r_[np.full(3, w_cap), np.full(8, np.inf), q_in, q_in, cls["g_hi"], cls["d_hi"]]
    bottom = np.r_[np.full(3, -w_cap), np.full(8, -np.inf), -q_in, -q_in, cls["g_lo"], cls["d_lo"]]
    best, best_err = None, np.inf
    for scale in (1.0, 0.3, 0.1):
        home = certified.Region(np.maximum(x - scale * width, bottom), np.minimum(x + scale * width, top))
        try:
            point, _ = certified.polish(x, home, clock.tau, spots, 0.0, cls, clock, steps=steps)
        except ArithmeticError:
            continue
        if point is None:
            continue
        point = airtight.interior(point, cls, clock)
        check = airtight.replay(times, spots, np.inf, point, cls)
        if check["ok"] and check["error_upper"] < best_err:
            best, best_err = point, check["error_upper"]
            x = point
    return (best, best_err) if best is not None else None


def direct(times, spots, cls, eps, cells=6):
    """Heuristic search for a fit, started from the cells that the first stage keeps at tolerance
    eps. Returns (status of the first stage, chart point or None, checked error). A point it returns
    is a setting of the class that passed the check in bracketed arithmetic; if it finds nothing,
    nothing is claimed. A first stage status NO is a proof that no setting fits within eps."""
    clock = certified.Clock(times)
    z = spots[:, 0] + 1j * spots[:, 1]
    stage = joint.Joint(clock, z, float(eps), cls)
    certified.DEADLINE = time.perf_counter() + 120.0
    try:
        status, found, info = stage.locate()
    except TimeoutError:
        return "OUT", None, None
    finally:
        certified.DEADLINE = None
    if status != "OK":
        return status, None, None
    keys, h, cen, rad = found["keys"], found["h"], found["centre"], found["radius"]
    wedges = stage.wedges
    slope = chart.KAPPA0 * 0.5 * (cls["r_lo"] + cls["r_hi"])
    # starting cells: those whose speeds explain the data best with a constant and one circle per wedge
    tau = clock.tau
    misfit = np.empty(len(keys))
    for c in range(len(keys)):
        basis = np.column_stack([np.ones(len(tau))] + [np.exp(1j * keys[c, i] * h * tau) for i in range(wedges)])
        misfit[c] = np.linalg.norm(z - basis @ np.linalg.lstsq(basis, z, rcond=None)[0])
    order = np.argsort(misfit)[:cells]
    rough = []
    for c in order:
        for perm in itertools.permutations(range(3), wedges):
            x = np.zeros(15)
            lever = {}
            for i, slot in enumerate(perm):
                x[slot] = keys[c, i] * h
                x[3 + slot], x[6 + slot] = cen[c, 1 + i].real, cen[c, 1 + i].imag
                lever[slot] = abs(cen[c, 1 + i]) / slope
            # gap and distance that give the tones their sizes: lever_s = d + DOWN_s (g + 3/n)
            rows = np.array([[chart.DOWN[s], 1.0] for s in perm])
            sol = np.linalg.lstsq(rows, np.array([lever[s] for s in perm]), rcond=None)[0]
            if np.linalg.matrix_rank(rows) < 2:
                sol = np.array([0.5 * (cls["g_lo"] + cls["g_hi"]) + 3 / chart.N, lever[perm[0]] - chart.DOWN[perm[0]] * (0.5 * (cls["g_lo"] + cls["g_hi"]) + 3 / chart.N)])
            x[13] = float(np.clip(sol[0] - 3 / chart.N, cls["g_lo"], cls["g_hi"]))
            x[14] = float(np.clip(sol[1], cls["d_lo"], cls["d_hi"]))
            x[9], x[10] = cen[c, 0].real, cen[c, 0].imag
            try:
                point, err, _ = joint.quick_fit(x, clock, spots, 10.0, cls)
            except (ArithmeticError, np.linalg.LinAlgError):
                continue
            if point is not None:
                rough.append((float(err), len(rough), point))
    best, best_err = None, np.inf
    for err, _, point in sorted(rough)[:3]:
        better = improve(times, spots, cls, point)
        if better is not None and better[1] < best_err:
            best, best_err = better
    return status, best, (best_err if best is not None else None)


def bracket(times, spots, cls, effort=10, start=0.010, top=2.0, say=print, seconds=240.0, airtight_check=False):
    """The best possible match, from both sides.

    1. The first stage alone is run at 10, 20, 40, ... um. While it answers NO, that is a proof
       for that tolerance. As soon as it keeps some cells, a direct search from those cells looks
       for a setting; its error, checked in bracketed arithmetic, is the upper end hi. The ladder
       stops when the next tolerance would exceed that error.
    2. The full solver is run just below hi, then further below, until it proves NO. A better
       setting found on the way lowers hi.
    Returns hi_mm with the setting (fit), lo_mm (largest tolerance with a proof of NO), and every
    step taken."""
    tried = []
    clock = certified.Clock(times)
    lo, hi, fit = 0.0, None, None

    def note(eps, status, seconds, error=None, how="solver", programs=None, reason=None):
        tried.append(dict(tolerance_mm=float(eps), status=status, seconds=float(seconds), how=how, programs=programs, reason=reason,
                          **({"error_mm": float(error)} if error is not None else {})))
        say("   tolerance %8.2f um: %-9s %s(%s, %.1f s)" % (1000 * eps, status, "error of the setting found %.2f um  " % (1000 * error)
                                                             if error is not None else "", how, seconds))

    def accept(point, error):
        nonlocal hi, fit
        if hi is None or error < hi:
            hi = float(error)
            fit = dict(chart=[float(v) for v in point], native=[float(v) for v in chart.to_native(point, clock.half, clock.tc)],
                       tc=float(clock.tc), error_mm=float(error))

    def run(eps):
        nonlocal lo
        res = answer(times, spots, eps, cls, effort, seconds)
        note(eps, res["status"], res["seconds"], res.get("error_mm"), "solver", res["programs"], res.get("reason"))
        if res["status"] == "YES":
            accept(np.array(res["chart"]), res["error_mm"])
            better = improve(times, spots, cls, res["chart"])
            if better is not None:
                accept(*better)
        elif res["status"] == "NO":
            lo = max(lo, eps)
        elif res["status"] == "UNDECIDED" and res.get("error_lower_mm") is not None:
            # Theorem 3 (b): every setting of the class is off by at least this much
            if res["error_lower_mm"] > lo:
                lo = float(res["error_lower_mm"])
                tried[-1]["error_lower_mm"] = lo
                say("        proved on the way: no setting within %.2f um" % (1000 * lo))
        return res

    eps = start
    while (hi is None or hi > eps) and eps <= top:
        begin = time.perf_counter()
        status, point, error = direct(times, spots, cls, eps)
        if status == "NO":
            lo = max(lo, eps)
            note(eps, "NO", time.perf_counter() - begin, how="first stage")
        elif point is not None:
            accept(point, error)
            note(eps, "FIT", time.perf_counter() - begin, error, how="direct search")
        else:
            note(eps, "no fit", time.perf_counter() - begin, how="direct search")
            if hi is None:
                run(eps)
        eps *= 2
    if hi is None:
        return dict(lo_mm=lo, hi_mm=None, fit=None, tried=tried)
    drop = 0.005
    while hi * (1 - drop) > lo * 1.001 and drop < 0.9:
        before = hi
        res = run(hi * (1 - drop))
        if res["status"] == "NO":
            break
        timed_out = res["status"] == "OUT" and "time limit" in str(res.get("reason"))
        drop = 0.005 if hi < before else (4 if timed_out else 2) * drop
    out = dict(lo_mm=lo, hi_mm=hi, fit=fit, tried=tried)
    if airtight_check and lo > 0:
        # the proof of NO once more, with every number bracketed (airtight_joint), at the largest
        # tolerance for which the ordinary solver itself answered NO
        proved = max((t["tolerance_mm"] for t in tried if t["status"] == "NO"), default=None)
        if proved is not None:
            res = answer(times, spots, proved, cls, effort, 4 * seconds, airtight_mode=True)
            note(proved, res["status"], res["seconds"], res.get("error_mm"), "airtight solver", res["programs"], res.get("reason"))
            out["airtight_no_mm"] = float(proved) if res["status"] == "NO" else None
    return out


def setting_lines(native, tc, t0, cls):
    """The 18 numbers of a setting in words. native: chart.to_native; tc: time the rotor angles refer to."""
    th = np.asarray(native, dtype=float)
    lines = []
    for j in range(3):
        if th[6 + j] == 0:
            lines.append("   element %d: flat plate" % (j + 1))
            continue
        angle0 = np.degrees(th[3 + j] - 2 * np.pi * th[j] * (tc - t0))
        angle0 = (angle0 + 180) % 360 - 180
        lines.append("   element %d: wedge angle %.4f deg, glass index %.5f, speed %+.5f turns/s (%+.3f deg/s), rotor angle at the first spot %+.2f deg"
                     % (j + 1, np.degrees(np.arctan(th[6 + j])), chart.N, th[j], 360 * th[j], angle0))
    lines.append("   launch slopes %+.5f, %+.5f (%.3f and %.3f deg); source offset %+.3f, %+.3f mm"
                 % (th[9], th[10], np.degrees(np.arctan(th[9])), np.degrees(np.arctan(th[10])), th[11], th[12]))
    lines.append("   gap between elements %.3f mm; last element to screen %.3f mm" % (th[13], th[14]))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="Certified yes or no for a timed scan.")
    ap.add_argument("scan")
    ap.add_argument("--class", dest="cls", default="bench")
    ap.add_argument("--tol", type=float, action="append", default=[])
    ap.add_argument("--best", action="store_true")
    ap.add_argument("--dt", type=float)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--rows")
    ap.add_argument("--effort", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=240.0)
    ap.add_argument("--airtight", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass
    times, spots, note = load_scan(args.scan, args.dt, args.rows, args.skip)
    cls = load_class(args.cls)
    print("Scan    %s: %d spots (rows %d to %d of %d), %s" % (Path(args.scan).name, len(times), note["first_row"], note["last_row"],
                                                                note["rows_in_file"], note["clock"]))
    print("Class   %s: %s" % (args.cls, describe(cls)))
    report = dict(scan=note, spots=int(len(times)), class_name=args.cls, class_ranges=plain(cls),
                  effort=args.effort, answers=[])
    for eps in args.tol or ([] if args.best else [0.010]):
        res = answer(times, spots, eps, cls, args.effort, args.seconds, airtight_mode=args.airtight)
        report["answers"].append(res)
        if res["status"] == "YES":
            print("Tolerance %.2f um: YES. A setting of the class puts every spot within %.2f um (checked in bracketed arithmetic). %.1f s"
                  % (1000 * eps, 1000 * res["error_mm"], res["seconds"]))
            print("\n".join(setting_lines(res["native"], res["tc"], times[0], cls)))
        elif res["status"] == "NO":
            print("Tolerance %.2f um: NO. It is proved that no setting of the class puts every spot within %.2f um. %.1f s"
                  % (1000 * eps, 1000 * eps, res["seconds"]))
        elif res["status"] == "UNDECIDED":
            print("Tolerance %.2f um: UNDECIDED. Every setting of the class is off by at least %.2f um somewhere; one was found that is off by %.2f um. %.1f s"
                  % (1000 * eps, 1000 * (res["error_lower_mm"] or 0), 1000 * (res["error_upper_mm"] or float("nan")), res["seconds"]))
        else:
            print("Tolerance %.2f um: OUT, no claim (%s). %.1f s" % (1000 * eps, res.get("reason"), res["seconds"]))
    if args.best:
        print("Best possible match (each line is one run of the solver):")
        found = bracket(times, spots, cls, args.effort, seconds=args.seconds, airtight_check=args.airtight)
        report["best"] = found
        if found["hi_mm"] is None:
            print("   no setting found up to 2 mm; proved: none within %.2f um" % (1000 * found["lo_mm"]))
        else:
            print("Found:  a setting of the class that puts every spot within %.2f um (checked in bracketed arithmetic)" % (1000 * found["hi_mm"]))
            print("Proved: no setting of the class puts every spot within %.2f um" % (1000 * found["lo_mm"]))
            print("\n".join(setting_lines(found["fit"]["native"], found["fit"]["tc"], times[0], cls)))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n",
                                   encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
