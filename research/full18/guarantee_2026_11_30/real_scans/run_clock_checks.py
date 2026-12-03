"""The measured scans without the assumed clock step, and the fourth scan with its missed rows counted.

No recorded clock exists for these scans and none can be obtained. run_real.py assumed one spot
every 0.4 s. This script removes the step from the assumptions. Rules fixed before the run:

E   Every even clock. The clock is the row number (t_k = k, exact in doubles) and the class is
    certified.NOTE with the motor limit replaced by half a turn per row. By the aliasing lemma
    (PROOFS.md, section 15, Lemma 27) a NO for this class is a NO for every clock with equal
    steps, whatever the step and whatever the speeds. For each scan: the answer at 10 um, the
    best possible match from both sides (solve_scan.bracket), and the proof of NO once more in
    airtight mode. Criterion: for each of the three scans without dropped samples the airtight NO
    is reached at a tolerance of at least nine tenths of the one proved with the 0.4 s clock
    (76.30, 98.48 and 137.71 um).

M   Missed rows counted. A step between consecutive spots longer than 2.2 times the median step
    of the scan is read as one missed row: the clock index jumps by two there. The rule is applied
    to all four scans; a scan it changes is run again as in E. (The aliasing lemma also holds for
    such a clock, because its times are whole multiples of one step.) Reported as it comes out.

Other settings as in run_real.py: first copy of each series, first 16 rows left out, effort 10,
240 s for one run of the ordinary solver.

    python -B run_clock_checks.py [E] [M]

Single thread, below normal priority. Results: real_clock_checks.json; log on standard output.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import certified                                                  # noqa: E402
import solve_scan                                                 # noqa: E402
from run_real import EFFORT, SCANS, SECONDS, SKIP                 # noqa: E402

FREE = dict(certified.NOTE, f_cap=0.5)        # half a turn per row with the clock t_k = k
MOTOR = 25.0                                  # degrees per second: the limit of the mount
LONG_STEP = 2.2                               # times the median step: read as one missed row


def one(tag, name, times, spots, extra):
    print("\n%s %s: %d spots, clock index %d to %d" % (tag, name, len(times), int(times[0]), int(times[-1])), flush=True)
    start = time.perf_counter()
    first = solve_scan.answer(times, spots, 0.010, FREE, EFFORT, SECONDS)
    print("   tolerance 10 um: %s (%.1f s)" % (first["status"], first["seconds"]), flush=True)
    best = solve_scan.bracket(times, spots, FREE, EFFORT, say=lambda line: print(line, flush=True), seconds=SECONDS, airtight_check=True)
    entry = dict(extra, spots=int(len(times)), at_10_um=first["status"], lo_mm=best["lo_mm"], hi_mm=best["hi_mm"],
                 airtight_no_mm=best.get("airtight_no_mm"), tried=best["tried"], seconds=time.perf_counter() - start)
    if best["fit"] is not None:
        th = np.array(best["fit"]["native"])
        per_row = [float(v) for v in 360 * th[0:3]]
        moving = sorted((v for v in per_row if v != 0), key=abs)
        entry.update(chart=best["fit"]["chart"], native=best["fit"]["native"], tc=best["fit"]["tc"], degrees_per_row=per_row,
                     speed_ratio_found=float(moving[1] / moving[0]), smallest_step_within_motor_limit_s=float(abs(moving[1]) / MOTOR))
        print("   FOUND within %.2f um; PROVED for every such clock: none within %.2f um (airtight: %s um); speed ratio %.4f; "
              "the setting found is within the motor limit for steps of %.3f s or more; %.0f s in all"
              % (1000 * best["hi_mm"], 1000 * best["lo_mm"], "%.2f" % (1000 * best["airtight_no_mm"]) if best.get("airtight_no_mm") else "no answer",
                 entry["speed_ratio_found"], entry["smallest_step_within_motor_limit_s"], entry["seconds"]), flush=True)
    return entry


def main(parts):
    out_path = HERE / "real_clock_checks.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    print("class:", solve_scan.describe(FREE), flush=True)
    for name, (rows, ratio) in SCANS.items():
        times, spots, note = solve_scan.load_scan(HERE / f"thorlabs_fig10_{name}.csv", dt=1.0, rows="0:%d" % rows, skip=SKIP)
        step = np.hypot(*np.diff(spots, axis=0).T)
        long_rows = np.flatnonzero(step > LONG_STEP * np.median(step))
        if "E" in parts:
            results["E " + name] = one("E", name, times, spots, dict(ratio_in_note=ratio))
            out_path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        if "M" in parts:
            flagged = [int(times[i]) for i in long_rows]
            print("\nM %s: steps longer than %.1f times the median (%.3f mm) after rows %s" % (name, LONG_STEP, np.median(step), flagged), flush=True)
            if len(long_rows):
                shifted = times.copy()
                for i in long_rows:
                    shifted[i + 1:] += 1.0
                results["M " + name] = one("M", name, shifted, spots, dict(ratio_in_note=ratio, missed_after_rows=flagged))
            else:
                results["M " + name] = dict(missed_after_rows=[])
            out_path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["E", "M"])
