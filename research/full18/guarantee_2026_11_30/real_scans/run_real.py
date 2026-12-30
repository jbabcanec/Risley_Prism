"""The certified solver on the four measured scans of the Thorlabs application note.

Protocol, fixed before the first run of the certified solver on these scans (the reasons are in
README.md of this folder):

    positions   as extracted by extract_thorlabs.py; where the figure stores a series twice, the
                first copy
    clock       the note prints no times: row k gets the time k * 0.4 s
    start-up    the first 16 rows of every scan are left out (the motors start from rest)
    class       certified.NOTE: two PS810 wedges and one flat plate, gap 0.5 to 12 mm, screen 20
                to 80 mm, the other ranges as in the simulated two-wedge runs
    questions   (1) is there a setting within 10 um, the tolerance of all simulated runs;
                (2) the best possible match, bracketed from both sides (solve_scan.bracket);
                (3) the proof of NO at the largest tolerance where the ordinary solver answered
                    NO, once more in airtight mode (airtight_joint)
    limits      effort 10; one solver run may take 240 s (airtight: 960 s), then its answer is
                OUT. The limits decide only when the solver gives up; no proof depends on them.

    python -B run_real.py [name ...]

Single thread, below normal priority. Results: real_results.json; log on standard output.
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

DT = 0.4
SKIP = 16
EFFORT = 10
SECONDS = 240.0
SCANS = {                       # name: (rows of the first copy, speed ratio printed in the note)
    "limacon_1_2": (144, "1 and 2"),
    "trifolium_1_m2": (144, "1 and -2"),
    "rose_1_m10": (720, "1 and -10"),
    "rose_1_10": (719, "1 and 10"),
}


def main(names):
    out_path = HERE / "real_results.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    cls = dict(certified.NOTE)
    print("class:", solve_scan.describe(cls), flush=True)
    for name in names:
        rows, ratio = SCANS[name]
        times, spots, note = solve_scan.load_scan(HERE / f"thorlabs_fig10_{name}.csv", dt=DT, rows="0:%d" % rows, skip=SKIP)
        print("\n%s: %d spots (rows %d to %d), relative speeds in the note: %s" % (name, len(times), note["first_row"], note["last_row"], ratio), flush=True)
        start = time.perf_counter()
        first = solve_scan.answer(times, spots, 0.010, cls, EFFORT, SECONDS)
        print("   tolerance 10 um: %s (%.1f s)%s" % (first["status"], first["seconds"], "" if first["status"] in ("YES", "NO") else " " + str(first.get("reason"))), flush=True)
        best = solve_scan.bracket(times, spots, cls, EFFORT, say=lambda line: print(line, flush=True), seconds=SECONDS,
                                  airtight_check=True)
        entry = dict(spots=int(len(times)), rows=[note["first_row"], note["last_row"]], dt=DT, ratio_in_note=ratio,
                     at_10_um={k: first[k] for k in ("status", "seconds", "programs", "reason")},
                     lo_mm=best["lo_mm"], hi_mm=best["hi_mm"], airtight_no_mm=best.get("airtight_no_mm"), tried=best["tried"],
                     seconds=time.perf_counter() - start)
        if best["fit"] is not None:
            fit = best["fit"]
            th = np.array(fit["native"])
            entry.update(chart=fit["chart"], native=fit["native"], tc=fit["tc"],
                         degrees_per_spot=[float(v) for v in th[0:3] * 360 * DT],
                         wedge_angles_deg=[float(v) for v in np.degrees(np.arctan(th[6:9]))])
            moving = [v for v in entry["degrees_per_spot"] if v != 0]
            slow, fast = sorted(moving, key=abs)
            entry["speed_ratio_found"] = float(fast / slow)
            print("   FOUND within %.2f um; PROVED none within %.2f um (airtight mode: none within %s um); speed ratio found %.4f; %.0f s in all"
                  % (1000 * best["hi_mm"], 1000 * best["lo_mm"],
                     "%.2f" % (1000 * best["airtight_no_mm"]) if best.get("airtight_no_mm") else "no answer",
                     entry["speed_ratio_found"], entry["seconds"]), flush=True)
            print("\n".join(solve_scan.setting_lines(fit["native"], fit["tc"], times[0], cls)), flush=True)
        else:
            print("   no setting found; PROVED none within %.2f um" % (1000 * best["lo_mm"]), flush=True)
        results[name] = entry
        out_path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(SCANS))
