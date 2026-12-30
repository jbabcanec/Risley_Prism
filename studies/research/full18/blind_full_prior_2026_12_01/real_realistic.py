"""The finder on the four measured Thorlabs scans, with realistic ranges and nothing about the
optics supplied.

What the finder gets: the measured spots in recorded order. Nothing else: not the speed ratios,
not the wedge type, not the glass, not the distances, not which element is a plate.

Assumed, and stated in every report:
  * rows equally spaced in time (no clock was recorded); time = row number / 20 s. The step does
    not matter for the fit: a setting on one even clock is a setting on every even clock with the
    speeds scaled (Lemma 27 of guarantee_2026_11_30/PROOFS.md);
  * the first 16 rows left out (the mounts start from rest);
  * the model of the project: three elements, 3 mm thick, flat face first, source 6 mm before
    the first face, equal gaps. The bench has two wedges, the first one reversed, no plate.

Realistic ranges for this bench (search limits, not answers):
  glass 1.45 to 1.55; wedge angle 0 to 18 degrees; start angle any; beam tilt up to 2 degrees;
  beam offset up to 5 mm; gap 0.5 to 15 mm; screen 20 to 200 mm (the profiler sits close);
  speeds up to 3.5 turns per second on this clock (63 degrees per row).

Question: the best match (smallest largest coordinate error) the finder reaches, and the setting.
Compared with the stock-wedge class of November 30 (wedge fixed to the PS810 band, tilt 0.35
degrees), where the best matches found were 77.9, 102.6, 163.9 and 500.6 um.

    python -B real_realistic.py
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
import finder                                            # noqa: E402
import blind_fit                                         # noqa: E402

SCANS = HERE.parent / "guarantee_2026_11_30" / "real_scans"
NAMES = (("limacon_1_2", "limacon", 144, 77.86, 76.30), ("trifolium_1_m2", "trifolium", 144, 102.59, 98.48),
         ("rose_1_m10", "rose, 1 and -10", 720, 163.95, 137.71), ("rose_1_10", "rose, 1 and 10, dropped samples", 719, 500.59, 160.00))
SKIP = 16
STEP = 0.05
SECONDS = 420.0


def set_clock(count):
    times = np.arange(count) * STEP
    original = set_clock.original

    def forward_batch(parameters, check_physical=False, times=times):
        return original(parameters, check_physical, times)

    blind_fit.forward_batch = forward_batch
    blind_fit.TIMES = times
    finder.TIMES = times
    return times


set_clock.original = blind_fit.forward_batch


def set_ranges():
    rad = np.deg2rad
    blind_fit.LOW[0:3], blind_fit.HIGH[0:3] = -3.4999, 3.4999
    blind_fit.LOW[3:6], blind_fit.HIGH[3:6] = -np.tan(rad(18)) * (1 - 1e-9), np.tan(rad(18)) * (1 - 1e-9)
    blind_fit.LOW[6:9], blind_fit.HIGH[6:9] = -np.pi / 2 - 0.02, np.pi / 2 + 0.02
    blind_fit.LOW[9:12], blind_fit.HIGH[9:12] = 1.45 + 1e-9, 1.55 - 1e-9
    blind_fit.LOW[12], blind_fit.HIGH[12] = 20.0, 200.0
    blind_fit.LOW[13], blind_fit.HIGH[13] = 0.5, 15.0
    blind_fit.LOW[14:16], blind_fit.HIGH[14:16] = -np.tan(rad(2)) * (1 - 1e-9), np.tan(rad(2)) * (1 - 1e-9)
    blind_fit.LOW[16:18], blind_fit.HIGH[16:18] = -5.0, 5.0
    finder.NOMINAL = ((1.50, 40.0, 3.0), (1.50, 80.0, 6.0), (1.50, 150.0, 10.0), (1.47, 40.0, 1.0), (1.53, 60.0, 12.0))


def describe(x):
    wedge = np.degrees(np.arctan(abs(x[3:6])))
    turn = 360 * x[0:3] * STEP
    active = [j for j in range(3) if wedge[j] > 0.2]
    out = dict(wedge_deg=wedge.tolist(), turn_per_row_deg=turn.tolist(), glass=x[9:12].tolist(), screen_mm=float(x[12]), gap_mm=float(x[13]),
               tilt_deg=np.degrees(np.arctan(x[14:16])).tolist(), offset_mm=x[16:18].tolist(), active_elements=[j + 1 for j in active])
    if len(active) == 2:
        slow, fast = sorted((turn[active[0]], turn[active[1]]), key=abs)
        out["speed_ratio"] = float(fast / slow) if slow else None
    return out


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    set_ranges()
    results = {}
    for name, label, count, nov30_found, nov30_proved in NAMES:
        table = np.loadtxt(SCANS / f"thorlabs_fig10_{name}.csv", delimiter=",", skiprows=1)[:count]
        data = table[SKIP:, 1:3]
        set_clock(len(data))
        z = data[:, 0] + 1j * data[:, 1]
        target = data.ravel()
        start = time.perf_counter()
        best, tried = None, 0
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for reader, speeds in finder.proposal_stream(data, z, target):
                if time.perf_counter() - start > SECONDS:
                    break
                tried += 1
                # epsilon 0.05 mm: the largest error is pushed down by linear programs once it is under 1 mm
                x, worst = finder.optical_fit(z, target, speeds, 0.05, keep_best=True)
                if x is not None and (best is None or worst < best[0]):
                    best = (worst, x, reader)
                    print("   %-32s %5.0f s  best match so far %.1f um" % (label, time.perf_counter() - start, 1000 * worst), flush=True)
        row = dict(spots=int(len(data)), proposals_tried=tried, seconds=round(time.perf_counter() - start, 1),
                   nov30_stock_class_found_um=nov30_found, nov30_stock_class_proved_um=nov30_proved)
        if best is not None:
            resid = (target - blind_fit.forward(best[1])).reshape(-1, 2)
            row.update(found_um=1000 * best[0], rms_x_um=1000 * float(np.sqrt(np.mean(resid[:, 0] ** 2))),
                       rms_y_um=1000 * float(np.sqrt(np.mean(resid[:, 1] ** 2))), reader=best[2], setting=describe(best[1]), x=best[1].tolist())
        results[name] = row
        s = row.get("setting", {})
        print("%-32s best match %s um (Nov 30 stock class: %.1f found, %.1f proved); wedges %s deg; glass %s; screen %.1f gap %.2f mm; tilt %s deg; ratio %s"
              % (label, "%.1f" % row["found_um"] if "found_um" in row else "none", nov30_found, nov30_proved,
                 np.round(s.get("wedge_deg", []), 3).tolist(), np.round(s.get("glass", []), 3).tolist(), s.get("screen_mm", float("nan")),
                 s.get("gap_mm", float("nan")), np.round(s.get("tilt_deg", []), 3).tolist(),
                 None if s.get("speed_ratio") is None else round(s["speed_ratio"], 4)), flush=True)
        (HERE / "real_realistic_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
