"""Blind test of finder.py on random setups from the whole original prior.

The scans are those of baseline.py for the same seed (same draws, same errors). The finder gets
the 200 spots and the tolerance 10 um. Nothing else. A setting counts only if the exact checker
accepts it. The truth is used afterwards, to see how far the setting found is from the setup
that made the scan.

    python -B run_finder.py [seed] [count]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
import finder                                            # noqa: E402
from diagnose import scans                               # noqa: E402


def same_setup(found, native):
    """Largest differences between the setting found and the setup that made the scan."""
    f = found["scanner_native_approximate"]
    speeds, wedges = np.array(f["rotor_speeds_Hz"]), np.array(f["wedge_angles_degrees"])
    return dict(speed=float(np.max(abs(speeds - native[:3]))),
                wedge_deg=float(np.max(abs(wedges - native[3:6]))),
                start_deg=float(np.max(abs(np.array(f["initial_phases_degrees"]) - native[6:9]))),
                glass=float(np.max(abs(np.array(f["glass_indices"]) - native[9:12]))),
                distance_mm=float(abs(f["screen_distance"] - native[12])),
                gap_mm=float(abs(f["common_gap"] - native[13])),
                tilt_deg=float(np.max(abs(np.array(f["beam_angles_degrees"]) - native[14:16]))),
                offset_mm=float(np.max(abs(np.array(f["source_xy"]) - native[16:18]))))


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261201
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    rows, solved = [], 0
    out_file = HERE / f"finder_results_{seed}.json"
    for index, native, x, data in scans(seed, count):
        answer, report = finder.recover(data)
        row = dict(index=index, truth=native.tolist(), solved=answer is not None, seconds=report["seconds"],
                   tried=report["tried"], reader=report.get("reader"))
        if answer is not None:
            solved += 1
            row["found"] = answer["scanner_native_approximate"]
            row["max_error_um"] = 1000 * report["max_error_mm"]
            row["difference"] = same_setup(answer, native)
        rows.append(row)
        diff = row.get("difference")
        print("scan %2d  %s  %4.0f s  %s" % (
            index, "RECOVERED" if answer is not None else "missed   ", report["seconds"],
            ("worst spot %.1f um; off the true setup by: wedge %.3f deg, glass %.4f, tilt %.3f deg, distance %.2f mm"
             % (row["max_error_um"], diff["wedge_deg"], diff["glass"], diff["tilt_deg"], diff["distance_mm"])) if diff
            else "speeds tried: " + "; ".join(str(t["speeds"]) for t in report["tried"])), flush=True)
        out_file.write_text(json.dumps(dict(seed=seed, count=count, rows=rows), indent=1), encoding="utf-8")
    print("DONE seed %d: %d of %d recovered and exactly checked" % (seed, solved, count), flush=True)


if __name__ == "__main__":
    main()
