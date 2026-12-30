"""Numbers of the blind test, from the stored result files.

    python -B summary.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = (("speed", "speed (turns/s)"), ("wedge_deg", "wedge angle (deg)"), ("start_deg", "start angle (deg)"),
          ("glass", "glass index"), ("distance_mm", "screen distance (mm)"), ("gap_mm", "gap (mm)"),
          ("tilt_deg", "beam tilt (deg)"), ("offset_mm", "beam offset (mm)"))


def main():
    for seed, note in ((20261201, "used while building the finder"),
                       (20261202, "fresh when first run, 59 of 60; its one miss was then used to add the weak-wedge search; this is the first run"),
                       (20261203, "fresh, never seen before the run, finder frozen")):
        path = HERE / f"finder_results_{seed}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        solved = [r for r in rows if r["solved"]]
        secs = np.array([r["seconds"] for r in rows])
        print("seed %d (%s): recovered and exactly checked %d of %d" % (seed, note, len(solved), len(rows)))
        print("   time per scan: median %.0f s, nine in ten under %.0f s, slowest %.0f s" % (
            np.median(secs), np.quantile(secs, 0.9), secs.max()))
        print("   worst spot of the setting found: %.1f to %.1f um (tolerance 10)" % (
            min(r["max_error_um"] for r in solved), max(r["max_error_um"] for r in solved)))
        print("   how far the setting found is from the setup that made the scan (largest of its kind per scan):")
        for key, label in LABELS:
            v = np.array([r["difference"][key] for r in solved])
            print("      %-22s median %-9.4g nine in ten under %-9.4g worst %.4g" % (label, np.median(v), np.quantile(v, 0.9), v.max()))
        readers = {}
        for r in solved:
            readers[r["reader"]] = readers.get(r["reader"], 0) + 1
        print("   which speed reader led to the answer:", readers)
        base = HERE / f"baseline_results_{seed}.json"
        if base.exists():
            b = [r for r in json.loads(base.read_text(encoding="utf-8"))["rows"] if r.get("index") is not None]
            print("   the finder as it was before today, same scans: %d of %d" % (sum(r["verified"] for r in b), len(b)))
        for r in rows:
            if not r["solved"]:
                t = r["truth"]
                print("   MISSED scan %d: speeds %s, wedges %s deg, tilt %s deg, glass %s" % (
                    r["index"], np.round(t[:3], 3).tolist(), np.round(t[3:6], 1).tolist(), np.round(t[14:16], 1).tolist(),
                    np.round(t[9:12], 2).tolist()))


if __name__ == "__main__":
    main()
