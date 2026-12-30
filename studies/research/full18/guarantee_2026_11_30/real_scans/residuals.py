"""Residuals of the settings found for the measured scans (the settings stored in real_results.json).

For every spot: measured position minus the position of the setting found at that row. The
residual is split into the part along the path of the setting (its tangent at that time) and the
part across it. Writes real_residuals.json and prints one line per scan.

    python -B residuals.py
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import certified                                                  # noqa: E402
import chart                                                      # noqa: E402
import solve_scan                                                 # noqa: E402


def rms(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


def main():
    real = json.loads((HERE / "real_results.json").read_text(encoding="utf-8"))
    out = {}
    for name, entry in real.items():
        times, spots, _ = solve_scan.load_scan(HERE / f"thorlabs_fig10_{name}.csv", dt=entry["dt"],
                                               rows="0:%d" % (entry["rows"][1] + 1), skip=entry["rows"][0])
        clock = certified.Clock(times)
        x = np.array(entry["chart"])
        res = spots - chart.trace(x, clock.tau)
        step = 1e-5
        tangent = chart.trace(x, clock.tau + step) - chart.trace(x, clock.tau - step)
        tangent = tangent / np.linalg.norm(tangent, axis=1)[:, None]
        along = np.sum(res * tangent, axis=1)
        across = res[:, 1] * tangent[:, 0] - res[:, 0] * tangent[:, 1]
        assert np.allclose(along ** 2 + across ** 2, np.sum(res ** 2, axis=1))
        out[name] = dict(spots=len(times), largest_um=1000 * float(np.max(abs(res))), stored_hi_um=1000 * entry["hi_mm"],
                         rms_x_um=1000 * rms(res[:, 0]), rms_y_um=1000 * rms(res[:, 1]),
                         rms_along_um=1000 * rms(along), rms_across_um=1000 * rms(across))
        print("%-16s spots %4d  largest %6.1f um  rms x %5.1f  y %5.1f  along the path %5.1f  across %5.1f"
              % (name, len(times), out[name]["largest_um"], out[name]["rms_x_um"], out[name]["rms_y_um"],
                 out[name]["rms_along_um"], out[name]["rms_across_um"]))
    (HERE / "real_residuals.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
