"""The same blind test with the start angle of every wedge free (any orientation).

The original prior limits the start angle of each wedge to +-18 degrees. A real recording can
begin with the wedges at any angle. Here the start angle is uniform over +-90 degrees, which
with the sign of the wedge angle covers every orientation. Everything else is drawn over the
whole original prior as in baseline.py.

The exact checker enforces the original prior and cannot be used here. A setting counts if its
largest error in double precision is at most 9.9 um (tolerance 10) and the beam passes all three
wedges at every exposure. That is a weaker check than in run_finder.py and is reported as such.

    python -B full_turn_check.py [seed] [count]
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
import blind_fit                                         # noqa: E402

NOISE = 5


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261204
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    blind_fit.LOW[6:9] = -np.pi / 2 - 0.02               # the fit may use any start angle
    blind_fit.HIGH[6:9] = np.pi / 2 + 0.02
    rng = np.random.default_rng(seed)
    rows, made, solved, no_light = [], 0, 0, 0
    while made < count:
        native = np.r_[rng.uniform(-3.5, 3.5, 3), rng.uniform(-18, 18, 3), rng.uniform(-90, 90, 3), rng.uniform(1.3, 1.8, 3),
                       rng.uniform(50, 200), rng.uniform(2, 15), rng.uniform(-25, 25, 2), rng.uniform(-5, 5, 2)]
        x = native.copy()
        x[3:6] = np.tan(np.deg2rad(native[3:6]))
        x[6:9] = np.deg2rad(native[6:9])
        x[14:16] = np.tan(np.deg2rad(native[14:16]))
        screen, physical = blind_fit.forward_batch(x[None, :], check_physical=True)
        if not physical[0] or not np.isfinite(screen).all():
            no_light += 1
            continue
        spots = screen[:, 0].reshape(200, 2)
        data = (np.round(spots * 1000) + rng.integers(-NOISE, NOISE + 1, spots.shape)) / 1000
        answer, report = finder.recover(data, exact=False)
        row = dict(index=made, truth=native.tolist(), solved=answer is not None, seconds=report["seconds"], reader=report.get("reader"))
        if answer is not None:
            solved += 1
            found = np.array(answer["x"])
            _, ok = blind_fit.forward_batch(found[None, :], check_physical=True)
            row["light_passes"] = bool(ok[0])
            row["max_error_um"] = 1000 * report["max_error_mm"]
            row["wedge_off_deg"] = float(np.max(abs(np.degrees(np.arctan(found[3:6])) - native[3:6])))
            row["glass_off"] = float(np.max(abs(found[9:12] - native[9:12])))
        rows.append(row)
        made += 1
        print("scan %2d  start angles %4.0f %4.0f %4.0f deg  %s  %3.0f s%s" % (
            row["index"], *native[6:9], "RECOVERED" if row["solved"] else "missed   ", row["seconds"],
            ("  worst spot %.1f um, wedge off %.3f deg, glass off %.4f" % (row["max_error_um"], row["wedge_off_deg"], row["glass_off"]))
            if row["solved"] else ""), flush=True)
        (HERE / f"full_turn_results_{seed}.json").write_text(json.dumps(dict(seed=seed, no_light=no_light, rows=rows), indent=1), encoding="utf-8")
    print("DONE free start angles, seed %d: %d of %d recovered (double precision check); %d draws gave no light"
          % (seed, solved, made, no_light), flush=True)


if __name__ == "__main__":
    main()
