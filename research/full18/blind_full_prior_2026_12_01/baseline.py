"""Blind recovery over the WHOLE original full18 prior: what the existing solver does today.

Nothing is supplied to the solver except the exposure times, the spots and the tolerance.
Rule fixed here before any scan was drawn. Every draw is kept.

One test
    1. Draw all 18 numbers uniformly over the whole original prior of the coupled model:
         speeds          -3.5 .. 3.5 turns per second (each of three)
         wedge angle     -18 .. 18 degrees (signed, each of three)
         start angle     -18 .. 18 degrees (each of three)
         glass index     1.3 .. 1.8 (each of three)
         screen distance 50 .. 200 mm, gap 2 .. 15 mm
         beam tilt       -25 .. 25 degrees (two components)
         beam offset     -5 .. 5 mm (two components)
       A draw whose beam does not get through all three wedges at every exposure is counted as
       "no light" and skipped (it has no scan).
    2. Trace 200 spots on the original clock (20 per second), round to 1 um, add a bounded error
       of up to 5 um to each coordinate.
    3. Run the public command with no profile:  solve_workpiece.py SCAN --yes-only --fit-seconds S
       then  --verify  on a YES.  Tolerance 10 um per coordinate.
    4. Count: a verified setting with all 18 numbers, or nothing.

    python -B baseline.py [count] [fit_seconds] [seed]

Single thread, below normal priority.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from fractions import Fraction as Q
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
sys.path.insert(0, str(FULL18 / "feasibility_2026_11_18"))
import blind_fit                                         # noqa: E402

SOLVER = FULL18 / "feasibility_2026_11_18" / "solve_workpiece.py"
ENV = os.environ | {k: "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS")}
EPS = Q(1, 100)
NOISE = 5
NAMES = ["f1", "f2", "f3", "wedge1_deg", "wedge2_deg", "wedge3_deg", "start1_deg", "start2_deg", "start3_deg",
         "n1", "n2", "n3", "d", "g", "tilt_x_deg", "tilt_y_deg", "off_x", "off_y"]


def draw(rng):
    """Native draw (degrees where an angle), and the vector in the units of blind_fit."""
    native = np.r_[rng.uniform(-3.5, 3.5, 3), rng.uniform(-18, 18, 3), rng.uniform(-18, 18, 3), rng.uniform(1.3, 1.8, 3),
                   rng.uniform(50, 200), rng.uniform(2, 15), rng.uniform(-25, 25, 2), rng.uniform(-5, 5, 2)]
    x = native.copy()
    x[3:6] = np.tan(np.deg2rad(native[3:6]))
    x[6:9] = np.deg2rad(native[6:9])
    x[14:16] = np.tan(np.deg2rad(native[14:16]))
    return native, x


def solve(scan_path, out_path, fit_seconds):
    """The existing finder for the original prior, in this process.

    (The command line switch --yes-only only tries bench settings with stock wedges, so it is
    not the right baseline. solve_workpiece.bounded_solve is the stage that searches the whole
    original prior: signed spectrum and coupled fit, matrix pencil and profiled fit, synchronous
    rotor fit. A YES from it has passed the exact check of witness.check.)
    """
    import solve_workpiece
    record = json.loads(scan_path.read_text(encoding="utf-8"))
    pairs = [(Q(a), Q(b)) for a, b in record["observations"]]
    start = time.perf_counter()
    try:
        answer = solve_workpiece.bounded_solve(pairs, EPS)
    except Exception as exc:                              # keep the batch going, record what happened
        return dict(status="ERROR", wall_s=round(time.perf_counter() - start, 1), verified=False, detail=repr(exc)[:300])
    wall = round(time.perf_counter() - start, 1)
    status = answer.get("status")
    row = dict(status="YES" if status == "YES" else "NO_SETTING_FOUND", wall_s=wall, verified=status == "YES")
    if status == "YES":
        row["method"] = answer.get("search_method")
    else:
        row["attempts"] = answer.get("attempts")
    return row


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    fit_seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261201
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    rng = np.random.default_rng(seed)
    out_file = HERE / f"baseline_results_{seed}.json"
    rows, no_light, made = [], 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        while made < count:
            native, x = draw(rng)
            screen, physical = blind_fit.forward_batch(x[None, :], check_physical=True)
            if not physical[0] or not np.isfinite(screen).all():
                no_light += 1
                rows.append(dict(index=None, status="NO_LIGHT", truth=dict(zip(NAMES, map(float, native)))))
                continue
            spots = screen[:, 0].reshape(200, 2)
            noisy = np.round(spots * 1000) + rng.integers(-NOISE, NOISE + 1, spots.shape)
            record = {"timestamps": [str(Q(k, 20)) for k in range(200)],
                      "observations": [[str(Q(int(a), 1000)), str(Q(int(b), 1000))] for a, b in noisy],
                      "epsilon": str(EPS)}
            scan_path, out_path = tmp / "scan.json", tmp / "answer.json"
            scan_path.write_text(json.dumps(record), encoding="utf-8")
            if out_path.exists():
                out_path.unlink()
            row = dict(index=made, truth=dict(zip(NAMES, map(float, native))),
                       span_mm=float(np.max(np.ptp(spots, axis=0))), **solve(scan_path, out_path, fit_seconds))
            rows.append(row)
            made += 1
            print("scan %2d  wedges %5.1f %5.1f %5.1f deg  tilt %5.1f %5.1f deg  glass %.2f %.2f %.2f  ->  %s%s  %.0f s"
                  % (row["index"], *native[3:6], *native[14:16], *native[9:12], row["status"],
                     " (verified)" if row["verified"] else "", row["wall_s"]), flush=True)
            out_file.write_text(json.dumps(dict(seed=seed, fit_seconds=fit_seconds, eps_mm=float(EPS), noise_um=NOISE,
                                                no_light=no_light, rows=rows), indent=1), encoding="utf-8")
    solved = sum(r.get("verified", False) for r in rows)
    print("DONE: %d of %d scans recovered and verified; %d draws gave no light" % (solved, made, no_light), flush=True)


if __name__ == "__main__":
    main()
