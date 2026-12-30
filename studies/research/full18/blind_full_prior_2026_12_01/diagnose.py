"""Why did the existing finder miss? Regenerates the scans of baseline.py (same seed, same draws)
and looks at the first step of the finder: reading the three wedge speeds off the scan.

    python -B diagnose.py [seed] [count]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "feasibility_2026_11_18"))
import blind_fit                                         # noqa: E402
import baseline                                          # noqa: E402


def scans(seed, count):
    """The accepted draws of baseline.py in order: (index, native, x, noisy data in mm)."""
    rng = np.random.default_rng(seed)
    made = 0
    while made < count:
        native, x = baseline.draw(rng)
        screen, physical = blind_fit.forward_batch(x[None, :], check_physical=True)
        if not physical[0] or not np.isfinite(screen).all():
            continue
        spots = screen[:, 0].reshape(200, 2)
        noisy = (np.round(spots * 1000) + rng.integers(-baseline.NOISE, baseline.NOISE + 1, spots.shape)) / 1000
        yield made, native, x, noisy
        made += 1


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261201
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    stored = json.loads((HERE / f"baseline_results_{seed}.json").read_text(encoding="utf-8"))
    status = {r["index"]: r["status"] for r in stored["rows"] if r.get("index") is not None}
    times = blind_fit.TIMES
    wrong_speed = 0
    for index, native, x, data in scans(seed, count):
        z = data[:, 0] + 1j * data[:, 1]
        true = native[:3]
        modes = blind_fit.spectrum(z)
        seeds = None if modes is None else np.sort(modes[1])
        # size of each wedge's own tone, and of everything else, from a fit at the true speeds
        basis = np.exp(2j * np.pi * times[:, None] * np.r_[0, true])
        w = np.linalg.lstsq(basis, z, rcond=None)[0]
        rest = z - basis @ w
        ok = seeds is not None and all(np.min(abs(seeds - f)) < 0.02 for f in true) and len(set(np.round(seeds, 3))) == 3
        gaps = [abs(true[i] - true[j]) for i in range(3) for j in range(i)] + [abs(f) for f in true]
        if status[index] != "YES":
            wrong_speed += not ok
            print("scan %2d  MISSED  speeds read %s  true %s  %s" % (
                index, "none" if seeds is None else np.round(seeds, 3).tolist(), np.round(np.sort(true), 3).tolist(),
                "speeds right" if ok else "SPEEDS WRONG"))
            print("          tone sizes (mm) %s   everything else, largest %.3f mm   closest two speeds %.3f turns/s" % (
                np.round(abs(w[1:]), 3).tolist(), float(np.max(abs(rest))), min(gaps)))
        elif not ok:
            print("scan %2d  solved although the speed reading differs: read %s true %s" % (
                index, None if seeds is None else np.round(seeds, 3).tolist(), np.round(np.sort(true), 3).tolist()))
    missed = sum(1 for v in status.values() if v != "YES")
    print("missed %d; in %d of them the speeds were read wrong" % (missed, wrong_speed))


if __name__ == "__main__":
    main()
