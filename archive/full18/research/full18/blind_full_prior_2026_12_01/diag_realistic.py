"""Why did the realistic runs miss? For each missed scan: were the true speeds among the speed
proposals, and does the optical fit succeed when it is handed the true speeds (and nothing else
from the truth)? Truth is used only to diagnose.

    python -B diag_realistic.py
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
import finder                                            # noqa: E402  (puts the November 18 folder on the path)
import blind_fit                                         # noqa: E402
import realistic                                         # noqa: E402

RUNS = (("realistic_results_20261207.json", 20261207, False), ("realistic_known_glass_results_20261209.json", 20261209, True))


def main():
    realistic.use_realistic_ranges()
    for name, seed, known_glass in RUNS:
        rows = json.loads((HERE / name).read_text(encoding="utf-8"))["rows"]
        missed = {r["index"] for r in rows if not r["solved"]}
        count = max(missed) + 1
        for index, nat, x, data, _ in realistic.scans(seed, count):
            if index not in missed:
                continue
            if known_glass:
                blind_fit.LOW[9:12], blind_fit.HIGH[9:12] = nat[9:12] - 1e-7, nat[9:12] + 1e-7
            else:
                blind_fit.LOW[9:12], blind_fit.HIGH[9:12] = 1.45 + 1e-9, 1.55 - 1e-9
            true = np.sort(nat[:3])
            z, props = finder.speed_proposals(data)
            near = [i for i, (_, s) in enumerate(props) if np.all(abs(np.sort(s) - true) < 0.005)]
            print("%s scan %d: speeds %s, wedges %s deg, tilt %s deg, glass %s" % (
                "glass given" if known_glass else "all unknown", index, np.round(true, 4).tolist(), np.round(nat[3:6], 1).tolist(),
                np.round(nat[14:16], 2).tolist(), np.round(nat[9:12], 3).tolist()))
            print("    %d proposals; the true speeds are proposal %s" % (len(props), near if near else "none"))
            for i, (reader, s) in enumerate(props[:5]):
                print("      %d %-30s %s" % (i, reader, np.round(np.sort(s), 4).tolist()))
            start = time.perf_counter()
            fitted, worst = finder.optical_fit(z, data.ravel(), nat[:3], 0.01)
            print("    optical fit handed the true speeds: %s, best largest error %.4f mm, %.0f s" % (
                "fit found" if fitted is not None else "no fit", worst if worst is not None else float("nan"), time.perf_counter() - start), flush=True)


if __name__ == "__main__":
    main()
