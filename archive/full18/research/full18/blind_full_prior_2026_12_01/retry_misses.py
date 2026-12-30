"""The five failed realistic setups once more, with the current finder, printing every step.

    python -B retry_misses.py
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
import finder                                            # noqa: E402
import blind_fit                                         # noqa: E402
import realistic                                         # noqa: E402


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    realistic.use_realistic_ranges()
    for name, seed, glass in (("realistic_results_20261207.json", 20261207, False),
                              ("realistic_known_glass_results_20261209.json", 20261209, True)):
        rows = json.loads((HERE / name).read_text(encoding="utf-8"))["rows"]
        missed = {r["index"] for r in rows if not r["solved"]}
        for index, nat, x, data, _ in realistic.scans(seed, max(missed) + 1):
            if index not in missed:
                continue
            if glass:
                blind_fit.LOW[9:12], blind_fit.HIGH[9:12] = nat[9:12] - 1e-7, nat[9:12] + 1e-7
            else:
                blind_fit.LOW[9:12], blind_fit.HIGH[9:12] = 1.45 + 1e-9, 1.55 - 1e-9
            t0 = time.perf_counter()
            print("%s scan %d, true speeds %s" % ("glass given" if glass else "all unknown", index, np.round(np.sort(nat[:3]), 4).tolist()), flush=True)
            answer, report = finder.recover(data, checker=realistic.exact_check, seconds=300,
                                            say=lambda e: print("   %6.0f s  %-28s %s  best %s" % (
                                                time.perf_counter() - t0, e["reader"], e["speeds"],
                                                None if e["best_error_mm"] is None else round(e["best_error_mm"], 4)), flush=True))
            print("   -> %s in %.0f s" % ("RECOVERED" if answer else "missed", time.perf_counter() - t0), flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
