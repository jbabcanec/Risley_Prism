"""How often is the set of three wedge speeds read correctly from a scan of the whole prior?

Compares the reader inside the existing finder (three largest FFT peaks) with the lattice reader
of risley_lattice (every line of the scan must be a whole-number combination of three speeds).
Truth is used only to score.

    python -B speed_readers.py [seed] [count]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "feasibility_2026_11_18"))
sys.path.insert(0, str(ROOT))
import blind_fit                                         # noqa: E402
from diagnose import scans                               # noqa: E402
from risley_lattice.spectral import extract_speeds       # noqa: E402


def right(read, true, tol=0.02):
    if read is None or len(read) != 3:
        return False
    read, true = np.sort(np.asarray(read, float)), np.sort(true)
    return bool(np.all(abs(read - true) < tol))


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261201
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    tally = dict(fft3=0, pencil=0, fft=0, either=0)
    spent = dict(pencil=0.0, fft=0.0)
    for index, native, x, data in scans(seed, count):
        true = native[:3]
        modes = blind_fit.spectrum(data[:, 0] + 1j * data[:, 1])
        ok = dict(fft3=modes is not None and right(modes[1], true))
        got = {}
        for frontend in ("pencil", "fft"):
            start = time.perf_counter()
            try:
                speeds, info = extract_speeds(data, 0.05, n_gen=3, frontend=frontend)
            except Exception as exc:                      # a reader that crashes has not read the speeds
                speeds = None
                got[frontend + "_error"] = repr(exc)[:80]
            spent[frontend] += time.perf_counter() - start
            got[frontend] = None if speeds is None else np.round(np.sort(speeds), 3).tolist()
            ok[frontend] = right(speeds, true)
        ok["either"] = ok["pencil"] or ok["fft"]
        for key in tally:
            tally[key] += ok[key]
        if not ok["either"] or not ok["fft3"]:
            print("scan %2d  true %s  top3 %s  pencil %s %s  fft %s %s" % (
                index, np.round(np.sort(true), 3).tolist(), "ok" if ok["fft3"] else "WRONG",
                "ok" if ok["pencil"] else "WRONG", got["pencil"], "ok" if ok["fft"] else "WRONG", got["fft"]), flush=True)
    print("speeds read right, of %d: three largest peaks %d, lattice (pencil) %d, lattice (fft) %d, either lattice %d"
          % (count, tally["fft3"], tally["pencil"], tally["fft"], tally["either"]))
    print("time per scan: pencil %.2f s, fft %.2f s" % (spent["pencil"] / count, spent["fft"] / count))


if __name__ == "__main__":
    main()
