"""Rerun every miss of weak_spots.py with the solver's spectral compute cap raised.

The fast search skips its wide-offset matched filter when an internal work estimate
exceeds 180,000,000 (clock_recovery_2026_11_19/offset_spectrum.py).  Every miss in
weak_spots_results.json reports that skip.  This script loads a copy of that module into
memory with the cap set to 3,000,000,000 and reruns the same scans in one process.
No file of the solver is changed on disk.  Each answer is verified by the stock verifier.

    python -B research/full18/realistic_batch_2026_11_24/cap_experiment.py
"""
import json
import os
from pathlib import Path
from random import Random
import sys
import time
import types

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
OLD, NEW = "fft_work > 180_000_000", "fft_work > 3_000_000_000"


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    source = (FULL18 / "clock_recovery_2026_11_19" / "offset_spectrum.py").read_text(encoding="utf-8")
    if OLD not in source:
        raise SystemExit("the cap is no longer written as expected in offset_spectrum.py")
    patched = types.ModuleType("offset_spectrum")
    exec(compile(source.replace(OLD, NEW), "offset_spectrum (cap raised in memory)", "exec"), patched.__dict__)
    sys.modules["offset_spectrum"] = patched
    sys.path.insert(0, str(HERE))
    import weak_spots as W
    import stock_search
    stock = W.stock
    rows = json.loads((HERE / "weak_spots_results.json").read_text(encoding="utf-8"))
    misses = [r for r in rows if r["status"] not in ("YES", "GENERATOR_REJECTED")]
    out = []
    for r in misses:
        p_index = 0 if r["profile"] == "pair" else 1
        desc, record = W.draw(r["condition"], r["profile"], Random(W.BASE_SEED[r["condition"]] + 1000 * p_index + r["draw"]))
        times, pairs, eps = stock.public.normalize(record["timestamps"], record["observations"], record["epsilon"])
        diag = {}
        start = time.perf_counter()
        result = stock_search.fast_yes(times, pairs, eps, r["profile"], diagnostics=diag)
        wall = time.perf_counter() - start
        verified = bool(result) and bool(stock.verify(times, pairs, eps, r["profile"], result))
        row = dict(condition=r["condition"], profile=r["profile"], draw=r["draw"], spots=desc["spots"], span_s=desc["span_s"],
                   work_estimate=diag.get("phase_lift_wide_fft_work"), solved_and_verified=verified, warm_seconds=round(wall, 2))
        out.append(row)
        print(row, flush=True)
    (HERE / "cap_experiment_results.json").write_text(json.dumps(out, indent=1) + chr(10), encoding="utf-8")
    print(sum(r["solved_and_verified"] for r in out), "of", len(out), "former misses solved with the cap raised;",
          "slowest", max(r["warm_seconds"] for r in out), "s")


if __name__ == "__main__":
    main()
