"""Observation-only candidate discovery in a process with no truth-file reads."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
if "--local-deps" in sys.argv:
    sys.path.insert(0, str(ROOT / ".codex-deps"))
import numpy as np
import scipy
from risley_lattice.recover import recover18
from risley_lattice.decision_clock import assess_point_ideal
import risley_lattice.model as model


def forbidden(*args, **kwargs):
    raise RuntimeError("Generation/scoring helpers are unavailable in discovery")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--local-deps", action="store_true")
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError("Completed discovery output is not overwritten")
    raw = args.input.read_bytes()
    data = json.loads(raw)
    y = np.asarray(data["positions"], float)
    model.battery_cases = model.case_at = model.canon = forbidden
    files = ["solve.py", "spectral.py", "angles.py", "separable.py", "precision.py", "recover.py", "decision_clock.py"]
    hashes = {"risley_lattice/"+name:hashlib.sha256((ROOT / "risley_lattice" / name).read_bytes()).hexdigest()
              for name in files}
    start = time.perf_counter()
    result = recover18(y, eta=data["eta"], tolerance=data["tolerance"], certify=False)
    seconds = time.perf_counter() - start
    ideal = (assess_point_ideal(result["parameters"], y, eta=data["eta"])
             if result.get("parameters") is not None else None)
    report = dict(record_sha256=hashlib.sha256(raw).hexdigest(),
        record_path=str(args.input), inputs_read=[str(args.input)], truth_file_read=False,
        generation_helpers_disabled=True, physical_order_postprocessing=False,
        runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
        source_hashes_before_discovery=hashes, seconds=seconds,
        result=result, ideal_clock_point_check=ideal)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(route=result.get("route"), seconds=seconds,
                         ideal_clock_status=ideal["status"] if ideal else None,
                         output=str(args.output))), flush=True)
