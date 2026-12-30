"""Freeze one observation record; generation parameters stay in a separate file."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
from risley_lattice.model import battery_cases, vec2pat, LO, HI, NAMES


if __name__ == "__main__":
    record_path = HERE / "record.json"
    private = HERE / "generation_only"
    if record_path.exists() or (private / "truth.json").exists():
        raise FileExistsError("Frozen inputs are not overwritten")
    private.mkdir(parents=True, exist_ok=True)
    truth = battery_cases(n=1, seed=2026)[0]
    positions = vec2pat(truth, 200, 10.)
    record = dict(format="full18-observation-v1", model="independent_axis",
        clock="ideal_k_over_20", n_samples=200, positions=positions.tolist(),
        eta=1e-8, tolerance=.001, native_parameter_names=NAMES,
        prior_lower=LO.tolist(), prior_upper=HI.tolist(),
        input_semantics="JSON binary64 observations and allowances; exact rational k/20 clock")
    payload = json.dumps(record, indent=2).encode()
    record_path.write_bytes(payload)
    (private / "truth.json").write_text(json.dumps(dict(parameters=truth.tolist()), indent=2))
    files = [ROOT / "risley_lattice/model.py", ROOT / "reverse_problem_v2/core.py", Path(__file__)]
    manifest = dict(seed=2026, case_one_based=1, samples=200, nominal_sample_rate=20,
        generation_model="canonical independent-axis binary64 simulator",
        generation_ordering="standard battery generator only; no subsequent order sorting",
        purpose="truth generates data and later scores output only",
        record_sha256=hashlib.sha256(payload).hexdigest(),
        truth_sha256=hashlib.sha256((private / "truth.json").read_bytes()).hexdigest(),
        numpy=np.__version__, source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (private / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(record_path=str(record_path), record_sha256=manifest["record_sha256"])))
