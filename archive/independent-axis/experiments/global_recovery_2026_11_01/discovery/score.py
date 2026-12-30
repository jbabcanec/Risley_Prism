"""Separate post-discovery scoring; never called by candidate discovery."""
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
from risley_lattice.decision_clock import assess_point_ideal


if __name__ == "__main__":
    record_path, fit_path, truth_path = HERE/"record.json", HERE/"candidate.json", HERE/"generation_only/truth.json"
    output = HERE/"generation_only/scoring.json"
    if output.exists():
        raise FileExistsError("Scoring evidence is not overwritten")
    record, fit, truth = [json.loads(p.read_text()) for p in (record_path, fit_path, truth_path)]
    expected = hashlib.sha256(record_path.read_bytes()).hexdigest()
    assert fit["record_sha256"] == expected
    x, t = np.asarray(fit["result"]["parameters"]), np.asarray(truth["parameters"])
    report = dict(record_sha256=expected, candidate_sha256=hashlib.sha256(fit_path.read_bytes()).hexdigest(),
        truth_sha256=hashlib.sha256(truth_path.read_bytes()).hexdigest(),
        max_native_error=float(np.max(abs(x-t))), native_errors=abs(x-t).tolist(),
        truth_ideal_clock_check=assess_point_ideal(t, record["positions"], eta=record["eta"]),
        interpretation="post-fit numerical scoring and data-model check only; no global recovery claim")
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(max_native_error=report["max_native_error"], truth_compatible=report["truth_ideal_clock_check"]["status"])))
