"""Data-only bounded matrix-pencil observation audit; no model/answer imports."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.linalg import hankel, svd, eigvals

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "roundtrip_demo" / "scan_input.json"
raw = SOURCE.read_bytes()
data = json.loads(raw)
samples = data["samples"]
t = np.array([float(Fraction(s["time_exact"])) for s in samples])
z = np.array([complex(float(s["x"]), float(s["y"])) for s in samples])
assert len(z) == 200
assert all(Fraction(s["time_exact"]) == Fraction(i, 20) for i, s in enumerate(samples))
dt = 0.05
H0 = hankel(z[:100], z[99:199])
H1 = hankel(z[1:101], z[100:200])
U, singular, Vh = svd(H0, full_matrices=False, lapack_driver="gesvd")
records = []
for rank in (8, 12, 16, 20, 24, 32):
    reduced = ((U[:, :rank].conj().T @ H1 @ Vh[:rank, :].conj().T)
               / singular[:rank][None, :])
    lam = eigvals(reduced)
    frequencies = np.angle(lam) / (2 * np.pi * dt)
    growth_rates = np.log(np.abs(lam)) / dt
    # Separately fit the undamped physical sinusoidal basis at pencil frequencies.
    basis = np.exp(2j * np.pi * t[:, None] * frequencies[None, :])
    amplitudes, *_ = np.linalg.lstsq(basis, z, rcond=None)
    residual = z - basis @ amplitudes
    order = np.argsort(-np.abs(amplitudes))
    records.append({"rank": rank, "complex_rms_residual": float(np.sqrt(np.mean(np.abs(residual)**2))),
                    "coordinate_max_residual": float(np.max(np.maximum(np.abs(residual.real), np.abs(residual.imag)))),
                    "modes": [{"frequency_Hz": float(frequencies[k]),
                               "amplitude_abs": float(abs(amplitudes[k])),
                               "amplitude_real": float(amplitudes[k].real),
                               "amplitude_imag": float(amplitudes[k].imag),
                               "pencil_growth_per_second": float(growth_rates[k]),
                               "root_abs": float(abs(lam[k]))} for k in order]})
out = {"input_path": str(SOURCE), "input_sha256": hashlib.sha256(raw).hexdigest(),
       "sample_count": len(z), "exact_time_contract": "t=k/20, k=0,...,199", "sample_rate_Hz": 20,
       "coordinate_error_bound": data["observation_error_per_coordinate_exact"],
       "complex_convention": "z=x+i*y, positive frequency rotates counterclockwise", "allowed_speed_prior_Hz": [-3.5, 3.5],
       "method": "One raw-complex 100x100 Hankel SVD; projected matrix pencils at ranks 8,12,16,20,24,32; undamped complex least-squares amplitudes; no other files or model imports.",
       "hankel_singular_values": singular.tolist(), "rank_comparisons": records}
(ROOT / "modes_matrix_pencil.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("SHA256", out["input_sha256"])
print("SINGULAR_FIRST_40", np.array2string(singular[:40], precision=5))
for rec in records:
    print("RANK", rec["rank"], "RMS", rec["complex_rms_residual"], "COORD_MAX", rec["coordinate_max_residual"])
    for mode in rec["modes"][:12]:
        print("  f={frequency_Hz:+.10f} A={amplitude_abs:.8f} growth={pencil_growth_per_second:+.3g}".format(**mode))
