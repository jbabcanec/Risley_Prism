# Working independent-axis solver

`decide18` is the actual-record decision entry point. It returns `SOLVED`
with parameters only when a full-prior accuracy argument succeeds;
`NOT_RECOVERABLE` only when two verified physical systems fit the actual
record but differ by more than twice the requested native accuracy; otherwise
it returns `UNRESOLVED`. The last outcome includes exhausted search budgets.
The practical full-prior decision problem is still unfinished: a successful
numerical fit or local certificate alone cannot produce `SOLVED`.

```python
from risley_lattice import decide18

answer = decide18(positions, eta=measurement_error_bound, tolerance=0.001)
# answer['parameters'] is populated only for SOLVED.
# answer['candidate_parameters'] may contain a fit when globally unresolved.
```

The decision contract uses the exact acquisition times `k/20`, beginning at
zero, and a componentwise hard error allowance `eta`. Numerical fitting can
use floating-point proposals, but final witness and existence checks enclose
the exact rational sample times. All eighteen coordinates remain unknown in
the original prior. A negative accuracy decision means that the data cannot
distinguish the returned physical alternatives to the requested accuracy;
it does not mean that no system fits the data.

For a file-based run, create a JSON object containing `positions` (an array
of coordinate pairs), `eta`, and optional `tolerance` (a scalar or 18-vector).
Then run from the repository root:

```text
python -m risley_lattice.decision observation.json --output decision.json
```

The output includes the data hash, original prior, clock, resource limits,
candidate assessment and decision evidence. Output files are never silently
overwritten. `--fit-seconds`, `--ambiguity-seconds` and `--global-seconds`
control bounded work; longer runs do not change the meaning of the verdicts.
The global time limit applies to the exact backend call; query compilation
is not included in that limit.
An optional supplied `candidate` is checked as a proposal, without restricting
the original inference prior. Exact global exclusion currently relies on a
trusted Z3 UNSAT result; it is not a separately replayed formal proof. The
interval ambiguity witness can be recomputed independently of its search.

`recover18` is the assessed numerical workflow. It estimates all eighteen
parameters from finite, ordered `(n, 2)` positions sampled at **20 Hz**, with
the first observation at time zero. It uses the original native priors.
The coupled-vector exact inverse in `research/full18/` is a separate model.

```python
# Set these before importing NumPy or risley_lattice.
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

from risley_lattice import recover18

result = recover18(positions, eta=measurement_error_bound, tolerance=0.001)
```

Supply a defensible **hard componentwise observation-error bound** in the
model's position units. It is not an estimated noise standard deviation.
The API does not infer hardware units or a measurement-error budget.

The workflow uses affine-profiled completion, raw observed-line proposals,
the established fallback ladder and bounded precision refinement. A fitting
failure is unresolved; it does not prove that recovery is impossible.
The deterministic choices still form a numerical search, without a global
convergence guarantee. Benchmark generation orders physical prisms by
decreasing speed magnitude; that convention is not a permutation symmetry.

The returned dictionary separates:

- `parameters`: the fitted native 18-vector, or `None`.
- `numerical_fit`: full-record MSE and maximum residual, plus the initial
  fitting mask's retained sample count. A masked fit cannot hide excluded
  observations in the final assessment.
- `physical_branch`: interval-checked TIR, forward-ray and nongrazing
  conditions at every observed sample. `proved_invalid` applies only when
  a signed condition is disproved; otherwise refusal is `inconclusive`.
- `compatibility`: whether the returned physical point provably fits every
  measurement within `eta`. An incompatible point does not prove that no
  other compatible system exists.
- `local_certificate`: deterministic native bounds, when a certificate
  closes. They are conditional on a compatible truth lying in the returned
  local box. `within_requested_tolerance` tests all eighteen bounds; merely
  closing a certificate is insufficient. The defining box is given by its
  center, scaled radii and parameter ranges; display endpoints round inward.
- `global_accuracy`: currently `unresolved`. No exterior-branch exclusion
  is supplied by this numerical workflow.

`assess18(estimate, positions, eta=..., time_limit=...)` applies these checks
to an existing fitted estimate. `time_limit` specifies the uniform acquisition
duration; the last sample is at `(n-1)*time_limit/n`. It supports nonstandard
grids. `certify_det2` and `certify_eta_max2` accept the same optional duration.
The current `recover18` initializer itself requires 20 Hz observations.

The older `solve18` tuple API remains available. Its MSE is a numerical
stopping test on the retained samples, not an accuracy certificate.
`raw_lines=False` disables the new raw-line rescue for historical comparison;
`completion="standard"` selects the original completion engine.

Pin the benchmark dependencies listed in
`experiments/solver_finish_2026_11_01/requirements.txt`. The system Python's
older NumPy/SciPy environment can produce different paths and runtimes.
The reproduction scripts, source hashes, case-level outcomes, failed trials
and conditional certificate controls are in that experiment directory.

Arithmetic assumptions are documented in `ivx.py`. These checks do not
certify coupled-vector physics, arbitrary unknown physical order,
between-sample rays, real detector calibration, or global uniqueness.
