> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/SEPARABLE_RECOVERY.md)

# Separable Risley parameter recovery

The optional completion stage solves four geometry parameters by bounded linear
least squares inside a nonlinear fit of the remaining fourteen. It uses the
existing spectral initializer and candidate ladder. The default solver remains
unchanged.

```python
from risley_lattice import solve18

x18, mse, route, info = solve18(pattern, completion="hybrid")
```

The hybrid mode first uses the separable completion. If the canonical MSE
threshold is not met, it runs the original solver and keeps the smaller
canonical residual. The raw new engine is also available as
`completion="separable"`; the paired experiment measures it independently.
This fallback addresses the observed raw-engine regression on case 30.

All modes use the canonical `vec2pat` model for final polishing and the reported
masked MSE. Passing the MSE threshold is numerical acceptance. Call
`certify_det2` separately for the existing deterministic local error bounds,
subject to its data and physical-branch assumptions.

The model and parameter box are the same as the original three-prism solver:
18 unknowns, with source distance and prism thickness fixed by
`risley_lattice/model.py`. Physical prism ordering matters.

For fixed nonlinear coordinates q, ray directions do not depend on d_W, gap,
bm_px, or bm_py. Ray positions are affine in these four coordinates g:

```text
F(q, g) = b(q) + A(q) g.
g(q)   = argmin ||b(q) + A(q) g - y||^2, subject to the geometry box.
```

The implementation propagates affine position coefficients through the Snell
trace. It evaluates directions using the ratios in `fmodel.py`, avoiding the
arccos/tan round trip during initialization. The canonical floating-point
forward model is still used for final polishing.

A batched complex-step calculation differentiates the affine coefficients.
On a fixed full-rank active set, with r = F-y, free design columns A_f, and D
the derivative with geometry held fixed, the reduced derivative is

```text
J = (I - A_f A_f^+) D - A_f (A_f^T A_f)^-1 (dA_f)^T r.
```

QR factors evaluate this expression without forming a normal-matrix inverse.
The residual-dependent second term is included. Bound changes, TIR transitions,
and rank changes are nonsmooth; this completion stage is a candidate finder,
with canonical-model fallback on numerical exceptions. It is not a proof of
convergence or global uniqueness.

The reduced fit is capped at 250 nonlinear evaluations and the canonical polish
at 100. Smaller caller limits are respected per stage. Exception fallback uses
the original completion budget. These budgets differ from the baseline;
aggregate timing on failed cases includes the effect of stopping sooner.

## Without timestamps

```python
from risley_lattice.clockfree import solve18_clockfree

recovery = solve18_clockfree(pattern)
if recovery is not None:
    print(recovery.cycles_per_sample)
    print(recovery.speed_ratios)
```

This API requires **ordered, uniformly spaced samples** in calibrated spatial
coordinates. It expresses the existing inverse problem in sample-index units.
It does not reconstruct the point ordering or accept arbitrary unknown sample
times. The existing phase box refers to the first sample.

The spectral search retains its original priors in virtual time units. Its
nominal fundamental cutoff is 0.005 cycles/sample, and the parameter box permits
speed magnitudes up to 0.175 cycles/sample. Performance outside that search
regime has not been established.

For sample index k, the prism phase contains the product N_i * dt * k.
Consequently, N_i -> c*N_i and dt -> dt/c leave every sampled point unchanged.
An unknown clock therefore makes absolute Hz unidentifiable. Once an actual
sampling interval is known, `recovery.to_physical(seconds_per_sample)` returns
the ordinary 18-vector. Do not guess the sampling interval.

The checks contain a constructive witness: halving all three speeds and
doubling the recording duration produces bitwise-identical canonical samples.
One clock-free recovery maps to both physical vectors with the corresponding
sampling intervals.

**Recovery from an unordered photograph remains open in this implementation.**
The clock-free wrapper does not solve that problem. Arbitrary reordering of
the points is not permitted.

## Reproduce the comparison

With NumPy and SciPy available, run from the repository root:

```powershell
python experiments/separable_battery.py --checks-only
python experiments/separable_battery.py --certify
```

The script also recognizes the optional local `.codex-deps` installation used
in this workspace. It pins BLAS threads before importing NumPy.

The paired benchmark uses all 30 canonical seed-2026 cases, 200 noiseless
samples over 10 seconds. It alternates execution order by case and records
software versions, wall time, all recovered parameters, canonical MSE,
ground-truth error, and certificate outcomes in
`results/separable_battery.jsonl`. Success uses the existing battery criterion:
maximum absolute error over all 18 coordinates below 1e-3. Truth is used only
to generate observations, evaluate recovery, and audit certificate coverage;
it is never supplied to the solver.

Certificate refusals are recorded separately from numerical recovery. In
particular, reproducing data generated by the canonical TIR-clipping branch
does not establish a physical no-TIR certificate.

Use `--cases 10,11` to select cases, `--output PATH` to select the result file,
and `--append --skip-checks` to continue a partial run. Normal runs overwrite
the chosen result file.

The additional checks cover forward-model parity over all 30 cases, reduced
derivatives with free and active geometry bounds, two nonstandard sampling
grids, clock-scale ambiguity, and recovery in sample-index units. This first
comparison does not establish performance on new noisy or hardware data.
Completed results and their implications are recorded in `../DIARY.md`.

## Results from 2026-09-07

The complete paired test measured 26/30 recoveries for the original engine and
27/30 for raw separable completion. Raw separable recovered cases 10 and 11,
but regressed on case 30. Its median paired speedup was 1.865x on the 25
shared successful cases (median times 1.530 s and 0.788 s).

Hybrid integration tests on cases 30, 10, 11 and 1 all recovered, confirming
the fallback restores case 30 and retains both new recoveries. The component
results therefore support a 28/30 hybrid union; this is not a separate full
30-case hybrid run. Cases 4 and 18 remain unresolved.

All 26 certifiable raw recoveries passed deterministic checks and ground-truth
coverage, including new case 11. The hybrid recovery of case 30 also passed.
New case 10 reproduces the clipped forward model, but its physical certificate
was refused because of TIR. Do not count it as physically certified.

Full records: results/separable_battery.jsonl, results/hybrid_checks.jsonl,
and results/separable_summary.json. The summary distinguishes measured runs
from quantities derived by composing them. The research log contains the
precision results, validation details, and corrections to earlier claims.

To repeat the hybrid integration checks:
```powershell
python experiments/separable_battery.py --hybrid --cases 30,10,11,1 --certify --output experiments/results/hybrid_checks.jsonl
```
