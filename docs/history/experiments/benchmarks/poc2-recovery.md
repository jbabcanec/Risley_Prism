> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/POC2_RECOVERY.md)

# Two-prism recovery POC

Implemented and exercised on 2026-09-29, following the user's request to
move from theorem work to an empirical proof of concept.

For the subsequent uniform accuracy certificate and guaranteed projected
inverse on independently declared hardware tolerance boxes, see
[POC2_HARDWARE_BOUNDS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/POC2_HARDWARE_BOUNDS.md). Its guarantee is separate
from this blind full-prior numerical candidate finder.

Run from the repository root with the existing NumPy/SciPy environment:

```powershell
python experiments/poc2_recovery.py --checks-only
python experiments/poc2_recovery.py --cases all
```

The default is 200 ordered samples at 20 Hz. The inverse receives only
the observed x,y coordinates, the sampling interval and noise allowance.
No true parameter, prism order, wedge size, speed or phase initializes it.
All fourteen coordinates are unknown, in physical order:

```text
N1 N2 ax1 ax2 ay1 ay2 n1 n2 d gap beta_x beta_y px py
```

Angles use degrees, speeds use Hz, and distances use the original model's
length units. Bounds match the theorem's native prior, including signed
wedges in [-18,18]. Neither targets nor fitted vectors are reordered
when scoring parameter errors.

## Fit your own scan

Supply a CSV with header `x,y` or `t,x,y`. It needs at least 100 uniformly
ordered samples at 20 Hz. Phases refer to the first supplied sample; any
absolute timestamp origin is removed by this convention. The current
spectral front end retains its existing 0.10 Hz lower speed proposal
cutoff; this POC does not implement recovery throughout the theorem's
arbitrarily slow-speed regimes.

```powershell
python experiments/poc2_recovery.py --input my_scan.csv --noise 0.00001 --output fit.json
```

For a supplied CSV, `--noise` is the per-axis hard allowance; the program
does not add noise. For generated fixtures it additionally controls the
amplitude of the stated deterministic bounded perturbation. The saved
example `results/poc2_2026_09_29/scans/moderate.csv` has been read back
through this same CSV entry point and recovered without a truth input.

The reusable API is `risley_lattice.poc2.solve14(pattern, eta=..., config=...)`.
`FitConfig.max_seconds` bounds completion after the spectral front end;
it is not a hard total wall-clock bound. The default is 45 seconds.

## Implementation

1. The existing frequency-lattice front end proposes signed speeds.
2. Joint Fourier projection estimates wedge signs and initial phases.
3. Both physical orders and three fixed nominal hardware starts are
   screened. These starts are independent of the fixture parameters.
4. Exact Snell transfer exposes linear dependence on d, gap, px and py.
   Bounded linear least squares removes these four variables at each step.
   The remaining ten are refined with a complex-step reduced Jacobian.
5. A sequential linear minimax refinement targets the largest sample
   error when a positive hard allowance is supplied. Each proposed step
   is checked on the full nonlinear model.
6. The independent canonical forward model measures the final residual.
   A separate outward interval evaluation checks physical branch guards
   and bounds that candidate's residual in the mathematical model.

This is a numerical candidate finder using the analytic structure. It
does not execute the theorem's enormous finite algebraic decomposition
or exclude all native competitors. Its finite starts and local refinement
can fail. The returned `certified: false` refers to parameter recovery;
`compatibility_verification.verified` concerns only one candidate's fit.

For eta=0, the canonical generator still has floating-point error. The
POC explicitly uses a numerical fit allowance of 1e-8 for compatibility
verification, while `hard_band_compatible` remains the separate comparison
against the requested eta. It never certifies exact zero residual merely
because the numerical fit is small.

Interval checks use `ivx`'s documented A-fp and A-libm arithmetic assumptions,
including its 1e-15 trigonometric error allowance. Sample times are enclosed
as exact k/20. These are deterministic checks, not statistical intervals.

## Executed development results

| Record | Cases within 0.001 in all 14 coordinates | Largest native error |
|---|---:|---:|
| 200 samples, no added noise | 17/17 active cases | 2.23e-7 |
| 200 samples, perturbation bounded by 1e-5 | 5/7 active cases | 5.98e-3 |
| 800 samples, same perturbation rule and bound | 7/7 active cases | 5.31e-4 |

The noiseless set comprises nine declared development cases and eight
additional fixed-seed native cases. It includes +/-18-degree endpoints,
both wedge signs, reversed physical order, 0.1- and 0.01-degree wedges,
and a 0.024 Hz speed separation. These finite fixtures establish observed
behavior, not a population success probability or a global guarantee.
The median noiseless active-case runtime was 0.59 seconds; the entire
19-case run including two plate controls took 48.6 seconds.

The noisy subset consists of moderate, wide signed, +/-18-degree,
1-degree, 0.1-degree, 0.01-degree, and close-speed cases. At 200 samples,
the 0.1- and 0.01-degree cases miss the parameter target despite fitting
the observations. At 800 samples both meet it. This is one specified
bounded perturbation per record, not an exhaustive adversarial-noise test.

The two exact-zero controls fit the scan but do not recover the original
fourteen coordinates. Separate checks verify the invisible rotor and
gap/distance fibers. These are expected ambiguities, not successful
parameter recoveries, and are excluded from the 17 active-case denominator.

All 19 noiseless returned candidates passed interval compatibility at
the declared numerical allowance 1e-8. All seven noisy returned candidates
at each record length passed at the requested 1e-5. These checks do not
certify the empirical parameter-error column above. The reference-truth
interval check can need slightly more than 1e-5 because its noise samples
almost saturate that bound and the canonical generator is floating point;
the precise upper bound is retained in each result, without increasing the
candidate's requested allowance silently.

For the noisy 0.01-degree 200-sample case, the saved report additionally
contains a verified two-point ambiguity at its explicitly recorded
allowance including the reference generator's arithmetic floor. The two
physical explanations differ by more than 0.002 in one native coordinate,
so no single center can be within 0.001 of both at that allowance.

## Reproduction and saved outputs

```powershell
python experiments/poc2_recovery.py --cases all --seconds 30 --output experiments/results/poc2_2026_09_29/noiseless_200.json
python experiments/poc2_recovery.py --cases moderate,wide_signed,edge_18,small_1deg,small_01deg,small_001deg,near_collision --noise 0.00001 --seconds 20 --output experiments/results/poc2_2026_09_29/minimax_noisy_200.json
python experiments/poc2_recovery.py --cases moderate,wide_signed,edge_18,small_1deg,small_01deg,small_001deg,near_collision --samples 800 --noise 0.00001 --seconds 30 --output experiments/results/poc2_2026_09_29/minimax_noisy_800.json
python experiments/poc2_verify_results.py experiments/results/poc2_2026_09_29/noiseless_200.json experiments/results/poc2_2026_09_29/minimax_noisy_200.json experiments/results/poc2_2026_09_29/minimax_noisy_800.json
```

Reports retain each input vector, returned vector, per-coordinate errors,
residuals, attempted starts, run times and verification scope. The earlier
`noisy_200.json` records the least-squares-only development stage before
minimax refinement; `minimax_noisy_200.json` is the final noisy result.
`--export-scans` saves generated observations as portable t,x,y CSV files.

Validation includes independent canonical-model parity, reduced-Jacobian
directional checks with free and bounded geometry variables, interval
enclosure consistency, rejection of invalid physical/data candidates,
plate ambiguities, and a CSV round trip. The largest scaled model
discrepancy was 1.65e-11, and reduced-Jacobian relative discrepancies
were below 3.4e-9. Existing three-prism solver files were not modified.
