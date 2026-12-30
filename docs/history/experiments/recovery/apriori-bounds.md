> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/apriori_bounds_2026_11_02/README.md)

# A priori accuracy bounds, without an inverse search

These bounds preserve all eighteen unknowns and the original broad prior.
They concern the independent-axis scanner. No paper files were edited.

**Completed:** fast, observation-only sufficient impossibility bounds,
including a nonconstant scan family, plus a sharp whole-prior worst-case
error bound. **Not completed:** a useful positive `.001` recovery guarantee
for the existing three-active-prism record, or a general per-record YES/NO
classifier. Failure of an impossibility bound is never promoted to YES.

## Use

```python
from fractions import Fraction
from risley_lattice.bound_first import bound_first18

result = bound_first18(positions, eta=hard_measurement_error,
                       tolerance=Fraction(1, 1000))
```

```powershell
python -m risley_lattice.bound_first solve RECORD.json --output NEW_RESULT.json
```

The default entry first checks proved ambiguity bounds. It launches no SMT
query, numerical optimization or subdivision. `NOT_RECOVERABLE` means a
physical pair fits every observation and exceeds twice the requested native
accuracy. `OUTSIDE_CERTIFIED_REGIME` means the available bounds did not decide
the case. The existing explicitly supplied-domain and saved-cover options
retain their previous scope and are not prerequisites for these new bounds.

## Nonconstant observation-only bound

`observation_ambiguity_bound.py` gives a deterministic algebraic construction
from the first two observed vectors; every sample then enters its residual
bound. The construction uses a last active prism with index `n=3/2`, distance
`d=200`, normal incident beam, zero source offsets and two preceding flat
prisms. These are **witness choices inside the full prior**, not assumptions
or calibrations imposed on the unknown true system.

For each coordinate, set `t=y/d` and

\[
 \rho(t)=\frac{t}{\sqrt{(n\sqrt{1+t^2}-1)^2+t^2}}.
\]

Let `z0,z1` be the two transformed observed vectors, `q=|z0|²`, and

\[
 C=\frac{z_0\cdot z_1}{|z_0||z_1|},\qquad
 S=\frac{\det(z_0,z_1)}{|z_0||z_1|}.
\]

The exact charts are

\[
 a=\operatorname{sgn}(z_{0x})\sqrt{q/(1-q)},\quad
 p=\frac{\operatorname{sgn}(z_{0x})z_{0y}}{\sqrt q+|z_{0x}|},\quad
 h=\frac S{1+C}.
\]

They are checked against the original wedge, phase and speed caps. This
includes nonzero denominators and the correct physical branch. Exact
`C²+S²=1` rotates the initial `(U,W)=z0/sqrt(1-q)` through all sample times.
For each axis, with `r=1/(1-q)`, the explicit predicted coordinate is

\[
 Q=\sqrt{1+W^2},\quad E=\sqrt{r-n^2U^2},\qquad
 g=\frac{dU(nQ-E)}{nU^2+QE}.
\]

The other axis exchanges `U,W`. All Snell and propagation guards are checked.
Exact integer dyadic arithmetic computes an upper bound

\[
 B(y)\ \ge\ \max_{k,\,a}|y_{ka}-g_{ka}|.
\]

**If the chart/physical checks pass and `eta >= B(y)`, `.001` recovery is
impossible.** The inactive prisms' speeds can differ by 7 and their phases
by 36 while every predicted observation stays identical. Thus native minimax
error is at least 3.5 in those speeds and 18 in those phases. Scalar and
coordinatewise accuracy targets use strict comparison with these floors.

This is a fixed pass of algebraic arithmetic, linear in sample count at the
chosen precision. The stored interval midpoints never replace the exact
radical witness. A failed check or insufficient precision returns unresolved.
For exact records of the entire admissible analytic family, the exact
residual is zero; a finite arithmetic ceiling is not mislabeled zero.

One prescribed arithmetic control validates the implementation on the exact
family with rational charts `a=1/16,p=0,h=1/32`, using 200 samples. Rigorous
256-bit construction and binary64 storage-rounding bounds are saved under
`nonconstant_usefulness/`. The bound receives only its observations and noise:

- New sufficient threshold: approximately `3.76971420693466e-15`.
- Old constant-family threshold: approximately `6.25905667264334`.
- At `eta=1e-8`, the integrated entry returns `NOT_RECOVERABLE` through the
  nonconstant bound, with all unknowns and original priors retained.

This is one fixed analytic-family validation, not a recovery demonstration or
an empirical success-rate campaign. Symbolic identities prove the family
claim; finite controls check its implementation.

## Expanded constant-scan bound

`constant_scan_bound.py` uses the entire zero-wedge family, including unknown
nonzero beam angles. Its image is the square `[-H,H]²`, where

\[
 H=5+236\tan25^\circ+
 \frac{9\tan25^\circ}{\sqrt{n_{\min}^2+(n_{\min}^2-1)\tan^2 25^\circ}}
 \approx118.14247653145436.
\]

Here `n_min` is the original binary64 lower glass prior, retained exactly.
For each axis let `m,M` be the minimum and maximum observed coordinate. The
sharp threshold within this constant family is

\[
 B_{\rm const}(y)=\max_{\rm axes}
 \{(M-m)/2,\ M-H,\ -H-m,\ 0\}.
\]

The implementation encloses `H` algebraically and supplies an attained,
conservative rational threshold. At or above it, two physical systems with
speed/phase separation 7/36 fit the whole record. Below it, no general
recoverability conclusion follows. This extends the older normal-beam
constant-output square `[-5,5]²`.

## Sharp uniform limitation

`prior_accuracy_floor.py` proves that the worst-case maximum native-coordinate
error over the **entire** original prior is exactly **75**, even with noiseless
continuous observations. Normal rays through flat prisms give identical zero
records at screen distances 50 and 200, so any estimator errs by at least 75
for one. The original prior midpoint supplies the matching upper bound.

This rules out a uniform `.001` guarantee over all allowed hardware. It is
not a verdict on an individual record. Excluding exactly zero wedges without
imposing a positive lower wedge size still leaves zero uniform separation
margin: strictly nonzero wedges approaching zero give confusable records at
every positive noise allowance, by continuity of the strictly physical trace.
None of this rules out a data-dependent positive guarantee for another record.

## Existing working record

The saved original record was evaluated once, without an inverse solver:
`frozen_record_bound.json`. The bound checks took approximately **0.047 s**.
At its declared `eta=1e-8`, the constant-family threshold is about
`41.49169025178198`; the nonconstant construction fails the original wedge-cap
check. The result is `OUTSIDE_CERTIFIED_REGIME`, not YES and not NO.
No timed global solver was launched in this continuation.

## Verification

- Sharp prior floor: 20 exact controls.
- Constant-scan bound: 113 controls and independent mathematical review.
- Nonconstant bound: 64 controls, including 14 continuous-family polynomial
  identities, interval replay and input/proof corruption rejection.
- Prescribed nonconstant usefulness control: 216 checks, with optimizer,
  SMT, general forward, saved-cover and proposed-pair paths blocked.
- Existing bound-first behavior: all 9 integration groups still pass.

The older source and receipts remain preserved. The new bounds have no
statistical assumptions and supply no claim of a positive full-prior recovery.
