> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/bound_first_2026_11_02/README.md)

# Bound-first native18 recovery

The implementation checks a proved operating bound before numerical recovery.
It does not launch another optimization campaign or global subdivision when a
bound fails. All work here concerns the independent-axis model at exact sample
times k/20. The coupled-vector theorem remains separate. No paper files changed.

## Entry point and outcomes

```text
python -m risley_lattice.bound_first solve RECORD.json --output NEW_RESULT.json
```

The record has `positions`, a hard componentwise `eta`, and optional native
`tolerance`. With the API default, tolerance is exactly 1/1000. Explicit float
arguments retain their binary64 values; exact `Fraction` tolerances are supported.
Outputs refuse overwriting an existing evidence file.

- `SOLVED`: a complete original-prior bound meets the target and a full-record
  physical existence check passes.
- `NOT_RECOVERABLE`: actual physical explanations of this record prove the
  requested error impossible. The result includes a reusable noise threshold.
- `OUTSIDE_CERTIFIED_REGIME`: the displayed bound or an applicability hypothesis
  is insufficient. This does not mean recovery is physically impossible.
- `CONDITIONAL_RECOVERY`: available only with the explicit declared-domain
  assumption described below. It is not a full-original-prior decision.

## Reusable positive bound

`risley_lattice.uniform18.certify_uniform18(center, radii, count=200,
tolerance=Fraction(1,1000))` derives a sufficient regime without reading a scan.
All eighteen radii must be positive, and the exact domain must lie inside the
original prior. Interval derivatives of the physical model enclose every point
of the declared domain and all sample times.

With a proposed preconditioner C, the verifier constructs K bounding
`abs(I-C J(theta))` throughout that domain, retaining cancellation in the
center Hessian product. Positive weights w must satisfy `K w <= beta w` with
`beta < 1`. Set `kappa_i = sum_j abs(C_ij)`,
`gamma = max_i kappa_i/w_i`, and `t = min_i tolerance_i/w_i`. The exact sufficient
noise ceiling is

```text
eta_max = t * (1-beta) / (4*gamma).
```

Noise, arithmetic, and iteration error have separate reserves. The compiler
computes a finite iteration count and rejects unrepresentable output-accuracy
budgets. The projected iteration satisfies

```text
e_next <= K e + kappa*eta + checked_arithmetic_error.
```

`solve_uniform18` freshly replays the optical certificate and verifies each
update's arithmetic bound, using exact-integer dyadic evaluation when necessary.
The iteration theorem does not assert a wall-time bound or that a fixed precision
cap always suffices. Exhausting the arithmetic cap is explicitly unresolved.
The estimate need not itself satisfy every observation strip; the domain/noise
theorem bounds its error relative to every compatible truth in that domain.

Compile a domain supplied independently of the observed solution:

```text
python -m risley_lattice.bound_first certify-domain DOMAIN.json --output REGIME.json
python -m risley_lattice.bound_first solve RECORD.json --regime REGIME.json --completed-cover --output NEW_RESULT.json
```

`DOMAIN.json` contains `center`, `radii`, `count`, and optional `tolerance`.
By default a regime is only an algorithm proposal: the complete original-prior
cover must be contained in its domain before recovery starts. Merely supplying
a regime never proves this containment. If an independently justified hardware
domain is instead an accepted assumption, add `--assume-declared-domain`; the
result is explicitly conditional. A fitted box is not a broad-prior certificate.

## Global coverage and negative bounds

`global_cover_bound.py` authenticates the existing independently replayed
first-speed/phase16 exclusion cover and all 433 dependencies, decodes every
remaining component, and constructs native-coordinate envelopes. A cover for
record y0 and allowance eta0 is reusable whenever

```text
max_abs(y-y0) + eta <= eta0.
```

This is a sufficient regime for a class of records and noise allowances, with
closed endpoint handling. It does not recompute the historical exclusions.
Native midpoint representation error is included in the returned exact bounds.
The full-prior bound on the frozen working record is still insufficient for
.001: screen distance has radius 75, and no coordinate's envelope establishes
.001. This result is saved in `frozen_record_bound.json`; no search follows it.

`noise_regime.py` freshly verifies proposed physical endpoint pairs against
the actual observations. If a native separation is greater than twice the
tolerance, their larger certified residual gives a closed threshold above which
recovery is impossible. A separate exact flat-family theorem gives a data-only
threshold from observation extrema and source bounds. These are sufficient
negative regimes, not claims to locate the complete solvability boundary.

`radius_noise_bound.py` evaluates the existing nonlinear scalar radius/noise
theorem with exact arithmetic and correct endpoint flags. It is a conditional
algebraic helper: supplied majorants and evidence names do not authenticate an
optical bound, and it cannot independently unlock a positive solver verdict.

## Validation and remaining obligation

The controls check exact threshold equality, changed records, full component
coverage, corrupted evidence, all eighteen coordinates, exact-clock enclosures,
arbitrary-precision fallback, finite iteration budgets and refusal to promote
conditional results. Negative regression uses an already saved actual-record
ambiguity, without a new case search. The positive numerical regression uses
an existing blind candidate solely to test the declared-domain theorem; it is
not evidence of original-prior recovery or an independently supplied hardware
calibration.

The declared-domain regression certifies beta below .073522, a sufficient noise
ceiling approximately 1.451344e-7, and three iterations. Its checked run stops
after two iterations with maximum native error bound .000229130. The whole
original prior fails the uniform physical/interval test. No useful full-prior
.001 positive regime has been established by this implementation.

The next mathematical obligation is a useful sufficient condition that can be
verified from the observations under the original broad priors. The engine now
has an executable place to use that condition and an explicit bound to report
when it does not apply. A further local success, smaller declared box, or
projected cell-volume reduction does not discharge this obligation.
