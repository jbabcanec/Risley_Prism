> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_MONOTONE_SEARCH_VERDICT_2026_09_17.md)

# T5 attack: exact monotone ranges, an executed global search, and the measured obstruction

September 17, 2026. Selected target: T5 (paper/FINISH_LINE.md). Criterion
unchanged: globally account for every full18 system compatible with the finite
scan and either certify all18 recovery or prove an accuracy obstruction under
the declared output rule. T10 remains deferred.

**T5 remains open. No major target was crossed off.**

This sprint differs from the preceding ones in kind: instead of another
algebraic candidate bound, it executes a rigorous global search on synthetic
scans and measures exactly where box methods stop working. The search uses a
new structural lemma that removes interval overestimation from the nonlinear
part of the model. No archive input, observation replay, recovery campaign or
optical inverse on stored data ran; the only optical evaluations are forward
evaluations of the standard seed-2026 battery case 0 and random synthetic
boxes, used to validate the lemma and to measure the search.

## 1. Structural lemma: the per-axis chain is coordinatewise monotone

The reduced per-axis model (core.fast_forward, fmodel) is, for each axis, a
chain of three prism deviations

    a = arcsin(sin(theta_in)/n),   c = arcsin(n sin(a + phi)),   theta_out = c - phi,

followed by an affine position transfer in (beam position, gap, d_W). With
b = a + phi, direct differentiation gives

    d theta_out / d theta_in = cos b cos theta_in / (cos c cos a)  > 0,
    d theta_out / d phi      = n cos b / cos c - 1                 > 0  iff n > 1,
    d theta_out / d n        = sin phi / (cos a cos c),            sign = sign(phi),

wherever the branch guards hold (|n sin b| < 1, |theta_out| < pi/2; on the
prior |a + phi| < 68 degrees so cos b > 0). Hence the exit direction of the
whole chain is increasing in the beam angle and in every tilt sine
s_i = sin(ax_i) cos(gamma_i) (x axis) or sin(ax_i) sin(gamma_i) (y axis), and
monotone in each n_i with the sign of that prism's tilt. The guard quantities
q_i = n_i sin(a_i + phi_i) share the structure. Over a product box in
(beam angle, s_1..s_3, n_1..n_3) every direction and guard range is attained
at two explicit corners; the tilt s_i over a box in (ax_i, ay_i, N_i) at
sample k is an exact interval product. So the direction range over any
native parameter box is exact, at two chain evaluations per axis, with no
dependency loss and no phase-wrap refusal: a wrapped rotor simply gives the
full tilt interval. When a corner violates the TIR guard, the admissible
supremum is bounded by theta_out < pi/2 - phi_min (and > -pi/2 - phi_max),
valid for every admissible point of the box; the naive clipped corner is
NOT a bound, because on the TIR surface the exit angle is larger for smaller
tilts (found by a failing containment test and corrected).

Positions are affine in (beam_p, gap, d_W) with coefficients that are short
rational expressions in the directions and tilt slopes, evaluated in outward
interval arithmetic from the exact direction ranges.

Implementation: risley_lattice/monotone.py. Validation
(experiments/t5_monotone_search.py, mode validate, results
experiments/results/t5_monotone_2026_09_17/validate.json): point parity with
core 6.8e-10 over the 30 battery cases; 36,000 random box/point containment
tests at box fractions 1e-3 to 1 of the prior, zero direction violations and
zero position violations. Sampled direction spans are 80 to 85 percent of the
claimed spans at small boxes (the remainder is sampling, not overestimation).

## 2. The executed global search

Branch-and-bound over the full 18-parameter prior. A box is excluded when
(a) some sample's exact prediction range over the box misses the observation
(pre-test), or (b) the LP over the four affine coordinates with per-sample
interval coefficients is infeasible. Otherwise it is split on the nonlinear
coordinate with the largest width times sensitivity on unwrapped samples,
until every nonlinear coordinate is below 1e-2 of its prior range. Data:
core pattern of battery case 0, allowance eta = 1e-5, T = 10 s, 200 samples.

Results (mode search, 5,000-box budget per run; longer 30,000-box scratch
runs of the same four configurations behaved identically and are kept as
scratch_logs):

| configuration | processed | excluded (pretest / LP) | survivors | pending | max depth |
|---|---|---|---|---|---|
| full prior | 5,001 | 2,487 (2,273 / 214) | 0 | 28 | 41 |
| TIR-free sub-prior (wedges within 11 deg, beams within 17 deg) | 5,002 | 2,492 (520 / 1,972) | 0 | 19 | 38 |
| oracle: speeds fixed at truth | 5,000 | 2,493 (251 / 2,242) | 0 | 15 | 32 |
| oracle: speeds and phases fixed at truth | 5,002 | 2,493 (96 / 2,397) | 0 | 17 | 38 |

Every configuration excludes exactly half of the boxes it processes and
never reaches a survivor, even with the six rotor coordinates given. That
signature is the dimension-amplified cluster effect of a per-sample test: a
box that does not contain the truth survives whenever the widths of the
other coordinates can compensate its offset, so the surviving cluster around
the truth has a radius of several box widths in every coordinate, at every
depth.

Measured cluster radius (mode radius): the smallest offset, in box widths
along one coordinate, at which the per-sample test excludes a truth-sized
box. It is the same at box widths 0.03, 0.01 and 0.003 of the prior, as a
first-order test must be:

| coordinate | speeds | wedges ax | phases ay | indices ng | beam angles |
|---|---|---|---|---|---|
| speeds free | 1 to 2 | 4 to 8 | 16 to over 32 | 16 to over 32 | 1 to 2 |
| speeds fixed | fixed | 2 to 4 | 8 to 32 | 16 to 32 | 1 |

A cluster of radius r in each of D coordinates contains about (2r)^D boxes
per level. With r between 16 and 32 in six coordinates and 2 to 8 in the
rest, the per-sample search cannot terminate on the prior at any budget.

## 3. The joint test and where it refuses

The only joint (multi-sample, all-coordinate) primitive available is the
mean-value LP built on the certified Jacobian enclosure of fmodel.forward_iv:
F(theta) in F(m) + `[J](X)`(theta - m), an 18-variable LP with slack
eta + Jr r. Measured on case 0 (mode mvlp):

- With the speeds free at the box width, forward_iv REFUSES every box at
  every width tested, down to 1e-2 of the prior (speed half-width 0.035 Hz):
  the rotor phase at the late samples is wrapped, and the interval chain
  cannot certify its own norm and Snell margins. The joint test therefore
  exists only when the speeds are known to about 1e-3 Hz, which is 3e-4 of
  their prior range.
- With the speeds fixed at the truth, forward_iv refuses every box of width
  0.0625 and above, and works at 0.03 and 0.01. There the LP slack is 3.5
  and 0.30 pattern units (pattern scale about 95), and it excludes boxes at
  random offsets of 2 to 4 box widths at 0.03 and 2 box widths at 0.01, but
  not offsets of one box width. Along single coordinates at width 0.01 the
  exclusion radius is 1 for wedges and beam angles, 2 to 4 for phases, and
  8 to 16 for glass indices.

So the joint linear relaxation is informative only below about 3 percent of
the prior in the non-rotor coordinates and about 3e-4 of the prior in the
speeds. Above those widths the model's Jacobian varies by order one across
the box and no first-order joint relaxation can be tight; any per-sample
test has the cluster radii of section 2.

## 4. Fixed-gate assessment

What the measurements establish, for box methods on this problem:

1. The obstruction is not the algebraic degree. It is the nonlinearity scale
   (about 3 percent of the prior in the shape coordinates, about 3e-4 in the
   speeds because of phase wrap over the 10 s record) against the number of
   strongly coupled coordinates (fifteen of eighteen change the pattern by
   ten or more units over their prior). A joint relaxation is informative
   only below the nonlinearity scale; above it, only non-joint tests are
   available and their surviving cluster has radius of several to over 32
   box widths per coordinate. The tree between the prior and the
   nonlinearity scale is therefore essentially full: of order (1/0.03)^15
   boxes before joint tests start to prune.
2. Restricting to a TIR-free sub-prior does not change this (same signature).
3. The TIR-prone corner of the prior (wedges near 18 degrees, indices near
   1.8, beams near 25 degrees) is not inadmissible: TIR there needs several
   rotors aligned, and 200 samples of a generic three-rotor orbit rarely hit
   such a joint phase. A rotor-sweep inadmissibility test was implemented and
   never fires (400 corner-biased random boxes, zero exclusions, zero false
   exclusions on all battery truths). Wide-speed boxes in that corner have
   over 99 percent of their samples clipped, so nothing can exclude them
   before the speeds are resolved, and resolving the speeds by bisection
   costs 2^(3L) boxes per shape box.
4. The rigorous lattice/Prony route does not rescue this at eta = 1e-5 and
   T = 10 s: an exponential-sum uniqueness argument needs the number of
   retained lattice nodes below one hundred, while the tail of an admissible
   system with a comfortable analyticity strip still needs lattice order
   four or more (over a hundred nodes) before the omitted coefficients fall
   below the allowance. Longer records do not close this gap fast enough.

None of this is a lower bound on all methods. It is a measured statement
that the two available primitive families (per-sample exact ranges, and
first-order joint relaxations from the certified Jacobian) cannot finish T5
on the full prior, and it locates the missing piece precisely: a joint,
multi-sample test that remains informative at box widths of one quarter to
one half of the prior with wrapped rotor phases. Candidates, none executed:

- an exact-range Jacobian enclosure along the monotone chain (stage
  derivatives are explicit functions of angles whose ranges are exact), which
  would extend the joint LP to wrapped samples and to widths where forward_iv
  refuses; it would still be first-order and so would not by itself reach
  one quarter of the prior;
- a lifted relaxation with per-stage secant envelopes and per-sample tilt
  variables coupled by the rotor recurrence s(k+1) + s(k-1) = 2 cos(omega) s(k),
  whose slack is second order in the stage input widths rather than in the
  native coordinate widths;
- a proved bound on the harmonic richness of every admissible alternative,
  which would make the lattice route rigorous; the finite sampled TIR
  contract does not supply one, because near-TIR systems can be admissible at
  the samples yet arbitrarily rich.

Historical counts remain 504 saved recoveries and 15,255 admissible
specifications without a saved recovery. No archive row changed status.

## 5. Evidence

- risley_lattice/monotone.py: the evaluator, with the lemma in its docstring.
- experiments/t5_monotone_search.py: validate, search, radius, mvlp modes.
- experiments/results/t5_monotone_2026_09_17/{validate,search,radius,mvlp}.json
  and the run log; scratch_logs/ holds the four 30,000-box runs and the
  30,000-box full-prior run with an earlier split rule (same signature).
- experiments/results/t5_monotone_2026_09_17/audit.json binds SHA256 of the
  sources, results and this note.

The corrected TIR corner bound replaced a wrong clipped-corner bound found by
the containment test (26 violations in the first 78 tests); the failing test
output is recorded in the diary. No failed result was overwritten to look
successful; the search runs are reported exactly as they terminated.
