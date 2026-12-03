# Structural global exclusions: verified progress, global closure unresolved

October 13, 2026. This continuation uses the **same exact nominal record**
`y0=F(theta0)`, all 200 original ideal times `k/20`, the complete original
native prior, and the unchanged hard allowance `eta=1/100000000` per screen
coordinate. The accepted local box remains `theta0+[-.001,.001]^18`.

**Complete exclusion of compatible solutions outside that box has not been
proved.** The results below are rigorous exclusions of specified regions,
plus a concrete obstruction to one proposed shortcut. No massive cover
search or higher input precision was used. The complete analytical inverse
remains established; this work addresses its practical global computation.

## The local certificate now excludes distant geometry

The strongest new consequence uses exact affine dependence on the four
geometry parameters. Keep only the fourteen optical coordinates in their
certified local ranges. Allow source positions, gap and distance anywhere in
their entire original prior. The saved projection then implies

    |x_g| <= s_g + K_gg |x_g|.

An exact four-by-four rational solve gives the following preliminary native
radii around the witness's geometry. The displayed values are rounded up.

| Coordinate | Entire initial prior | Forced radius |
| --- | --- | ---: |
| b_x | [-5,5] | 0.000155292 |
| b_y | [-5,5] | 0.000008931 |
| gap | [2,15] | 0.000219495 |
| distance | [50,200] | 0.000356143 |

Every radius is below .001. Therefore every compatible system in this
optical cylinder must lie in the original full18 box, where the stronger
October 12 uncertainty certificate applies immediately. This excludes all
distant geometry under the stated optical condition, with **zero new optical
evaluations and zero subdivision**.

Consequently every remaining exterior solution must violate at least one
of the fourteen optical intervals. Global completion can be stated as 28
one-sided optical feasibility queries. This count does not guarantee that
the queries themselves are cheap.

See [cylinder_certificate.json](cylinder_certificate.json) and the proof in
[STRUCTURAL_EXCLUSIONS.md](STRUCTURAL_EXCLUSIONS.md).

## Additional globally valid restrictions

The following deductions hold for every compatible system in the full
original prior, independently of the supplied local box:

- **Final-prism critical and near-critical regions are excluded.** At every
  sample, the outgoing normal-to-axial ratio satisfies
  `R3/Z3 > 0.567353`. The final source-transport determinant is greater than
  `0.4034510222`. The proof uses the observed screen radius, the original
  minimum distance 50 and prism thickness 3; all 200 decisive inequalities
  are checked exactly after validated enclosure of `tan(18 degrees)`.
- **All constant-record strata are excluded.** This includes every system
  for which each prism has either zero wedge or zero speed. Any constant
  trace has screen residual at least `18.0012846597`, far above `1e-8`.

These are necessary restrictions on surviving systems, not sufficient
conditions for compatibility. They are saved in
[data_structural_certificate.json](data_structural_certificate.json).

The local proof also gives an exact boundary separation: every point on the
original box boundary has residual at least `7.536899091950e-8`. No compatible
connected branch can cross that boundary. This isolates the local component
but leaves disconnected exterior components possible. See
[boundary_certificate.json](boundary_certificate.json).

## One concrete competing neighbourhood is excluded

Exactly 24 structured numerical proposals were checked: five prism
permutations, seven speed-sign patterns, five half/double-speed alternatives,
and seven lattice alternatives. Five returned to the certified witness.
No compatible exterior candidate was found. These finite numerical outcomes
do not establish global exclusion.

The closest exterior proposal resulted from interchanging the first two
prisms. A separate interval proof excludes its entire native plus/minus
.001 neighbourhood intersected with the original prior. A fixed signed
combination of the 400 residuals is at least `0.0291671260` everywhere in
that neighbourhood, while compatible data could give at most
`1.000000000000032e-8` for that combination.

This is an actual region exclusion, not just a failed fit. Center and
whole-box interval derivatives, exact prior clipping and all physical
guards were checked. Exact rational replay recomputes the signed
projections from the saved optical arrays. See
[closest_rival_exclusion.json](closest_rival_exclusion.json) and
[closest_rival_rational_replay.json](closest_rival_rational_replay.json).

## Why the remaining shortcut does not close

A fixed algebraic construction places prism 2 exactly at critical refraction
and fits the first nominal sample exactly, while satisfying the original
prior and every other physical guard. Its screen distance is approximately
51.97456187618, and its last-prism ratio is about 1.3167, comfortably satisfying
the new final-prism restriction. Nearby strictly transmitted systems can
continue fitting that first sample with arbitrarily small prism-2 margin.

Thus a bound based on the first sample and a global instantaneous optical
superset cannot force a positive upstream margin. This construction is
**not a compatible exterior rival**: its stationary full trace is rejected
by the remaining observations, with residual above 36.0025693195.
It demonstrates precisely why the next useful bounds must connect different
sample times. The fixed construction, interval guard checks and symbolic
critical identity are saved in
[upstream_exposure_obstruction.json](upstream_exposure_obstruction.json).

The existing whole-prior absolute Taylor-tail spectral tests also cannot
close this record: their necessary error bound exceeds 17,000 through order
four, whereas the record magnitude is below 61.307. This excludes that
particular proof strategy, not sharper bounds conditioned on the data.

## Structural route still available

[STRUCTURAL_EXCLUSIONS.md](STRUCTURAL_EXCLUSIONS.md) derives a coupled
two-coordinate source elimination using one common anchor-sample error.
At fixed optics it produces a four-variable linear feasibility problem in
`(gap,distance,anchor_error_x,anchor_error_y)`, with all observations,
source priors and traversal conditions retained. Multiplication by the
positive source determinant avoids dividing the resulting rows by it.
The two error variables have radius `1e-8`, replacing source-coordinate
support radii of 5 in those terms.

This is a sound reformulation, with potential for tighter exclusions; no
useful full-prior enclosure or runtime improvement has yet been established.
All coefficient variations must still be enclosed over the proposed optical
region. Critical limits of upstream source transport remain part of the
global obligation. The admissible weak optical domain has intrinsic positive
axial and incoming-normal denominators even when a broad natural interval
enclosure fails to certify them.

The unfinished theorem is now precise: under the full record constraints,
the same error allowance, and the verified global restrictions above, every
feasible optical vector lies in the fourteen accepted intervals. The saved
certificates do not establish that theorem. No unexamined region has been
discarded or labeled incompatible.

## Reproduction and verification

Run from the repository root:

```powershell
python research/full18/continuation_2026_10_13/global_exclusion/boundary_certificate.py --verify research/full18/continuation_2026_10_13/global_exclusion/boundary_certificate.json
python research/full18/continuation_2026_10_13/global_exclusion/cylinder_certificate.py --verify research/full18/continuation_2026_10_13/global_exclusion/cylinder_certificate.json
python research/full18/continuation_2026_10_13/global_exclusion/data_structural_certificate.py
python research/full18/continuation_2026_10_13/global_exclusion/upstream_exposure_obstruction.py --verify
python research/full18/continuation_2026_10_13/global_exclusion/replay_closest_rival.py
```

Rebuild the single exterior interval certificate, if needed, with
`certify_closest_rival.py`. `structural_rivals.py` reproduces the bounded
numerical proposals and is not required to replay the fixed exclusions.
Independent reviews are recorded separately; exact arithmetic replay does
not formalize the underlying interval optical implementation or its libraries.
All imported hash-bound scientific sources and the successful October 12
certificate remain unchanged.
