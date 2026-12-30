> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_PRESEED_ENTRY_2026_09_22.md)

# A finite data-derived physical preseed entry certificate

September 22, 2026. This closes one specific missing link: a normal cubic
preseed computed from uncertain coefficients enters the broad physical
correction box uniformly over a nonzero family of unknown hardware, source
positions and beam incidences. Rotor estimation and numerical execution
must satisfy the explicit budgets below; this note does not assume they
have done so merely because a fit residual is small.

## 1. Declared family and the finite result

Use the saved broad physical box from
`experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json`,
with distance radius `0.1`. Its center, interpreted as the explicitly saved
binary values, is

```
alpha = (0.1, 0.125, -0.08333333333333333),
n = (1.4, 1.5, 1.6), d=100, g=6,
px=py=sigma_x=sigma_y=0.
```

The true hardware and source coordinates vary independently in `1/32` of
their outer radii. Both beam sines vary in an outward enclosure of
`[-1e-7,1e-7]`. The twelve inner radii, in the order
`alpha1..3,n1..3,d,g,px,py,sigma_x,sigma_y`, are approximately

```
(1.159838627e-6, 1.092844473e-6, 2.113262766e-6,
 7.557466969e-6, 1.031294707e-5, 3.146711228e-5,
 .003125, .001798016587, .0001257736721, .0001257736721,
 1.000000001e-7, 1.000000001e-7).
```

The JSON records the exact binary radii used by the proof. In particular,
the distance family has width `0.00625`, exceeding the desired `0.001`
accuracy. This is a local family, substantially narrower than the original
full hardware prior. The actual wedge sines are `A=epsilon*alpha`.

At `epsilon=2^-20`, suppose the estimated speeds are within `0.0005 Hz`
of the quartic DFT witness, in the correct fixed order/sign/phase chart.
Then the normalized polynomial design has smallest singular value at least
`1-522/2000=0.739`. Suppose, per axis, the total effective record error
apart from the optical Taylor tail is at most

```
epsilon^3 * 2.5e-11
    = 1/46116860184273879040000000000
    < 2.169e-29.
```

This budget includes measurement error, clock/model discrepancies,
rotor-design error and projection/input-coefficient arithmetic. The optical
tail is bounded separately, uniformly on the full inner family, by
`1.560e-32` per axis. Under these conditions the data-derived preseed lies
strictly inside the outer correction box. Its largest ratio of coordinate
radius to outer radius is less than `0.867621`, attained by `alpha2`.

The data-derived seed uses the unique observed quintic root in the fixed
interval `[1.599,1.601]`, followed by the explicit cubic hardware formulas.
Its source coordinates are the observed monomial constant terms, separately
for the two axes. Its beam sines are initially zero and are both released
in the subsequent correction. No true parameter value is supplied to this
initializer. The hardware center is a declared family prior and branch
domain, not an assigned initial solution.

The scale `epsilon` is only a proof coordinate. The unscaled observed cubic
formulas give exactly the same glass indices, distance and gap, and give
`epsilon` times the normalized wedge outputs. Thus the initializer does not
need to know the true wedge scale.

For the subsequent full18 composition, the same family also passes at
`epsilon=2^-24` with extra effective error `epsilon^3*2.5e-11`, exactly
`1/188894659314785808547840000000000`. The tail is at most `1.488e-38`
and the per-axis nonconstant coefficient norm is at most `9.762560652e-7`.
The seed fraction is less than `0.867021`; including the explicit root and
readout execution allowances in section 4 keeps it below `0.88`.

## 2. From the optical family to coefficient errors

Write `G0(beta)` for the selected eight odd coefficients of the normal
system with the same eight hardware coordinates as the true system. At
normal incidence these coefficients are exactly independent of source
position. The full cubic interval jet bounds the difference caused by the
unknown incidence by integrating only its beam derivative, holding the
actual source and hardware fixed. The resulting normalized error bounds
are about `3.12e-12` for the linear terms and `8.61e-14` for the five cubic
terms. These are finite interval derivative bounds over the entire family.

For a degree-`j` selected monomial, add

```
cap_j * (optical_tail + effective_record_error)
    / (0.739 * epsilon^j),
```

where `cap_1=16` and `cap_3=8`. These caps dominate the exact Euclidean row
norms converting normalized degree-four Chebyshev coefficients to monomial
coefficients. This transfer therefore applies to nearby estimated speeds,
not just to an exactly orthogonal DFT design.

The rotor-design part of the effective error is at most `mismatch*D`, with
`mismatch` supplied by the finite rotor operator bound and `D` a bound on
the nonconstant normalized Chebyshev coefficient norm. Here

```
D <= 1.562009705e-5 per axis at epsilon=2^-20.
```

To prove this without data or samples, expand the exact optical map at
wedge scale zero and bound its first four Taylor terms uniformly over all
rotor states. Subtract the zero-wedge constant before summing. Normalized
tensor Chebyshev polynomials are orthonormal in product arcsine measure,
so the nonconstant coefficient norm is at most this uniform polynomial
bound. An unknown source offset therefore does not inflate the rotor
mismatch bound through an irrelevant constant term.

## 3. Uniform quintic branch and finite readout displacement

The generic cubic identities give the exact identity

```
H(G0(beta)) = beta
```

for every normal hardware point in the inner family, using the prescribed
positive physical branches. This identity is what lets the proof retain
hardware variation instead of comparing all coefficients independently to
one central point.

Let `C(t)=G0(beta)+t*e`, `0<=t<=1`, for any allowed coefficient error `e`.
An interval enclosure of the normal coefficient image plus its error box
gives a strictly negative quintic derivative throughout the fixed last-index
interval. Since `P(n3_true,G0(beta))=0`, the coefficient derivative bound
gives `|P(n3_true,C(t))|<=R`. If `a` is a positive lower bound for `-P_n`,
then `n3_true +/- 2R/a` has opposite strict signs and remains inside the
fixed interval. The intermediate value theorem gives one root for each
`C(t)`, and strict monotonicity gives uniqueness. This use of the unknown
normal index is only a proof comparison; the actual root isolator uses the
same fixed interval for every observed coefficient vector.

At the selected budget, the refined root tube has

```
P_n in [-5.25654, -3.08936].
```

The readout derivatives satisfy `n3_C=-P_C/P_n`, followed by automatic
differentiation through the explicit glass, lever, distance and wedge
formulas. To avoid large artificial interval cancellations in the middle
glass, value intervals are intersected with identities valid whenever the
readout hardware remains in `0.9` of the outer hardware box. For example,
the middle-glass denominator equals `3/n2`, and the recovered lever product
equals `alpha_i*(n_i-1)`. **Only value intervals are intersected; derivative
intervals are never narrowed by an unproved equality.**

This is a continuation argument, not an assumption that the desired answer
is already in the box. The path starts at the exact normal identity.
Integrating the enclosed derivatives against the allowed coefficient
errors proves that its displacement plus the inner radius is strictly
less than `0.9` of every outer hardware radius. A first exit would contradict
that bound. All denominators and radicals retain strictly positive physical
margins before any exit, so the local continuation cannot fail earlier.

The source proposal is enclosed independently by the actual zero-wedge
constant plus its projected coefficient error. Its radius is at most
`0.000138177` on each axis, inside the outer source radius `0.00402475`.
The beam-zero proposal is also inside the outer beam box. The full twelve
seed radii and all derivative/margin bounds are saved in the JSON.

## 4. Numerical execution and the remaining rotor obligation

The quintic branch can be isolated by validated bisection on the observed
rational coefficient inputs. A root error at most `1e-20` and a further
explicit-formula evaluation error at most `1e-12` in each normalized
hardware/source coordinate preserve entry. The largest gain from last-index
root error is less than `112`, in the distance coordinate. The JSON records
all eight gains, their domain and positive denominator/radical margins.
The same first-exit argument applies along the additional root-error
segment: the resulting hardware radii remain strictly inside the `0.9`
bootstrap box (below `0.88` in the selected case), so the conditional
root-argument derivative bounds apply throughout that segment.
These are execution allowances; this control does not validate NumPy's
`roots` routine or an arbitrary floating implementation against them.

The physical gate does not prove the estimated rotors meet their claimed
error bound. That is a separate Prony/refinement certificate. Once rotor
errors and numerical errors are supplied, their contributions must be
inserted into the effective record budget above. Larger epsilon or error
budgets are not accepted on the strength of the asymptotic theorem.

For reference, the fixed interval ladder certifies entry at `epsilon=2^-16`
with extra record error `epsilon^3*1e-12`; it is inconclusive at `2^-14`,
`2^-12`, and `2^-10`. At `2^-20`, normalized extra-error factors `1e-11`
and `2.5e-11` pass; `5e-11`, `1e-10`, and `1e-9` are inconclusive. These
are bounds on a selected explicit preseed, not impossibility results for
the full coefficient inverse.

## 5. Reproducibility

Run `python experiments/constructive_preseed_entry_control.py`. The result
is `experiments/results/constructive_tolerances_2026_09_22/preseed_entry.json`.
The selected relaxed-budget case is `epsilon_2m20_budget_ladder[1]`.
The smaller-scale case used by the full18 composition is
`full18_composition_epsilon_2m24_case`, with its numerical allowance in
`full18_composition_epsilon_2m24_execution_allowance`.
All containment arithmetic uses the repository's `ivx` A-fp contract.
No optical record was generated, read or fitted; only formal coefficients
and interval boxes were evaluated. No archive, main.tex or commit was used.
