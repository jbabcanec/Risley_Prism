> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_CENTER_GEOMETRY_2026_09_17.md)

# Remove the universal center search using exact coordinate projections

September 17, 2026. Mathematical reduction of the existing all18 accuracy
question. No optical evaluation or archived-case recovery is used. This is
conditional-center geometry, an established set-membership idea; the useful
specialization here preserves the repository's strict native tolerance and
nonclosed physical domain. It does not compute the missing global projections.

## Exact statement, including open physical boundaries

Let S be a **nonempty bounded** compatible set in the eighteen native physical
coordinates. Keep the same observation, model, prior and allowance throughout.
Let tau_j > 0 be the requested native tolerances. Put

    L_j = inf {x_j : x in S},    U_j = sup {x_j : x in S}.

Record two attainment flags per coordinate: l_j says some point of S has
x_j=L_j, and u_j says some point has x_j=U_j. The extremizers need not be the
same physical point. No convexity, local injectivity, separated speeds,
nonzero wedges or positive-dimensional-fiber exclusion is assumed.

For the nonstrict requirement |c_j-x_j| <= tau_j for every x in S, the set of
allowed centers in ambient native-coordinate space is exactly

    B = product_j [U_j-tau_j, L_j+tau_j].                 (1)

For the actual **strict** requirement |c_j-x_j| < tau_j for every x in S,
use the same interval endpoints, with the following endpoint types:

* The lower endpoint U_j-tau_j is excluded iff u_j is true.
* The upper endpoint L_j+tau_j is excluded iff l_j is true.

Thus strict pointwise accuracy does not always mean an open box. At an
unattained supremum, equality to the limiting tolerance is permitted.

**Theorem.** An accurate compatible physical estimate exists exactly when
S intersects B. An arbitrary-vector estimate exists exactly when B is
nonempty. Every point in the corresponding intersection is an accurate
estimate under the stated convention.

**Proof.** For every x in S, x_j-c_j <= tau_j is equivalent to
c_j >= U_j-tau_j; the opposite inequality gives c_j <= L_j+tau_j.
For strict comparison, c_j=U_j-tau_j fails precisely when U_j is attained;
if it is not attained then x_j<U_j for every x. The lower extremum is
identical with signs reversed. Intersect these conditions over coordinates,
and then with S when compatibility of the output is required. This reasoning
also handles reversed endpoints and singleton intervals with open endpoints.
Nonemptiness of S is an explicit prerequisite. QED.

The compatible set may be disconnected or singular. All eighteen unknowns
remain in S and in the final physical reconstruction. The box B is a constraint
on a candidate output, not an outer approximation of the compatible systems.

## Consequence for the decision engine

The quantified question in `exact_recovery_queries.py` need not be the primary
computational formulation. An exact alternative is:

1. Decide compatibility; classify an empty set separately.
2. Compute each of the eighteen one-coordinate projections of S, or just their
   infimum, supremum and endpoint-attainment flags.
3. Form B with the exact native tolerances and endpoint conventions above.
4. Solve one additional **existential** compatibility problem constrained to B.
   A witness reconstructs all18 parameters. Proved infeasibility proves no
   accurate compatible estimate. An unfinished computation remains unresolved.

There are eighteen projections, equivalently thirty-six global extremal
problems. The statement is **not** that thirty-six SAT calls suffice: exact
endpoint computation can require elimination, optimization, isolation and
attainment decisions. The final query contains only one optical system.
This removes the need for a simultaneous existential center and universally
quantified competing optical trace **after** global projection is done. It
does not remove the hard global optical calculation.

For the exact fixed-grid graph, project the monotone transformed coordinate
instead of the native atan coordinate. Its projection is semialgebraic with
algebraic finite endpoints. The inverse chart is continuous and strictly
increasing on the original prior, so it preserves extrema and attainment.
Native tolerance comparisons can then reuse the tangent-difference identity
and isolated tolerance constants in `exact_native_accuracy.py`. Ghost vectors
of coordinate extrema must satisfy the coordinate prior but need not be
jointly physical; no trace should be attached to them. Mixed strict/nonstrict
one-sided endpoint comparisons require an extension to that API. This note
does not claim the existing API already implements them.

For eta=0, do not replace exact consistency with a rounded simulation record.
For the archived rule, rational 1/1000 and binary64 `.001` remain different
input conventions. This theorem works with either explicitly specified value.

## A finite obstruction theorem, and its exact limitation

If every coordinate extremum is attained, select a physical witness for each
minimum and maximum. Their union W contains at most 36 systems and gives
exactly the same box B as S. Consequently:

    S intersect intersection_{w in W} {c: |c-w| < tau} = empty

is a complete strict-accuracy obstruction for compatible centers. Replace
strict by nonstrict for that convention. This requires a global proof of the
extrema (or some other proof that the witness constraints already exclude S),
not merely collection of 36 local optima. Compact nonempty S suffices for
attainment; the original strict physical branch need not be compact.

The usual greater-than-2*tau pair-separation obstruction is not complete when
the output must be compatible. For
S={(0,0),(2,0),(1,2)} and tau=(11/10,11/10), every pair is separated by
less than 2*tau, and the ambient center (1,1) is accurate. None of the three
compatible outputs is accurate. Witness cuts together with the constraint
c in S can prove the obstruction, even though the pair-separation test cannot.
This example does not claim that three witness points are necessary.

**Noncompact counterexample to finite witness termination.** Let S=(0,1]
and tau=1/2 with strict accuracy. The supremum is attained and the infimum
is not. The center constraints are c>1/2 and c<=1/2, so no center exists.
But for any finite W subset S, with minimum a>0, the point
c=1/2+a/4 belongs to S and is within 1/2 of every point of W. Thus no finite
collection of counterexamples proves the obstruction through center cuts
alone. A generic counterexample-guided loop is not a complete substitute for
the attainment-aware projection step.

Another boundary check: S=(0,2), tau=1 has the strict center c=1, even though
its worst-case supremum error equals one. S=[0,2] at the same strict tolerance
has no center. A uniform positive accuracy margin is a stronger requirement
than the pointwise strict statement on a nonclosed set.

## What a verified numerical implementation could do sooner

Exact extrema are not needed for a one-sided success certificate. Verified
global outer bounds Lminus_j <= L_j and U_j <= Uplus_j give the conservative
open center box

    product_j (Uplus_j-tau_j, Lminus_j+tau_j).

A verified physical candidate inside it is accurate. Conversely, verified
compatible witness points produce necessary center constraints; proving their
intersection with S empty is a valid obstruction. Alternate these two tasks
and reuse the exact affine fibers and global exclusion tools. Retain endpoint
projection as the boundary fallback. No finite practical runtime follows.

This provides a target-oriented way to spend global search effort: extremize
the physical coordinates that block the output tolerance, rather than demand
a complete visual reconstruction of every component of S. Whether it is
faster for Risley optics is unmeasured.

## Sources and checks

Conditional Chebyshev centers and worst-case set-membership estimation predate
this project: [Kacewicz, *Optimal and suboptimal algorithms in set
membership identification*](https://www.tandfonline.com/doi/full/10.1080/13873950500068575).
The direct proof above supplies the finite-dimensional weighted infinity-norm
specialization with attainment-aware strict boundaries; no novelty claim for
Chebyshev-center theory is made.

Exact synthetic controls are in
[center_projection_control.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/center_projection_control.py).
They compare the original quantified condition with the reduced center box
on closed/open intervals, algebraic boundaries, disconnected sets and an
eighteen-coordinate example. They are not optical performance evidence or
independently replayable proofs of Z3's answers. See the saved report in
`experiments/results/outside_2026_09_17/center_projection_control_v3.json`.
The initial report and initial source copies are preserved alongside it:
seven reduced controls were rejected because constant-only integer arithmetic
violated the backend's Real-only input contract. The correction makes rational
constants explicitly Real; it changes neither the theorem nor optical code.
The second report retains one remaining rejection for the same reason at the
circle's negative endpoint. The final control also gives that endpoint a Real
literal. Both earlier reports and their source versions are preserved.
