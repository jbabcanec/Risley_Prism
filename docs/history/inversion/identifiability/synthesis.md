> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_SYNTHESIS_2026_09_17.md)

# Attack results: a sharp global enclosure, exact ambiguity, and the remaining barrier

September 17, 2026. This executes the mathematical attack agreed after the
outside-perspective synthesis. Three parallel mathematical agents worked on
state contraction, global exclusion, and exact ambiguity; the coordinating
agent derived stronger prior margins and a ray-coordinate chart. Independent
cross-reviews and exact symbolic/scalar controls were used. No stopped optical
campaign was restarted: there were no optical evaluations, inverse decisions,
or new archive reads in this pass.

**The key contraction lemma is now derived, including its sharp limitation.
Physical subdivision alone gives shrinking hidden-ray bounds, with a worst
fourth-root rate. That gives a sound regional exclusion method, but its current
uniform complexity bound fails the practical gate. A separate construction
gives an exact noiseless ambiguity with all three wedges nonzero.**

## 1. What the algorithmic attack actually obtained

[ATTACK_STATE_CONTRACTION_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_STATE_CONTRACTION_2026_09_17.md)
defines an interval operator that never needs a physical midpoint or a known
truth. The shared unknown beam and physical rotors constrain every subsequent
ray. Intersecting computed intervals with proved physical bounds, and using
positive-root ranges rather than derivatives at critical exits, gives explicit
width recurrences.

As the fourteen nonlinear parameter intervals shrink, every direction and
affine observation coefficient interval contracts. The four geometry/source
unknowns retain their entire compatible fiber. They need not shrink merely
because the nonlinear coordinates do. Independent subdivision of hundreds or
thousands of hidden ray variables is not needed for this contraction theorem.

The rate is O(rho^(1/4)) on a finite observation horizon. This is a bound on
computed interval widths, including interval dependency loss, rather than
only on the diameter of exact solutions. Arbitrarily fine conclusions require
arithmetic error to shrink as well; fixed binary64 precision is not the theorem.

An explicit counterexample shows why the earlier reverse-root hull alone was
insufficient: even at fixed physical parameters a broad root hull can admit a
false glass root and hence a false position. Propagating the new state bounds
removes that particular defect. A hull must be narrowed with its parameter
cell before its pointwise exactness can support convergence.

## 2. The fourth-root barrier is a property of the model

The state note constructs two successive critical exits inside the original
prior. Moving the first wedge by epsilon produces a square-root change at
the second exit, then a fourth-root change at the third. Comparing epsilon
with 2*epsilon uses two strictly transmitted systems, so this is not merely
an artifact of admitting a nonphysical endpoint.

The same leading fourth-root term survives into the measured position for an
allowed detector distance. Consequently no larger uniform Holder exponent
can bound the full observation map over this prior. This is a worst-case
forward continuity theorem, not a computational lower bound for inverse
recovery and not a claim that ordinary instances have this behavior.

The stronger prior bounds in
[ATTACK_PRIOR_MARGINS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_PRIOR_MARGINS_2026_09_17.md) are

    chi1 > 1/5,
    Zair1 > 1/2,    Zair2 > 1/12,    Zair3 > 1/440.

The first exit was already known to be uniformly regular; these are sharper
constants. Only the later two transmitted roots can become critical. No
additional calibration or positive later-root margin is assumed.

## 3. A concrete regional exclusion theorem, with a failed practical-cost gate

[ATTACK_GLOBAL_EXCLUSION_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md)
combines two complementary bounds:

- Signed combinations of the projected observation inequalities eliminate
  both source offsets exactly before interval absolute values are taken.
  A positive checked separation excludes every full18 system in a nonlinear
  region, for every allowed geometry and source offset.
- A compact four-variable affine LP supplies a fallback whose residual error
  is controlled by the coefficient widths. It remains valid when a source
  gain is zero at the critical closure, where normalized projected dual
  multipliers can become ill-conditioned.

The resulting lower bound has an explicit error at most C_F(T)*rho^(1/4).
It applies to coordinate-violation regions with their complete affine fibers,
not arbitrary coupled subsets with the same coordinate projections. Excluding
all 36 native-coordinate violation regions would certify an independently
verified candidate's all18 accuracy.

At T=10 the present conservative normalized-width constant is about
5.5531e10. Even an illustrative residual gap of one gives a sufficient dyadic
partition of 2^2058 cells, about 10^619.5. A gap of 1e-5 gives 2^2996 cells.
Neither gap is claimed for any recorded scan. These are conservative sufficient
partitions, not lower bounds on actual work or measured solver timings.
Their interpretation additionally separates the cost of classifying wholly
nonphysical cells, which the residual-gap constant alone does not bound.

**Decision:** this proves a sound adaptive exclusion primitive and conditional
termination. It does not justify uniform fine subdivision as the practical
global engine. A usable guarantee still needs observation-dependent signed
inequalities valid across substantial parameter regions, or structural
localization before subdivision.

Strict boundary cases remain a separate obligation. A unique strict solution
can coexist with a distant compatible point on the closed outer boundary,
preventing every positive residual-gap certificate. Exact boundary/attainment
logic must then supplement the closed interval enclosure. Failure of the
enclosure is never an impossibility or ambiguity certificate.

## 4. An exact noiseless ambiguity with three nonzero wedges

[ATTACK_EXACT_AMBIGUITY_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_EXACT_AMBIGUITY_2026_09_17.md)
constructs a stationary first prism whose wedge, phase and index vary
independently. Exact changes of the unknown beam angles and source positions
preserve the complete ray entering prism two. Two nonzero downstream prisms
rotate at 1 and 3 Hz and produce an explicitly nonconstant scan.

The construction is contained in the original prior. Its first wedge ranges
from 1 to 2 degrees, while all three wedges stay nonzero. Every member gives
the same ideal positions at every time. The two endpoint members alone force
a worst-case first-wedge error of at least half a degree for any estimator,
already at zero noise. More samples or a longer observation cannot remove
this ambiguity. A local stationary prefix of k prisms similarly admits at
least 3k source-compensated shape/index directions under the stated interior
and strict-branch conditions.

This is on the stationary-prefix stratum, not a generic ambiguity with all
speeds nonzero. It does not explain the locally injective archived truth
centers. The note separately excludes elementary two-sample normal aliases
for nonzero wedges in the original speed/phase prior, without pretending the
latent normals have been recovered from positions.

## 5. Two structural alternatives, with their remaining obligations

[ATTACK_RAY_COORDINATES_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_RAY_COORDINATES_2026_09_17.md)
recovers a face smoothly from its incoming and outgoing rays. For scaled
incoming glass ray (x,B) and outgoing air ray (u,t), set sigma=xu+Bt. The
deflection-vector length is at least n-1, and n^2-sigma>=39/100. Face normals
and position transfers then have regular explicit formulas; criticality
appears as sigma=1. Six reference ray angles can replace six physical angles
off the zero-wedge strata, while all18 parameters remain unknown and must be
reconstructed. Zero wedges retain their phase fibers.

A single regular reference time cannot remove singular behavior at other
samples. A useful adaptive collection of charts and its complexity remain
unproved. This limitation is explicit; the change of coordinates is not
presented as a completed inverse.

[ATTACK_BRANCH_VISIBILITY_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_BRANCH_VISIBILITY_2026_09_17.md)
proves a different structural fact: with the upstream state fixed and the
final rotor phase treated independently, the final position retains the last
transmitted square root's full quadratic function-field extension. A simple
complex critical zero proves nonsquareness even after adjoining the actual
shared two-axis normal coordinates. Positive detector distance prevents
identical cancellation of that optical branch in the measured position.

This establishes a useful noncancellation lemma for a possible branch-locus
identifiability argument. The coefficients/upstream field remain unknown in
the inverse. Recovering that field, finding the physical frequency basis,
handling dependent speeds, and transferring the result to finite samples
are unresolved. No global-identifiability theorem follows from this one
extension calculation.

## 6. Evidence and next mathematical obligation

The accompanying scripts perform exact polynomial or rational scalar checks,
including adversarial signs, zero source gains, critical bounds, and width
recurrences. They do not evaluate optical systems. Initial failed controls
and intervening proof versions are preserved with their hashes. Independent
reviews checked the principal derivations; these are not claimed as new Lean
formalizations of the full results.

The next decisive target is a family of **observation-dependent global
separators** or a **finite-data structural separation theorem**. Either must
exclude substantial sets of distant alternatives without assuming the global
separation it is intended to prove. The new adaptive certificates can verify
such exclusions once found; their current uniform rate does not supply them.

No recovery counts or original-observation classifications changed. There
remain 504 saved recoveries and 15,255 admissible specifications without a
saved recovery in the historical accounting. The new exact ambiguity and
contraction results do not constitute a practical all-case full18 solver.
