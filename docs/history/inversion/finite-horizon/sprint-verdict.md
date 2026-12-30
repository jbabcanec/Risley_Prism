> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_SPRINT_VERDICT_2026_09_17.md)

# T5 sprint verdict: the completion test was not passed

September 17, 2026. The user locked this sprint to an existing target:
**T5, complete global localization from the finite scan.** The acceptance
criterion was not weakened, split into replacement checklist items, or changed
to completing a collection of supporting lemmas. T10 remains deferred.

**Verdict: T5 remains open. No remaining major target was crossed off.**

We obtained a complete affine extremum cover and exact conditional substeps.
We did not compute the full compatible nonlinear set, supply useful all-case
confinement, or give a complete accuracy decision for an optical observation.
No optical evaluation, optical inverse decision, observation-array read,
archive input or recovery campaign occurred. Historical counts are unchanged.

## The strongest constructive result

[T5_AFFINE_EXTREMUM_COVER](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_AFFINE_EXTREMUM_COVER_2026_09_17.md) proves that
every attained minimum and maximum of all eighteen native coordinates has a
witness at a vertex of its four-variable affine fiber. Four active band rows
therefore give a finite set of signed Cramer charts covering all 36 extrema.
Replacing selected bands by their endpoint equalities and applying the exact
cofactor criterion completes the charts at zero determinant without inventing
infeasible points. Lower-rank faces retain their actual compatible fibers.

This coverage is rigorous on a compact compatible set, supplied here by the
existing moderate-observation condition |y_i|+eta_i<=50 at every retained
coordinate. It does not assert attained extrema on arbitrary open physical
domains. The original full18 prior is retained within the declared observation
class; no parameter is supplied from truth.

The remaining step is global nonlinear feasibility and extremization on those
charts. It cannot be replaced by an assumed well-conditioned active basis:
an exact synthetic family has active determinants tending to zero despite the
augmented prior matrix retaining an identity minor. Nor does a generic
critical-point list suffice: abnormal stationarity can retain an entire
singular feasible set. The explicit atlas is a coverage theorem, not a useful
enumeration algorithm. Its unfiltered row/endpoint count for 400 scalar
observations already exceeds seventeen billion; this is not a runtime lower
bound or a recommendation to enumerate them.

## The other routes and their actual limits

[T5_TERMINAL_ROTOR_REDUCTION](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md) makes
the last rotor's conditional reconstruction exact. On the noiseless declared
grid, two nonzero normal samples determine its speed, signed wedge and phase,
subject to every later sample and the original priors. Zero wedge retains its
whole speed/phase fiber. With noise and fixed speed, the allowed initial normal
is an intersection of rotated rectangles and one of two convex disk sectors.
The full output bands are retained, including clipped attainable endpoints.

That route still has fifteen coupled outer unknowns. Its differential is only
a positive row rescaling of the original observation Jacobian. Positive last-face
twist does not establish upstream injectivity. Combining this representation
with four-affine elimination cannot simply subtract four more dimensions.

[T5_BUFFERED_EXCHANGE](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_BUFFERED_EXCHANGE_2026_09_17.md) controls the number
of repeated center/counterexample queries: inner radius .0009 and strict
target .001 require at most 325 counterexample additions, retaining at most
36 witnesses. Every query must already be answered globally and exactly.
Failure at .0009 is not an impossibility certificate for .001. Two-sided
exchange eventually decides the original target away from exact minimax
equality, conditional on terminating global queries. Exact equality remains
an additional obligation. The 325 count is not an optical runtime result.

[T5_FINITE_HORIZON](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_FINITE_HORIZON_2026_09_17.md) tests an outside algebraic
observability route. A plateau of output-difference ideals at one fixed state
can later restart. A paired-state invariant ideal supplies the correct
polynomial stopping certificate, but no 200-sample optical horizon was proved.
A synthetic rotating system with principal-root outputs shows why strictly
regular sampled roots alone cannot replace a common invariant analytic domain.
This is a limit on the inference, not a new optical ambiguity theorem.

## The remaining computational obligation

The exchange center and adversary queries reduce to the same concrete task:
intersect the complete compatible full18 set with native coordinate intervals
or a one-coordinate violation region, then either construct a certified
compatible explanation or certify that the intersection is empty. There are
36 coordinate directions for an adversary. Affine fibers and their rank
changes are now accounted for exactly; the unresolved search remains in the
fourteen nonlinear coordinates of the affine formulation.

A positive-gap exclusion theorem alone cannot construct witnesses in singleton
or singular exact fibers. Numerical failed searches cannot prove emptiness.
Exact equality and nonattained extrema outside the compact observation class
also need their complete treatment. Existing general algebraic decidability
already covers these questions in principle; citing it again would not pass
the locked T5 gate or establish useful computation.

The next substantive work must solve that global nonlinear query and boundary
problem, or establish a stronger optical structure that removes it. Further
conditional inverses, another excluded region, or larger control counts do
not count as crossing off T5.

## Evidence

The new primary control reports pass: affine atlas 82,
buffered exchange 180, finite-horizon audit 68, terminal rotor 80; total 410.
They are exact polynomial, rational, finite-field and synthetic checks, not
optical benchmark results. Independent mathematical reviews checked the new
arguments. No full Lean formalization is claimed.

The living status files were snapshotted before this update. The sprint audit
under `experiments/results/t5_sprint_2026_09_17/` binds new proofs and controls,
checks prior artifact preservation, and records the unchanged completion verdict.
