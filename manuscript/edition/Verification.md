# Verification notes for the December 24 manuscript

These notes describe the audited [working manuscript](main.tex). The [frozen draft](../current/README.md) preserves the previous text. See [Audit.md](Audit.md) for the independent numerical checks and their limits.

## Status of the two main results

Lean verifies Theorems 1 and 2 for the ordered three-prism model with exact two-coordinate measurements. For uniform sampling, the proof applies at every sampling frequency $s>0$ with the bounds in Table 2, including $B(s)=7s/40$. It treats singular competitors and bounds the Hausdorff dimensions of the exceptional records and their full preimage. For freely timed exposures, the proof establishes the sharp minimum of ten and the finite-exception assertion for every fixed positive rate bound. The numerical enclosures use a separate implementation.

## Statement verified for Theorem 2

Fix a positive bound on the magnitudes of the rotor rates and retain the other bounds in Table 2. Ten two-coordinate exposures are necessary and sufficient for generic global identification when their times can be chosen in advance. Any nine distinct times give generic local identification and admit a nonempty open set of records with at least two distinct regular physical solutions. For any such nine times and any bounded interval, all but finitely many choices of the tenth time in the interval give generic global identification. For each such choice, the record image has Hausdorff dimension 18. The ambiguous scanners and the records they share each form a set of Hausdorff dimension at most 17.

## Formalization notes for the authors

[Theorem 1](../../research/full18/alignment_2026_12_24/TheoremOne.lean) • [Theorem 2](../../research/full18/finite_2026_12_24/VerifiedTiming.lean) • [Proof guide and replay commands](../../research/full18/finite_2026_12_24/README.md)

Use `Wedge.Publication.theorem_two` for the finite bound. It has the same conclusion as the earlier `finite_version` and takes no parametrization premise. The exceptional set of times can depend on the nine initial times, the rate cap and the interval. For each remaining time, the exceptional scanner set can depend on that time. The proof gives no explicit count of the excluded times. The earlier `sharp` also proves that a single countable set suffices on the whole line simultaneously for all positive caps.

Theorem 1 has a relatively closed exceptional set in the record image. Theorem 2 bounds the dimensions of ambiguous records and scanners without requiring relative closedness. Both theorems use strict optical conditions at the measured exposures. These statements concern two-coordinate measurements.

## Section 7.5, equation (23)

The revised formulation covers the flat-face exception.

> Fix a rotor whose face has nonzero slope. Suppose its slope vector agrees in the two descriptions at the initial exposure. The vectors agree at every sampled time if and only if $(N'_j-N_j)(t_k-t_0)\in\mathbb Z$ for every $k$. If the wedge angle is zero, the face is flat and its slope vector vanishes for every rotor rate. In that case the optical orientations impose no rate constraint.

At 20 samples/s a flat face gives identical optical slopes for 0 and 1 Hz, although the difference per tick is $1/20$ of a turn. This distinction concerns the optical face. An encoder could still distinguish the shaft angles. The [formal flat-face calculation](../../research/full18/global_verification_2026_12_24/SamplingClock.lean) is independent of the genericity argument.

## Appendix A, following equation (35)

The continuity step explains why the possible rational entries form a fixed finite set locally. Fix a nonzero polynomial relation for a phase multiplier before specializing the other variables. Clear denominators, collect equal monomials and work on a connected neighborhood where a chosen nonzero coefficient survives. On a generic slice, linear independence of the distinct powers forces a collision between two distinct pairs in the fixed finite support. Their second coordinates differ, so the possible slopes belong to a finite set of rational ratios. Continuity extends membership in this finite set from the dense family of slices to the neighborhood. Connectedness gives constancy. This argument requires the fixed relation and its validity on the family of slices.

## Appendix A, recovery of the second axis

Eliminate the alternate exit radical before conjugation. The alternate second output lies on the line through $q'_1$ parallel to $u'_2$. Substituting $q'_2=\tau q_2$ gives $[\tau q_2-q'_1,u'_2]=0$. On the specified common cover, hold the earlier data and $u'_2$ fixed when conjugating the true second exit radical. Subtraction then gives $[u_2,u'_2]=0$ wherever the scalar factor is nonzero. The justification that this conjugation exists over the indicated base field is essential. See the [optical argument](../../research/full18/passive_uniqueness_2026_12_13/optical_rigidity.md).

## Appendix A.6 and the finite-exception step

The following paragraph describes the proof used by Lean.

Consider the bounded set of triples $(x,y,t)$ for which two distinct admissible scanners agree at the nine prescribed times and again at $t$. An exceptional time determines a nonempty relatively open subset of this set on which the time coordinate is constant. The optical conditions reduce to finitely many sign tests on real analytic functions. Near any point of the closure, a locally constant time value at a sufficiently close trial must equal the time coordinate of that point. This follows by local preparation of an analytic equation in a spatial variable and induction on the number of spatial coordinates. A finite subcover of the closure therefore gives only finitely many exceptional times.

The [formal proof](../../research/full18/finite_2026_12_24/README.md) develops the local step directly. The printed proof instead uses restricted analytic cell decomposition and an auxiliary uniform grid on an open interval of common transmission. The two arguments have the same order of quantifiers. The declaration `generic_nine_fibers` also establishes finiteness of the generic first-nine fibers in every bounded prior, including for nonuniform times. The separate result `fixed_scanner_times` fixes a generic scanner first and gives finiteness of its ambiguous times. The latter statement alone would not prove the design assertion of Theorem 2.

## Separate nine-position corollary outside the manuscript

Use the generic nine-position uniform experiment and admissibility conditions of NineExperiment.lean, linked below. Consider one- and two-prism alternatives with 3 mm elements, the same calibrated clock and screen coordinates, principal wedge and launch angles, one-turn initial phases, rates of magnitude less than half the sampling frequency and glass indices at least one. Allow arbitrary entrance points and positive spacings. Require strict transmission and forward travel at the nine measured times. No such alternative agrees with the nine positions.

**Proof.** A plane element of index one changes neither the incident direction nor the line of propagation. Insert such an element ahead of a two-prism competitor, choosing the additional spacing equal to the existing inter-prism gap. Translate the entrance point backward along the incident ray by the extra axial travel. The ray then reaches each original interface at its original point and direction. This yields a compatible three-stage vector with a flat first face. Varying its phase over a full turn produces infinitely many compatible vectors, contradicting finiteness. Apply the construction twice to treat a single prism.

The [combined Lean statement](../../research/full18/rigidity_2026_12_24/NineExperiment.lean) uses the same generic set for local identification, finiteness and both exclusions. This conclusion concerns exact timed data. The mask reproduction problem in Section 6 allows different controls and tolerances.
