# Exact identification from timed Risley measurements

**December 24, 2026 · Three ordered prisms · One calibrated screen · 18 unknowns**

Theorem 1 is verified in Lean. The sharp minimum in Theorem 2 is also verified. For any nine distinct exposure times, the formal result excludes at most countably many choices of the tenth time on the whole real line. The manuscript's stronger assertion of finitely many exceptions on each bounded interval uses an external theorem in real analytic geometry.

## Statements to inspect

| Claim | Lean result | Scope |
|---|---|---|
| Optical rigidity | [OrderedComparison.lean](OrderedComparison.lean), `Wedge.Tangent.aligned` and `comparison` | The measured coordinates force the matched angular variations. Both generic descriptions retain the physical order of all three prisms. |
| Global uniqueness from 17 positions | [TheoremOne.lean](TheoremOne.lean), `Wedge.Publication.theorem_one` | For every sampling frequency $s>0$ and the [Table 2 box](TableTwo.lean) with $B(s)=7s/40$, the record image has Hausdorff dimension 18. All duplicate records lie in a relatively closed subset of dimension at most 17. Its full preimage has dimension at most 17. |
| Local identification and ambiguity for any nine distinct times | [TenOptimal.lean](TenOptimal.lean), `nine_positions` | An open dense set of the strict chart with indices above one admits local inverses. A nonempty open set of records has at least two distinct regular physical preimages in the box, even at arbitrarily small positive speed caps. |
| Fewer than ten observations | [LowerResolved.lean](LowerResolved.lean), `resolved_lower` and [TenLower.lean](TenLower.lean), `insufficient` | Every schedule of at most nine exposures, including repeated times, leaves a nonempty open set of ambiguous scanners. |
| Minimum number of exposures | [TenOptimal.lean](TenOptimal.lean), `minimum` and `ten_optimal` | The least number permitting generic global identification is ten for every positive cap. One schedule of ten works for all such caps. |
| Selection of a tenth time | [TheoremTwo.lean](TheoremTwo.lean), `sharp` and `inside_interval` | Any open interval of positive length contains a suitable new time. A single countable exceptional set suffices on the whole line, simultaneously for all positive caps. |
| Dimension at a good tenth time | [TimesTameFinal.lean](TimesTameFinal.lean), `Wedge.Tame.ten_countable` | The ten-position image has dimension 18. Duplicate records and ambiguous scanners each have dimension at most 17. |
| Finitely many exceptional times on a bounded interval | [TheoremTwo.lean](TheoremTwo.lean), `finite_version` | **Conditional in Lean.** The only extra argument is `Formula.BoundedParametrization`. The external step is described below. |

The model uses exact two-coordinate positions with their known times. The strict Snell, forward propagation and positive travel conditions are imposed at the measured exposures. Angular representatives lie in $[0,2\pi)$. A zero wedge or unit index is allowed for a competing explanation. The proofs make no claim about efficient inversion, noise tolerance, all individual scanners, or unordered drawings.

## How the proofs connect

**Seventeen positions.** The two rank witnesses yield coordinate derivations on generic descriptions. [TangentCommon.lean](TangentCommon.lean) and [TangentConstant.lean](TangentConstant.lean) relate the phase and rate derivatives over the same measured field. [TangentBlock.lean](TangentBlock.lean) derives the corresponding single-rotor equations. [TangentTerminal.lean](TangentTerminal.lean) supplies two fields in which the last glass index and wedge magnitude can be varied independently. [MixedResolve.lean](MixedResolve.lean) eliminates mixed motion. [PairedExtension.lean](PairedExtension.lean) and [PairedDescent.lean](PairedDescent.lean) pass from the comparison to rational optical readouts. The older conditional theorem in the [preceding study](../rigidity_2026_12_24/README.md) is historical. The proof here uses a comparison in a common extension field.

The [boundary polynomial](BoundaryExclude.lean) vanishes when a wedge is flat or its glass index is one. Together with the reconstruction denominator it gives a closed set in record space. Intersecting that set with the actual record image gives the required relatively closed exceptional set. [TableImage.lean](TableImage.lean) checks that the physical box has an 18-dimensional image. The comparison also holds on the larger strict half-rate window $|N_j|< s/2$ under the other hypotheses of [VerifiedSeventeen.lean](VerifiedSeventeen.lean).

**Nine and ten positions.** [PhysicalFoldQuadratic.lean](PhysicalFoldQuadratic.lean) proves divisibility of the physical residual by the square of the wedge scale. [PhysicalFoldLimit.lean](PhysicalFoldLimit.lean) computes the limiting coefficient from the three transmitting stages. [VerifiedSeries.lean](VerifiedSeries.lean) verifies the speed expansion through degree eight with a continuous remainder. [CoeffJets.lean](CoeffJets.lean) and [PhysicalFoldMatch.lean](PhysicalFoldMatch.lean) identify the two derivatives used by the exact fold certificates. The two regular preimages persist for every distinct nine-time schedule. Their incident beam directions can be chosen to differ.

For the upper bound, the proof first controls competing descriptions outside a lower-dimensional set, then controls the coincidence times of each pair. The countable-time result is independent of the real analytic cell decomposition theorem. It also avoids the separate claim in Appendix A.6 that the generic first-nine fibers are finite on bounded priors. The [arbitrary-time fiber bound](ArbitraryRivalDimension.lean) gives countability. Finite fibers in a single rate window are already verified for [nine uniform times](../rigidity_2026_12_24/NineExperiment.lean).

## Why the remaining finite assertion holds on paper

[FormulaReduction.lean](FormulaReduction.lean) describes the set of triples $(x,y,t)$ consisting of distinct admissible scanners with identical nine observations and an additional coincidence at time $t$. Lean checks its boundedness for a fixed cap and a bounded interval and constructs its description using [FormulaLanguage.lean](FormulaLanguage.lean). This language uses globally real analytic functions of the 37 input coordinates, real arithmetic, total division, square roots, absolute values and finite Boolean tests. The scanner construction includes all [strict inequalities at each stage](FormulaStage.lean).

Here is the external argument for `BoundedParametrization`. Enclose the bounded set in a closed cube and rescale to the unit cube. Each globally analytic generator restricts to an analytic function on a neighborhood of that cube. The remaining scalar operations have semialgebraic graphs, including the conventions for division by zero and the real square root of a negative input. Hence the set is definable in the real field with restricted analytic functions. Analytic cell decomposition partitions it into finitely many analytic cells. Each cell is parametrized over a connected open domain in its free coordinates, with analytic coordinate functions. This follows inductively by retaining an interval coordinate and substituting a graph coordinate. A point uses a zero-dimensional domain. The resulting images cover the set, which suffices for the weaker dense-cover condition in [TimesTameAtlas.lean](TimesTameAtlas.lean).

For the external theorem, see L. van den Dries and C. Miller, [*Geometric categories and o-minimal structures*](https://people.math.osu.edu/miller.1987/newg.pdf), §4.2 and the paragraph immediately following it on analytic decomposition for the restricted analytic structure. The general cell decomposition theorem has not been formalized in this chain.

Lean checks the rest of the argument. Each exceptional time labels a relatively open patch of the incidence set. A piece with analytic time coordinate that meets such a patch must have constant time throughout, by the analytic identity principle. There are only finitely many pieces. The premise is a named argument of `finite_version`. The unconditional statements `sharp`, `minimum` and `theorem_one` do not take it.

## Reproduction

The new study contains 180 Lean modules and 577 named dependency reports. The timed chain totals 331 inputs and 1,162 reports. These totals count checks, including intermediate results. Read each theorem's hypotheses as well as its printed dependencies.

The [source manifest](verification.json) pins the study and its prior evidence. The [saved output](Proofs.log) records every report. The source audit rejects admitted proofs, custom axioms, compiler-trusted decisions, warnings, stale hashes and missing reports. The commands below use the repository root. The first audits saved evidence and regenerates the fold certificate. The second rebuilds the timed modules in a fresh temporary directory and checks the joint import. It requires Lean 4.33.0 and a prebuilt Mathlib checkout at `db584cd6d46c92f209a44c0f1c829460d327499d`.

```powershell
python -B research/full18/alignment_2026_12_24/verify_alignment.py
python -B research/full18/alignment_2026_12_24/verify_alignment.py --mathlib-root C:/workspace/WedgeLean/cache --jobs 2
```

This run compiled the new modules against the existing checked dependencies outside the repository. A joint import reproduced the 577 reports. Lean's bundled `leanchecker` also replayed the declarations of the comparison, physical fold, main identification and timing endpoints against their imports. The 151 earlier inputs were audited from their saved evidence. The earlier drawing study remains a separate verification target.
