# Lean verification of passive identification

December 22, 2026 · Coupled vector Snell model · 17 positions at 20 Hz

**Lean verifies generic local identification for the exact scanner. Global uniqueness from 17 positions is still open in Lean.** The main statements are [generic_ranks and generic_local_nine in WitnessTheorem.lean](WitnessTheorem.lean). They have no unproved hypotheses about derivative limits, rank, or connectedness.

## What the result says

On one screen measure both coordinates at \(k/20\) seconds for \(k=0,\ldots,16\). Use the signed angular chart with principal wedge and launch angles, glass indices above one, and strict forward transmission and traversal at those 17 exposures. This is the set `allowed` in [NativePersistence.lean](NativePersistence.lean). The chart allows zero wedge angles and does not impose the narrower hardware box on the entire domain.

On an open dense subset of that domain, the native Jacobian \(J\) has rank 18 and \([J,DJ]\) has rank 33, where \(D\) multiplies each coordinate by its tick number. On an open dense subset with both ranks, **the first nine exact positions determine all 18 native parameters in a neighborhood of the scanner**. The neighborhood can vary by scanner. The proof also places a full-rank witness strictly inside the common hardware ranges.

Nine spots give eighteen scalar observations. A local inverse means two nearby settings in the same guaranteed neighborhood cannot produce the same record. It still allows a remote setting to do so. The [nine-time fold argument](../fold.md) concerns that different issue. These results give no numerical noise tolerance, measured-data fit, or algorithm for locating the correct neighborhood.

The proof uses an analytic family of three-prism scanners and requires no measured traces.

## How Lean connects the model to the ranks

| Step | Checked result |
|---|---|
| [AnalyticStage](AnalyticStage.lean) and [FiniteChart](FiniteChart.lean) | The positive-root three-stage vector Snell map is real analytic on the open strict domain. The finite clock is part of the map. |
| [GermJet](GermJet.lean), [GermRay](GermRay.lean) and [RealStages](RealStages.lean) | For wedge scale \(t\) and hardware variation \(s\), quotient by the local ideal \((t^3,s^2)\). This retains \(t^2s\). The real derivative of the discarded terms, divided by \(t^2\), tends to zero. The actual launch and three stages satisfy the projected equations. |
| [ScaledColumn](ScaledColumn.lean), [ScannerLimit](ScannerLimit.lean), [GermQuadratic](GermQuadratic.lean), [GermInverse](GermInverse.lean) and [ColumnRates](ColumnRates.lean) | A compensated source cancels the beam drift. The proof differentiates the normalized response including the three beam terms and six self and cross coefficients. |
| [RealFractions](RealFractions.lean), [WitnessValues](WitnessValues.lean) and [WitnessRank](WitnessRank.lean) | Lean compares all \(33^2+18^2=1413\) rational entries with the formulas checked by the integer certificates, then proves simultaneous nonsingularity for sufficiently small positive scale. |
| [WitnessClock](WitnessClock.lean), [NativePath](NativePath.lean), [CentralPath](CentralPath.lean), [InteriorPath](InteriorPath.lean), [SmoothPath](SmoothPath.lean) and [PathVelocity](PathVelocity.lean) | All variations arise from native hardware paths meeting at one physical scanner. The 20 Hz rotation law and the three phase velocities are verified. |
| [WitnessDirections](WitnessDirections.lean), [WitnessBlocks](WitnessBlocks.lean), [NativeRank](NativeRank.lean), [WitnessFactors](WitnessFactors.lean) and [NativeJacobian](NativeJacobian.lean) | The measured minors factor through the actual Jacobian. The exact phase and speed identities give the upper rank bound. The normalized columns also realize the tangent phase characterization at the witness. |
| [NativePersistence](NativePersistence.lean) and [WitnessTheorem](WitnessTheorem.lean) | Shrink wedges in reverse physical order, rechecking all downstream flat plates. The flat parameter set is convex. Analytic continuation propagates the ranks, and the inverse function theorem gives local identification. |
| [WitnessTheorem](WitnessTheorem.lean) | `nine_independent` proves that a real polynomial vanishing on the first eighteen scalar outputs on any open patch must be zero. `graph_prime` proves primality of the complex polynomial relations of the physical graph, encoded by eleven sine/cosine pairs, seven linear coordinates and 34 observations. |

## Reproduction

The [full run log](verification.txt) records 240 axiom reports across 51 Lean inputs. The [source manifest](verification.json) records the exit status. The manifest also binds the input hashes, proof sources, checker and proposed matrix generator to that run. Neither file is a proof of the outstanding hypotheses.

Run from the repository root with Python 3.10 or later, Lean 4.33.0 and the Mathlib revision in [the pinned manifest](../../../../archive/independent-axis/formal/lake-manifest.json). For a complete run, pass the root of a built Lake project with the pinned Mathlib. Compiled outputs go to a temporary directory outside Dropbox.

~~~powershell
python -B research/full18/passive_uniqueness_2026_12_13/lean/check.py --mathlib-root "$HOME/lean/risley"
~~~

If the external build has no `.lake` but the pinned `.ltar` cache is available, the following is the alternative used on this machine. The example uses a fresh temporary directory. It requires several GB of free space. No network or repository build is needed.

~~~powershell
$build = Join-Path $env:TEMP ("WedgeMathlib-" + [Guid]::NewGuid())
New-Item -ItemType Directory -Path $build | Out-Null
$prefix = lean +leanprover/lean4:v4.33.0 --print-prefix
Get-ChildItem "$HOME/.cache/mathlib" -Filter "*.ltar" -File |
    ForEach-Object { $_.FullName } |
    & (Join-Path $prefix "bin/leantar.exe") --jobs 3 -C $build -x -
if ($LASTEXITCODE -ne 0) { throw "Mathlib extraction failed" }
python -B research/full18/passive_uniqueness_2026_12_13/lean/check.py --mathlib-root $build
~~~

The recorded run used `--jobs 4` to check independent modules in parallel. Omit this flag to use one Lean process at a time. Omitting `--mathlib-root` runs only the core algebra, optical and integer matrix checks. Use `--only bridges`, `--only 18` or `--only 33` for a subset. The driver reports a SHA-256 for each input to Lean, checks the exit status, and rejects warnings, incomplete axiom output, or dependencies beyond `propext`, `Classical.choice` and `Quot.sound`. The generated Ranks source includes both matrices and the full proof in [RankCertificate.lean](RankCertificate.lean).

## Initial checks

1. [RankCertificate.lean](RankCertificate.lean) gives explicit rational formulas for the two limiting matrices in [the rank proof](../rank_bridge.md). For the original clock, take the first 33 coordinate rows of \([U,DU,D^2P]\) and, separately, the first 18 rows of \([U,DP]\). The latter uses the first nine exposures. The formulas use the stated half-angle tangents, indices, gap, screen distance, and hardware derivatives. The kernel checks injectivity of both square matrices over any characteristic-zero field. This checks full column rank without relying on a determinant algorithm.
2. [PhaseBridge.lean](PhaseBridge.lean) takes \(J=[A,B,DB]\) and injectivity of the coefficient map \([A,B,DA,DB,D^2B]\) as inputs. It proves injectivity of \(J\) and identifies the phase image as exactly the \(v\) in the tangent image with \(Dv\) also in that image. Two such decompositions with the same tangent image have a common bijective change of phase and speed variations. It is linear for linear phase blocks. This is a pointwise result.
3. [OpticalBridge.lean](OpticalBridge.lean) derives the terminal position and line equation from tilted-plane intersection and the Snell momentum relation. With the two specified conjugation actions, nonzero guards and equal propagated spots, it proves that the incident transverse momentum and surface slope are parallel. Thus nonparallel vectors exclude that candidate under those hypotheses. The actions encode flips of the two square roots in [the optical proof](../optical_rigidity.md), not operations on individual measurements.

### What Python supplies

[check.py](check.py) imports the rational witness from [check_rank_bridge.py](../check_rank_bridge.py), clears each row's denominators to form an integer matrix \(M\), and proposes an integer matrix \(L\) with \(LM\) diagonal. Lean independently recomputes the fractional entries, checks all denominators and row scales, checks the cross products against \(M\), and verifies the diagonal identity with every diagonal entry nonzero. It proves that these identities imply injectivity of the formula-defined matrix. The generated declarations are `Wedge.Minor.Case18.full_column_rank` and `Wedge.Minor.Case33.full_column_rank`. The numerical propositions use `decide +kernel`.

The first-nine check originally used zero-based columns 24 through 26. At this witness \(U\) has two offset columns, two compensated beam columns, three horizontal and three vertical amplitude columns, and five hardware columns. Hence \(P\) uses columns 7 through 9 and \(DP\) uses columns 22 through 24. The corrected determinant is 651 modulo 1009. The original 767 applies to a different minor. The 33-column determinant remains 78 modulo 1009. As a negative test, substituting the old columns gave an invertible matrix but Lean rejected its entry agreement.

## Supporting lemmas and conditional global results

| File and endpoint | What follows | What is required |
|---|---|---|
| [SnellJet.lean](SnellJet.lean) · `normalized_triple` | Propagating through the three exact tilted interfaces yields the normalized quadratic expression with the source term, levers and cross terms. | A commutative ring with \(e^3=0\), the ray equations, inverse lever and index relations, and unit guards selecting the flat forward root. |
| [RankPersistence.lean](RankPersistence.lean) · `both_persist`, `rank_from_expansions` | The verified minors stay nonsingular under entrywise convergence. Analytic continuation gives an open dense full-rank locus for such a family. | An open connected chart, analytic entries and a physical path realizing the normalized derivatives with a regular remainder. |
| [SliceAlgebra.lean](SliceAlgebra.lean) · `rationalLinear` | Both blocks have the same invertible linear change with rational entries. | A finite extension, Euler derivations, rank, common tangent image, nonzero coordinates and both chart chain rules. |
| [RotorRadical.lean](RotorRadical.lean), [RotorField.lean](RotorField.lean), [RotorChart.lean](RotorChart.lean), [RotorCubic.lean](RotorCubic.lean) | A fixed-input rotating exit has a nonsquare radical on each positive power cover. The projected harmonic also has cubic independence. | The specified frozen field, rotating coordinates, nonvanishing guards and nonisotropy. |
| [GlassLevels.lean](GlassLevels.lean), [SplitLevels.lean](SplitLevels.lean), [WedgeOrbit.lean](WedgeOrbit.lean) | Only finitely many exceptional glass levels or split quadratic roots can occur in a fixed finite extension. A suitable infinite orbit excludes the exit radical. | A finite extension of the rational function field, the split factorization, a lift for a putative witness and the stated orbit property. |
| [EulerExponents.lean](EulerExponents.lean) · `fromPolynomial` | A power law satisfying the Euler derivative equation and a polynomial relation has rational exponent. | An actual derivation on the relevant field, the derivative law and a nonzero polynomial relation over constants. |
| [RadicalTower.lean](RadicalTower.lean) · `axisFromSimpleLevels` | Odd orders separate the two square roots. A mismatched final axis would force the incoming ray parallel to the face slope. | The nested fields, root equations and existence of places with the stated simple zeros. |
| [AngularStages.lean](AngularStages.lean) · `secondAxis`, `firstTwo` | A mixed second axis forces parallel slopes. The signed terminal input determines both earlier stages up to signs. | The indicated rotor slices, unit directions and exclusions of radicals from the corresponding fields. |
| [SpatialRecovery.lean](SpatialRecovery.lean) · `signRemovalFromTower` | The varying line recovers centers, the tower removes the last two signs, and the common nonzero gap removes the first. | The two connected stacks, moving-line conditions, upstream field data, angular matches and identical output. |
| [TerminalQuadratic.lean](TerminalQuadratic.lean), [RotorAlignment.lean](RotorAlignment.lean), [EulerHarmonics.lean](EulerHarmonics.lean) | The differential rotation laws imply sparse harmonic independence. Projected line equality then fixes terminal mode, angular offsets up to sign, squared slope, squared index and normalized axial direction. | The angular model over a common field, irrationality of the first exit radical, nonzero guards and generic nonisotropy. |
| [OrderedOptics.lean](OrderedOptics.lean) · `recoverHarmonic` | A single identity of the propagated spots as functions determines ordered faces, squared indices, gap, distance, entrance point and internal slope. | Recognized axes, specified field towers, frozen and varying quantities on the rotor slices, nondegenerate phases and equal outputs as germs. |
| [Descent.lean](Descent.lean) · `descend17` | All listed coordinates at all 17 ticks belong to the observation field. | A finite graph field extension in characteristic zero and a `SliceWitness` for each distinct pair of embeddings and tick. |
| [PhysicalReadout.lean](PhysicalReadout.lean), [RealReadout.lean](RealReadout.lean) | The first two ordered face vectors, squared indices, entrance data and distances determine the 18 native coordinates. Both phase conventions and the 20 Hz speed bound are checked. | Positive glass and forward rays, active faces, the respective allowed angle chart and equality of the optical invariants. |
| [Identification.lean](Identification.lean) · `from_local_formulas` | A local analytic readout with common nonzero denominator extends to uniqueness on an open dense denominator locus. The competitor may initially be singular or have flat rotors. | An open connected chart, analytic inputs and local formulas in the actual record for each optical coordinate. The true scanner must have active rotors. |

### Alternative terminal argument

The checked proof compares two quadratic equations for \(k=H/Z-1\) directly. After aligning the angular variable, equality of one component of the spot relative to its center gives \(k'=\lambda k\), with \(\lambda\) in the rotor field. Irrationality of \(k\) separates both coefficients. Comparing the resulting cubic in the projected direction determines the glass and slope. This avoids a separate comparison of the branch divisors in §4 of [the written optical proof](../optical_rigidity.md). The earlier argument establishing which radicals are irrational still needs its own hypotheses.

## Unproved connections

1. **Competing explanations.** Form the function field of the checked physical graph and its observation subfield. Prove finiteness of their extension, construct the relevant derivations, and transfer the real rank and chain rules to competing embeddings. The lower bound on independent outputs and the prime relation ideal start this argument.
2. **Optical slices.** Supply the rotor coordinates, extension and symmetry conditions for the varying upstream cases. Use the resulting radical exclusions and phase transformation to construct a `SliceWitness` for every competing pair. An identity of individual observations does not automatically give a phase identity.
3. **Specialization.** Turn field descent into numerator and denominator functions on the physical chart. Prove nonvanishing at a witness, cover boundary and singular competitors in the priors, and bound the dimension of the exceptional set. Open density alone gives no such dimension bound.

These proofs address the 17-position problem. The sharp ten-exposure result, missing timestamps, and practical stability at measurement error are separate.
