# Which prism scans can fill an area?

23 December 2026 · [Lean replay](physical_verification.txt) · [Theorem source](PhysicalStrip.lean) · [Remaining implication](CommonRotation.lean) · [Field results](field_replay/README.md) · [Data](field_replay/scores.csv)

**Lean proves the complete criterion for any choice of zero, one or two active slots in the December three-slot scanner.** With all three active, it proves the criterion for every two-dimensional phase plane that excludes simultaneous rotation. The full three-active converse remains a written proof. The experiments also show a limit to how widely this particular hardware model applies.

## The distinction that matters

A prism is active if its wedge tangent is positive and its index exceeds one. A stationary prism can be active. The *angle* of a flat plate can be ignored even if its optical path matters. Thin means the ideal screen set has empty planar interior.

Think of a motor program as a set of allowed angle triples. One independent direction can move several prisms at different rates. In that case Lean proves the drawing is thin. For two active prisms, if their angles can vary independently over a patch, the screen contains an open patch. This does not say the drawing is thick at every point.

For three active prisms the unresolved situation is specific. Two independent directions are available and the plane they span contains simultaneous rotation of all three. For example, the phases might be \((t,t,t+r)\). The first two prisms are locked together and the third can turn relative to them. The unresolved family also includes triples with three distinct relative rates. An ordinary one-parameter co-rotation \((t,t,t)\) is already covered by the thin direction.

## What Lean checks

Use the unwrapped phase set \(U=s+[0,1]w+V\) in radians, with \(V\) any real linear subspace of \(\mathbb R^3\). Let \(P\) keep the active coordinates. The target equivalence is

\[
\operatorname{int} F(U)=\varnothing \quad\Longleftrightarrow\quad
\dim P(\mathbb Rw+V)\leq 1 .
\]

The formal statement uses the vanishing of all active-coordinate two-by-two minors on generator pairs. This is the elementary rank test for the right side. It includes \(V\)-against-\(V\) pairs even when \(Pw=0\). A continuous strip and a finite camera image have different information. Every finite set is thin.

| Lean result | Scope |
|---|---|
| [december_hardware_angles](Launch.lean) and [snell_prior](SnellLaw.lean) | Source offsets, 6 mm launch, 2° component tilts, 18° wedges, indices 1 to 1.55, common gaps 0.5 to 15 mm and screen distance 20 to 200 mm imply the working bounds. The exact Snell roots and outgoing norm bounds hold at every motor angle. |
| [physical_thin_of_active_line](SnellAnalytic.lean) | Thinness follows from an active affine line for any subset and any number of active slots. The proof uses analytic arcs and the Baire category theorem. |
| [physical_nonvanishing](PhysicalRank.lean) | Every active angular screen derivative is nonzero everywhere. Its direction follows its motor angle up to a continuous bounded correction. This conclusion requires no assumption about the derivative. |
| [physical_phase_two_active](PhysicalStrip.lean) | Both implications for the entire lifted set, with at most two active slots. This includes all three choices of passive slot. |
| [physical_strip_rank](PhysicalStrip.lean) and [physical_transverse_chart](PhysicalRank.lean) | With three active slots, any included strip with independent variations of the two relative angles forces interior. Equivalently its plane normal has nonzero coordinate sum. |
| [remaining_obstruction](CommonRotation.lean) | A counterexample must have all three slots active and an entire translated plane containing the diagonal direction on which the restricted Jacobian determinant vanishes identically. |
| [phase_iff_of_common_rotation](CommonRotation.lean) | The full criterion **conditional on** the explicitly named hypothesis **CommonRotationTest**. The verifier does not assert that hypothesis. |

**Optical scope.** All three physical slots are 3 mm thick with a flat entrance and tilted exit. The state keeps the two transverse coordinates and transverse optical momentum. The proof allows signed axial flight to continue identities analytically. For a physically admissible entire set this agrees with the forward branch. Clipping away bad phases can change the set. No clearance, camera calibration, timing or finite-sample inverse guarantee follows from this theorem. The formal hardware bounds also allow a larger entry envelope and screen distances beyond 200 mm. The source-angle theorem embeds the specified December range into that envelope.

**Why the derivatives cannot disappear.** [SnellDerivative.lean](SnellDerivative.lean) differentiates the actual ray equations. [GlassBounds.lean](GlassBounds.lean) verifies the allowed positions and signed travels. [SnellBridge.lean](SnellBridge.lean) connects those equations to the [pairing inequalities](Pairing.lean). One useful simplification in [Transmission.lean](Transmission.lean) is \(4zk\le h^2\), since \(z=h-k\) and \(h^2-4zk=(h-2k)^2\). This controls the change of momentum without a separate sharp estimate for the kick. [PhysicalPairing.lean](PhysicalPairing.lean) proves a strictly positive final dot product of the normalized position and momentum variations. [Columns.lean](Columns.lean) and [MomentumAngles.lean](MomentumAngles.lean) connect this to the true derivatives, including the positive kick factor for each active slot. [AngleDegree.lean](AngleDegree.lean) selects separated directions via bounded continuous angle corrections. [PhasePlanes.lean](PhasePlanes.lean), [StripRank.lean](StripRank.lean) and [TiltStrip.lean](TiltStrip.lean) transfer this to open patches.

## What remains to prove

For any three-active translated plane containing \((1,1,1)\), find **one** point where the two screen derivatives along its independent directions are linearly independent. This is the exact content of **CommonRotationTest**, including irrational planes. The formal reduction propagates zero determinants from a patch to the entire plane. The hypothesis is visible in the theorem signature and cannot be inferred from the number of checked declarations.

[Resonance.lean](Resonance.lean) and [FreePole.lean](FreePole.lean) check pieces of the proposed contradiction. These include quadratic restrictions, sign arguments, limits, finite pole directions, constant momentum and a three-position test. The missing connections include deriving a shared polynomial from a thin physical trace in the rational cases, proving which complex root choices can be reached, carrying identities through the limiting or pole calculations, and discharging the remaining hypotheses for the actual ray functions. The irrational-plane reduction also requires a formal argument. The [written guide](SnellSharp.md) treats these cases separately. The [fixed-phase maximum](PhysicalLength.md) and [global sensitivity classification](AmbientSlots.md) remain separate written results.

Two AI reviewers independently challenged the [real derivative and rank estimates](AuditRank.md) and [common-rotation continuation](AuditContinuation.md). Neither found a counterexample. A further check compared the formal source and field dimensions against the scanner specification. These are adversarial checks within the project. External peer review and a completed Lean proof of the missing implication would provide different evidence.

## What happened on hardware records

| Evidence | Result | Interpretation |
|---|---|---|
| 12 published two-wedge panels from Duma and Dimb, Schitea and colleagues, and Thorlabs | The speed ratio agreed in **11/12**. The full curve met the 5% outer-radius allowance in **9/12**, and the three-pixel allowance in **0/12**. | A retrospective geometry fit with two active wedges and a cap of ten turns. The printed speed labels were withheld from the initial search. The panels are not twelve independent machines. |
| Same misses with published ratios supplied | D3, D4 and T4 still missed 5%. The new two-way error upper bounds were 13.07, 11.62 and 19.13 pixels. | [Fixed-ratio tests](field_replay/Fixed.md) rule out all translated, centered axial complete cycles at the published ratios for D3 and D4 on the original masks at 5%. Tilted or displaced launches and T4 remain unresolved. |
| Thorlabs profiler centers on the same four T panels | A shared fit gave **24.252 to 24.552 µm** pooled point RMS over 1,721 distinct centers. | This measures distance of marker centers to a curve. The two-way mask test also penalizes printed strokes and gaps. A center fit cannot verify a bench layout or show that a trajectory visited every point of a fitted curve. |
| [Ball Aerospace three-prism pointer](https://doi.org/10.1117/12.679097), Table 1, p. 9 | Reported ±72° **half cone**. The December model has transverse norm at most 0.6935, so its largest off-axis angle is at most about 43.91°. Lean proves the strict bound below 45° and excludes 72° exactly. | [Source check](field_replay/field_limit.txt) and [direction proof](FieldLimit.lean). The silicon pointer is outside this model's range. The comparison concerns angular coverage. No time-resolved or angle-resolved three-active scan was available to replay. |

The 12 original masks contain 141,897 foreground pixels. The CSV also lists D4c, an alternative extraction of D4, and additional comparisons on the T panels. Excluding those duplicates preserves the original denominator. D4c passes the looser allowance, showing how much line extraction can matter. The disconnected masks D2, S3 and S4 rule out any continuous full trace at three pixels on those exact masks. Printed ink is a proxy for experimental observations. The 1 m design distance in the Duma study and the facing flats in the Thorlabs apparatus are examples of layout differences.

Each fitted two-active design also passed a separate interval test for a nonzero Jacobian on an independent-angle patch. That tests the proposed optical model. It cannot show that the bench itself executed the independent-angle sweep. No measured trajectory in these sources can establish an exact all-phase theorem or unique inverse recovery.

## Reproduce the checks

Run from the project root using Python 3.11, Lean 4.33.0 and its compatible Mathlib build. The [verifier](verify_physical.py) accepts **--mathlib-root** followed by the root of a built project. With no argument it uses the existing local project or cache. No Lean project files are fetched.

~~~powershell
$d = "research/full18/direct_inverse_2026_12_22"
python -B "$d/verify_physical.py" --jobs 3
python -B "$d/verify_snell.py" --optics-only
python -B "$d/verify_snell_identities.py"
python -B "$d/field_replay/replay.py"
python -B "$d/field_replay/fixed.py"
python -B "$d/field_replay/field_limit.py"
~~~

The [Lean transcript](physical_verification.txt) lists source SHA-256 values and axiom dependencies. A clean run checks 139 physical and supporting theorem declarations and rebuilds 95 dependency declarations. The only permitted foundation axioms are **propext**, **Classical.choice** and **Quot.sound**. The separate symbolic checks use SymPy. The field scripts need the original PDFs and the local scientific Python dependencies listed in the [field notes](field_replay/README.md). Use **--search** on the first two field scripts to repeat numerical selection as well as the interval checks. No hardware was operated during this work.
