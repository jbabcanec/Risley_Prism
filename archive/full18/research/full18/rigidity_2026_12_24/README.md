# What the Lean proofs establish for the timed Risley experiment

**December 24, 2026 · Coupled vector Snell model · 18 unknown parameters**

Nine uniform readings give a local inverse and finitely many candidates in a single rate window. The proof now tests transmission at exactly the nine measured times. Global identification from 17 positions and optimality of ten freely timed positions remain **partially formalized**.

The new proof of optical rigidity starts with a hypothesis about the directions in which a second solution can move. The distinction matters. Lean proves that matching those directions forces the two optical systems to agree in physical order. The assertion that the directions must match for every pair of competing solutions is still open in Lean.

| Question | Checked conclusion | Remaining input |
|---|---|---|
| What do nine uniform samples determine? | Local identification, a finite set of candidates in the stated window and exclusion of shorter stacks, on one open dense set | None beyond the model and comparison class below |
| What if the rates are unbounded? | The same nine observations generically leave at most countably many vectors | No alignment assumption. The count can include infinitely many rate aliases |
| Do the corresponding prisms agree? | Angular and spatial recovery in the original order, including the intermediate signs | Matched phase variations on both descriptions |
| Are 17 uniform samples enough? | The conditional identification result holds at every real sampling frequency $s>0$ with $\lvert N_j\rvert< s/2$ | Alignment of generic conjugate solutions. The manuscript's dimension bounds also need proof |
| Is an extra exposure sufficient after nine uniform ones? | With alignment, at most countably many times fail the stated category criterion, even without a speed cap | Alignment. Countability alone does not establish finiteness |
| What about arbitrary first-nine schedules? | A reduction to generic countability and a property of the exceptional times, for a bounded prior | Alignment, generic countability for that schedule and the indicated tameness property |
| Why can nine fail? | Two exact limiting fold certificates, an open ambiguity theorem for a normalized family and a transfer back to native scanner records | Construct that family from the physical equations for each schedule. Regularity of both preimages still needs proof |

## Nine positions without extra transmission assumptions

[`Wedge.Nine.nine_experiment`](NineExperiment.lean) uses times $k/s$ for $0\leq k\leq8$. Each measurement gives two exact calibrated screen coordinates. The generator chart uses principal signed wedge and launch angles, glass indices strictly greater than one and strict forward transmission and traversal at the nine ticks. Its generic set is open and dense in this chart. No observations between ticks are assumed.

Competitors may have index one and zero wedge angles. For the finite conclusion they use principal wedge and launch angles, phases in $[0,2\pi)$ and rates of magnitude less than $s/2$. On the generic set every matching three-prism candidate actually has three nonzero angles and three indices above one. [NineMinimum.lean](NineMinimum.lean) rules out a one- or two-prism description in the comparison class of [NineStacks.lean](NineStacks.lean). Finiteness does not give a bound on the number of matches or an efficient method to find them.

[`Wedge.Nine.all_turns`](NineTurns.lean) drops the window and the phase representative restriction for the countability result. The algebraic graph still gives finitely many values of the sine and cosine coordinates. Eleven integers specify the remaining whole turns. This injects the full set of candidate vectors into a countable set.

The earlier [verification record](../global_verification_2026_12_24/README.md) required strict propagation at all 17 times. The new argument extends the polynomial relations from that chart to the connected nine-time chart by analytic continuation. The earlier build remains a dependency.

## Optical rigidity and Theorem 1

The graph field contains all **34** measured scalars. Only the final readout of the invariant coordinates uses ticks 0 and 1. The result gives no two-spot inverse.

1. [StackStage.lean](StackStage.lean) and [StackGeneric.lean](StackGeneric.lean) transport the physical stage equations and generic nondegeneracies to embeddings of the lifted field.
2. [EulerPhase.lean](EulerPhase.lean) states the differential hypothesis for one pair of corresponding stages. A derivation fixes the relevant incident data, distances and tilt magnitudes. It acts on the two phase multipliers with respective logarithmic derivatives $1$ and $c$, with $c$ constant along this variation.
3. [StackIncidence.lean](StackIncidence.lean) and [StackMoving.lean](StackMoving.lean) use either the common spot or matching outgoing momentum up to sign. They prove algebraic dependence of the phase multipliers and exclude $c=0$. The Euler exponent argument and [StackParameter.lean](StackParameter.lean) then place the two multipliers on a common parameter with integer powers.
4. [CoverModes.lean](CoverModes.lean) and [CoverRay.lean](CoverRay.lean) give the harmonic comparison and the nonrational exit root on that parameter. [FlowRigidity.lean](FlowRigidity.lean) works backward from the last measured spot to the first prism.
5. [SpatialImpact.lean](SpatialImpact.lean), [SpatialSigns.lean](SpatialSigns.lean) and [OrderedRay.lean](OrderedRay.lean) remove the intermediate signs. A wrong sign would make the ratio of successive axial components constant along a moving rotor. Their squared difference is a fixed nonzero glass contrast. This would force the outgoing axial component itself to be constant, contradicting the exit-root calculation. This step needs no separate assumptions that the two later glass roots lie outside particular intermediate fields.

**The missing implication.** [`AxisProblem`](FlowRigidity.lean) quantifies over distinct embeddings fixing the observations. At the two readout ticks one must construct the three matched variations in `Axes`. In particular a variation cannot be allowed to mix a later rotor with upstream rotors unless that mixing has first been excluded. [NativeTransport.lean](../global_verification_2026_12_24/NativeTransport.lean) already gives a common invertible block for speed and phase derivatives on a differentiable family of solutions. A common invertible block can mix coordinates. Extending that calculation to the generic field and excluding the mixed directions are outstanding steps in Appendix A.3–A.4.

[`Wedge.Flow.seventeen`](Seventeen.lean) assumes `Alignment`, the universally quantified form of this obligation in [WideClock.lean](WideClock.lean). It constructs an open dense locus cut out by nonvanishing of a polynomial in the rescaled record. It proves uniqueness there for active generators against every admitted competitor, including flat or unit-index slots. The angle convention is $0\leq\alpha_i\leq\pi/10$, with one-turn phases, and the speed window is strict. At $s=1000$ samples/s this permits $\lvert N_i\rvert<500$ Hz. Neither this implication nor the open dense statement supplies the dimension bound for the exceptional records and their preimages.

## Theorem 2 and the extra time

[CountableTimes.lean](CountableTimes.lean) strengthens the category argument in [UnlimitedDesign.lean](UnlimitedDesign.lean). Conditional on alignment, for each $s>0$ there is a countable $T\subseteq\mathbb R$ such that each $t\notin T$ has a meagre exceptional set of generating scanners. Each remaining admissible generator agrees with no distinct admissible competitor at the first nine uniform times **and** at $t$. The exceptional set of scanners can depend on $t$. The choice of $t$ precedes the unknown scanner. [UnlimitedPrior.lean](UnlimitedPrior.lean) permits all real signed rates, positive or zero wedge angles up to 18 degrees, one-turn phases and indices at least one, subject to the strict optical domain.

Here a meagre set is a countable union of nowhere dense sets. The argument does not identify such sets with null sets or with lower-dimensional sets.

- Each pair of scanners belongs to some finite speed window. A common interval of identical transmitted spots would contain a sufficiently fast rational-origin 17-point grid. Only countably many such grids and windows are needed.
- Outside the resulting meagre set of scanners, each pair has isolated coincidence times by [local analyticity](IsolatedTimes.lean) on the common strict domain. Countably many rivals give at most countably many coincidence times per generator.
- Take a countable dense subset of those generators. Every time with an open set of ambiguous scanners is detected by some generator in this subset. [TenthUpper.lean](TenthUpper.lean) equates nonempty interior with failure of meagreness for the particular incidence sets used here.

The manuscript fixes a **bounded prior** and asks for **finitely** many exceptional times on a bounded interval, after **any** initial nine distinct times. [`Wedge.Design.bounded_ten`](DesignReduction.lean) states the remaining hypotheses explicitly. For arbitrary schedules the generic countability premise is still required. On the bounded prior one must also show that if the exceptional times in the interval were infinite they would have nonempty interior. The meagreness argument then excludes this possibility. Countability on the unbounded prior does not prove that claim.

## The lower bound and the limiting fold

[FoldCertificate.lean](FoldCertificate.lean) proves two distinct positive simple roots for the displayed quadratic and verifies the limiting matrices at both choices. The checks include rank 17, left and right null directions, a nonzero beam component, a nonzero second-order contraction and transverse crossing. [fold_data.py](fold_data.py) proposes exact integers using rational arithmetic. Lean checks the certificate against the formulas using kernel reduction.

[FoldVandermonde.lean](FoldVandermonde.lean) proves the output transformation is open for every distinct nine-time schedule with nonzero scales. [FoldReduction.lean](FoldReduction.lean) and [DesignReduction.lean](DesignReduction.lean) give the conditional implication from a normalized family to an open set of two-solution records. For a prior contained in the closure of its interior this also gives an open patch of ambiguous scanners, excluding uniqueness outside a meagre set.

The remaining `Normalization` obligation requires an admissible neighborhood, a strict derivative with the prescribed spatial block, a continuous second-order remainder in the null direction, and a positive-scale encoding that reproduces the actual Snell records and the beam coordinate. The exact matrix calculation alone does not verify these analytic assertions. The resulting ambiguity theorem asks for distinct solutions. The stronger condition that both solutions are regular is still outstanding.

## Evidence and reproduction

Lean 4.33.0 checked **68 new modules** with **241** named dependency reports. A joint import of all 68 modules reproduced the same 241 reports. Together with the preceding 83 timed modules this gives 151 inputs and 585 reports. No percentage of the paper proved follows from these counts. The reports contain only `propext`, `Classical.choice` and `Quot.sound` or a subset. An explicit hypothesis in a theorem statement is not a new Lean axiom. The [saved output](Proofs.log) must be read alongside the statements.

The [manifest](verification.json) pins the inputs, the previous manifest, the log, the generator and the audit program. The original run compiled individual sources against checked dependencies outside the repository and then imported them together. The following command checks the saved records and regenerates the fold data without invoking Lean.

```powershell
python -B research/full18/rigidity_2026_12_24/replay.py
```

To rebuild the timed chain from source, supply a prebuilt Mathlib checkout at `db584cd6d46c92f209a44c0f1c829460d327499d`. The path below is the local cache used for the recorded checks. The script uses a fresh temporary build directory. It audits the separate December 23 drawing logs without compiling that separate project.

```powershell
python -B research/full18/rigidity_2026_12_24/replay.py --mathlib-root C:/workspace/WedgeLean/cache --jobs 2
```
