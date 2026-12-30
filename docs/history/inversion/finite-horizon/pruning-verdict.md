> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_PRUNING_VERDICT_2026_09_17.md)

# T5 continuation: certified pruning and a smaller optical graph

September 17, 2026. The selected existing target is T5. Its criterion is
unchanged: globally account for the surviving compatible full18 set and obtain
certified recovery or a rigorous accuracy obstruction under the declared output
rule. T10 remains deferred until T1-T9 are complete.

**T5 remains open. No major target was crossed off.**

This sprint delivered two executable certificate checkers, a combined synthetic
replay, and a substantially smaller complete theoretical optical construction.
It did not execute an optical inverse, inspect observation arrays or change an
archive outcome. The original eighteen unknowns, physical order, full priors,
deterministic allowances and strict native .001 target are retained.

## 1. Delete constraints with a proof, then reject whole support families

[Constraint compression](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_CONSTRAINT_COMPRESSION_2026_09_17.md) proves a
row unnecessary on a region through an explicit moving Farkas identity and
exact sign certificates. Positive optical source gains also turn same-axis
dominance into four geometry-corner checks. The deleted row's entire logical
effect is recovered from retained rows; no physical unknown is calibrated.

The executed synthetic replay has 200 distinct scalar bands, four free affine
coordinates, and shared geometry across axes. It retains four scalar bands
and supplies 392 certificates for the deleted half-bands. Physical guards stay
unless a separate theorem discharges them. A quadratic counterexample shows
why a small global observation subset cannot be assumed from finite dimension,
analyticity and affine structure alone. Regional reductions need certificates.

[Support pruning](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_SUPPORT_PRUNING_2026_09_17.md) then uses a necessary
condition on maximizing supports. If an exact direction improves the objective
while having nonpositive dot product with every allowed active normal, the
entire family of supports is rejected. Separate positive x/y source gains
reduce the four-dimensional cone test exactly to two geometry dimensions;
the center-slack problem reduces five dimensions to three. The fourteen
nonlinear unknowns remain present.

One synthetic certificate rejects 1,689,061,678,433,595,784 structurally allowed
supports. Their required affine basis has full rank and the required source
signs are present, so this rejection does more than those simpler tests.
The number counts an exactly described synthetic branch, not optical cases,
runtime saved, or supports that would all have produced physical solutions.

The [combined executable replay](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/t5_pruning_composition_controls.py)
uses both public APIs on the same synthetic record. Compression reduces the
specified branch's combinatorial support count from 7,971,970,140,824,560,431,624
to 72,411,024. One cone certificate rejects that whole remaining branch.
An independent direct sign check agrees on all 200 original upper rows.
This tests composition of certificate stages, not a complete global solver.

## 2. Simplify the optical equations without losing degenerate solutions

The [new ray-coordinate graph](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_OPTICAL_DEGREE_REDUCTION_2026_09_17.md)
uses outgoing unit ray components and glass components. Its position equations
contain no rotor variables explicitly; those variables enter only the direction
alignment equations. Sharing the initial beam and first-glass roots across
times gives at most 148 auxiliary variables for eighteen selected blocks,
compared with 162 previously. The conservative critical-system sizes become
333 and 335 variables for ordinary and center queries, including multipliers
and saturation. These counts remain too large to imply practical execution.

The squared alignment relation is singular at zero projected normals. The
proof keeps exact physical branch selection and shows that generic auxiliary
perturbations avoid that divisor during candidate generation. Original zero
wedges and other singular explanations return through the exact limiting step;
the final original set is never restricted to nonzero projected normals.
Complex Jacobian saturation, rather than physical rank alone, justifies the
finite algebraic solver.

Existing uniform optical margins also prove that most physical guard floors
cannot be active. Only the second and third exit margins need enter the active
support list. All other guards remain enforced or are discharged by their
uniform bounds. This reduces the base row count from at most 17m+36 to 4m+36
for m scalar observations, without an observed-amplitude condition.

## 3. A sharper bound, with the computational gap still visible

[Separating the speed coordinates](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_SPEED_DEGREE_2026_09_17.md) reduces the
time-index exponent in the geometric candidate bound from fourteen to three
for fixed support counts. Growing the record also grows support enumeration.
The new ray graph sharpens its constants further: the multigroup degree form
is 4K(H1+H2+H3)+8Y+10Z, where the H groups are individual speeds, Y contains
the other eleven nonlinear coordinates, and Z contains the selected auxiliaries.

At K=199 and 400 scalar observations, the new exhaustive bounds, before
instance-specific compression or cone pruning, are about 1.60e235 and 8.04e237.
The previous corresponding bounds were about 5.97e374 and 9.04e377. These are
conservative upper counts of algebraic candidates. They are not runtimes,
required work, lower bounds, or evidence of a measured optical speedup.
Coefficient arithmetic and exact limits add costs not represented by the counts.
Despite the reduction, these bounds do not establish useful computation.

## 4. The stages have different proof obligations

Apply original-system row compression on a proved region cover BEFORE assigning
fresh independent constraint perturbations. Only after exact level limits are
taken do the deletion certificates restore the original omitted rows. Original
redundancy need not survive arbitrary independent perturbations of both rows.

Cone pruning happens at the perturbed stage, so its signs must hold on a fixed
outer region containing the relaxed candidates, and for the full perturbed
objective. A sign that holds only on an original boundary is insufficient.
The synthetic composition uses original region [1/4,3/4] and certificate outer
box [0,1]. New regional faces count as constraints; lifted faces can require
multiple optical blocks, so the eighteen-block bound cannot be assumed for an
arbitrary added regional representation.

Retained supports use the smaller exact graph, complete root/branch filters
and ordered limits. Exhaustive tree accounting or a checked rejection must
cover every omitted support. A failed certificate leaves a branch unresolved.
The global endpoints, attainment flags and strict native center rule are still
computed for the full original compatible set. No approximate positive slack
or changed tolerance is accepted.

## 5. Fixed-gate assessment and next scientific obligation

The advance is concrete: original constraints and entire active-support families
can now be discarded by implemented exact checkers, and the worst-case optical
candidate-system size and degree bounds are smaller under the stated exact-grid
contract. A single block can use one more auxiliary; the sharing gain needs
multiple blocks, as the optical proof states explicitly.
The next missing result is a complete optical region/support cover with useful
remaining cost. The present synthetic successes do not provide that cover.

At the full tree root, both signs of every affine prior face span every
objective direction. A cone separator therefore cannot reject that root.
Further branching, observation-dependent compression, and optical structural
certificates must create regions where these tools are effective. Their success
on every admissible observation has not been proved. T5 and T7 remain open;
integration and independent optical validation remain T8-T9 obligations.

Historical counts remain 504 saved recoveries and 15,255 admissible specifications
without a saved recovery. No observation/archive input, optical evaluation,
optical inverse decision or recovery campaign occurred.

## 6. Evidence

The five final reports pass **1050 exact controls**: 81 speed-degree checks,
464 compression checks, 322 support-pruning checks, 172 optical-graph checks
and 11 combined-stage checks. The combined replay includes a new verification
of the 392 deletion certificates; that replay is not added again to the control
total. Initial and corrected reports are not counted as separate successes.

The new proofs received independent agent review. The algebraic controls include
certificate corruption tests and the combined replay; they are not a new Lean
formalization or optical benchmark. The first compression replay passed on its
declared synthetic unit box, but review found that the reusable API failed to
validate that declaration. The original report and source remain preserved;
the corrected checker rejects forged domains and has additional negative tests.
The audit's first launch also stopped on a report-schema mismatch: one report
stores a passed-check count rather than a Boolean. Its source and failure record
are preserved; the corrected audit checks every individual result and the count.

The [audit](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/t5_pruning_2026_09_17/audit.json) binds the
final reports and sources, verifies the preserved preceding sprint bindings,
and checks unchanged target criteria and local links. The existing target
display receives source-content checks; no host rendering or TypeScript check
is asserted. These checks do not automatically verify the mathematical proofs.
