> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ELIMINATION_PROGRESS.md)

# A certified data-dependent exclusion and a smaller full-18 graph

September 16, 2026. Follow-up to
[DETERMINISTIC_GLOBAL_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/DETERMINISTIC_GLOBAL_PROGRESS.md).
The archived population campaign remains stopped. All eighteen physical
parameters remain unknown.

## 1. The scan now gives a nonzero parameter bound

For the saved ten-sample fixture and deterministic position allowance
eta=1/1,000,000, every compatible system satisfies

\[
 \max_{i=1,2,3}|\tan(\alpha_{x,i})|>1933/250000=0.007732.
\]

Consequently **at least one wedge angle has magnitude greater than 0.442
degrees**. A rational native-angle lower bound is approximately 0.4428239025
degrees. This excludes the entire all-small-wedges region with the other
fifteen parameters ranging over their original priors. It does not identify
which prism has the larger wedge or tighten every individual marginal interval.

The proof compares each candidate with the constant scan of a system having
the same unknown glass, geometry, beam and source parameters but zero wedges.
A rational error recurrence bounds the maximum possible temporal excursion.
The observed x range requires at least 20.92915472536 model position units of
physical motion after allowing for noise. All three wedge tangents below the
stated threshold would permit at most 20.92757473647. The exact difference is
strictly positive; displayed decimals are not used for the decision.

This calculation required **0.016 seconds of exact rational arithmetic**, zero
optical forward evaluations and zero inverse optimizer calls. An independent
read-only audit checked the proof, implementation, saved-data arithmetic and
source hashes. The same observation array already has the exact compatibility
witness from the previous pass. Neither result is an archived recovery.

- [Derivation and scope](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SCAN_EXCURSION_BOUND.md)
- [Reusable exclusion calculation](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/scan_excursion.py)
- [Exact certificate](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/scan_excursion_bound.json)
- [Independent audit](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/scan_excursion_audit.json)

The allowance eta must cover measurement and model/data discrepancy. The
statement concerns this repository's reduced per-axis mathematical model.
The scalar radius search evaluates an analytic inequality, not optical models
at guessed parameter vectors. Failure of that inequality at a larger radius
is inconclusive.

[excursion_cuts.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/excursion_cuts.py) makes the exclusion
usable by the reduced graph. It emits six **alternative** signed-wedge branches
whose union contains every compatible system; the six constraints must never
be imposed simultaneously. It also emits the weaker necessary quadratic cut

\[
 \sum_i a_i^2\ge\frac{3736489}{62500000000}
                 =0.000059783824.
\]

This cut can be used without branching. The strict analytic conclusion implies
this closed inequality. Six signed-branch controls, exact coefficient checks
and a constant-data no-exclusion control passed without optical evaluation or
optimization: [cut record](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/excursion_cuts_check.json).

## 2. Stronger identities remove internal ray variables

For each prism and axis, let x be the incoming horizontal unit-direction
component and (u,t) the outgoing unit direction. The scaled glass component is
B=sqrt(n^2-x^2); the face has normal data (V,Q). The complete transmitted
direction is described by

\[
 B^2+x^2=n^2,\quad u^2+t^2=1,\quad
 Q(u-x)=V(B-t),\quad Qt-Vu\ge0,
\]

with positive B,Q,t. The final inequality preserves the transmitted root;
its zero boundary is an outer enlargement of the strictly admissible model.
It cannot be omitted merely because the squared equations hold.

Define C=B-t, D=QB-Vx and E=Qt-Vu. New prior-wide bounds and identities are

\[
 \frac{24}{85}\le C\le\frac{151}{100},\qquad
 D^2-E^2=(1+a_i^2)(n_i^2-1),\qquad
 Q(D-E)=(1+a_i^2)C.
\]

The scalar on the right of the squared-normal identity is shared by both
axes and every sample of the same prism. It supplies explicit consistency
relations between samples. These results use the full existing prior, without
assuming separated speeds, calibrated indices or nonzero individual wedges.

Exact propagation through one whole prism is

\[
 P_{i+1}=A_iP_i+3B_i^{\rm tr}+G_iT_i,
\]

where A_i=BE/(tD), B_i^{tr}=Ex/(tD), T_i=u/t and G_i is the following gap
or workpiece distance. Composition removes all internal positions and heights:

\[
 Y=K(p_{\rm source}+6b)+3H+J\,\mathrm{gap}+T_3d_W.
\]

The four affine geometry/source parameters still occur as unknowns in this
equation. Eliminating auxiliary ray states does not turn the physical inverse
problem into a calibrated fourteen-parameter task.

Moreover 0<=A_i<=2 throughout the transmitted closure, with the stronger first
bound A_1<=11/8. Thus the source-position coefficient satisfies **0<=K<=11/2**.
This is a uniform bound on source-position amplification at fixed remaining
parameters. It does not bound all inverse sensitivities or the exit TIR margin.

Proofs: [prism identities](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PRISM_ELIMINATION.md),
[ray transfer and composition](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md).
Six free-polynomial identities, six rational controls and two negative branch
controls passed an exact-arithmetic check in 0.907 seconds.
Three additional local lemmas in
[PrismElimination.lean](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/formal/Risley/PrismElimination.lean) compiled externally
in 10.094 seconds, with zero diagnostics and zero `sorry`. They verify the
normal-contrast identity, gain-difference identity and a positive-gain implication.
The complete physical mapping and the excursion theorem are paper proofs,
not fully formalized Lean statements.

## 3. Implementation and bounded numerical result

[reduced_transfer_graph.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/reduced_transfer_graph.py) implements
these relations, shared prism invariants, adjacent-rotor dot/cross identities,
and the affine output composition. All equations have degree at most two.
For ten samples it has **903 variables**, compared with 1,730 in the previous
projective graph; all eighteen physical coordinates remain unknown. No internal
position or height variables occur. Separate glass-direction pairs are removed;
the scalar B=sqrt(n^2-x^2) remains as a refraction auxiliary. The diagnostic's
zero glass-direction-variable count refers to the separate X_g,Z_g coordinates.

Six ten-sample diagnostics, including zero wedges and speed collisions, matched
the previous graph within 4.264e-14 model position units. The final check took
0.172 seconds. This is numerical parity, not an exact root certificate. Earlier
diagnostics are retained with their source versions; the final report includes
the rational-observation API correction and the stronger transfer bounds.

A separate full-prior LP diagnostic minimized the joint wedge quantity
sum_i tan(alpha_x,i)^2. It used the same saved observations, **without supplying
the analytic excursion exclusion above**. Three proposals, each capped at four
solver seconds, and two rounds adding 96 exact square cuts completed in 5.437
seconds. All three numerical statuses were optimal, but residual-corrected
rational verification produced **no useful positive lower bound**. The retained
bound was the prior bound zero. Numerical optimality is not an exact claim that
the mathematical relaxation optimum equals zero.

An independent standard-library replay verified all three dual certificates,
their exact LP row prefixes, and all 96 appended square cuts in 0.438 seconds.
The separate saved-data excursion audit took 0.375 seconds. Neither audit called
an optical model or numerical optimizer.

The lifted LP had 6,910 variables. Constraint-support moment bags plus the
physical-coordinate bag were used; this is not a complete SOS hierarchy.
Fewer graph variables do not yet establish a recovery-speed improvement.

- [Final graph diagnostic](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/reduced_transfer_graph_check_v3.json)
- Capped joint-objective study (outside the public snapshot)
- [Independent graph/bound audit](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/reduced_transfer_audit.json)

## 4. Consequence for the research direction

There is now a verified data-dependent exclusion of a region in the full
eighteen-dimensional prior. The analytic coupling across samples was stronger
than the tested moment relaxation for this particular joint objective.

The next useful extension is a deterministic regional exclusion method that
propagates **differences between samples**, retaining their common nuisance
parameters. It should combine such analytic cuts with the reduced transfer
graph, and demonstrate additional verified exclusions before increasing sample
counts or computation budgets. It must preserve inconclusive outcomes honestly.

This pass does not resolve the archived failures, recover all eighteen
coordinates, prove global uniqueness, or establish an affordable all-case
decision algorithm.
