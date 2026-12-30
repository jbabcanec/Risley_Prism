> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/DETERMINISTIC_GLOBAL_PROGRESS.md)

# Deterministic global inversion: a new theorem and bounded negative tests

Follow-up: [ELIMINATION_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ELIMINATION_PROGRESS.md) now establishes a
data-dependent collective wedge exclusion and a smaller full-18 graph. This
note preserves the preceding optical-bound and relaxation results.

September 16, 2026. All eighteen physical parameters remain unknown. The old
population campaign remains stopped. This pass derives prior-wide optical
bounds and tests small global relaxations; it does not recover archived cases.

## Main result: this prior already prevents divergent ray propagation

[GLOBAL_OPTICAL_MARGINS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_OPTICAL_MARGINS.md) proves that one transmitted
prism with incoming vertical unit-direction component z and glass index n has
outgoing component t satisfying

\[
 t\ge z^2/(2n).
\]

The actual prior is contained in n<=181/100, and its beam gives z>=8/9.
Consequently every admissible ray obeys the exact recurrence

\[
 \delta_0=8/9,\qquad \delta_{i+1}=(50/181)\delta_i^2.
\]

Its three exit bounds are approximately 0.218266, 0.0131603 and 0.0000478432.
These are dimensionless direction components, not errors, noise tolerances or
recovery rates. Weaker simple bounds are 3/14, 1/80 and 1/23168.

Inside glass, the absolute ray slope is at most 5/4 and the tilted surface slope
at most 1/3. The slope-form intersection denominator is therefore at least
**7/12**. The corresponding unnormalized graph denominator is at least 14/39;
the unit-normal version is at least 224/663. These conventions are distinct.

This gives explicit finite Cartesian position and path-length bounds across
the whole declared prior. No extra nongrazing margin or parameter calibration
is imposed. It also proves that exact feasible intermediate homogeneous point
scales cannot vanish. The earlier claim that auxiliaries could become unbounded
on this particular prior was incorrect and has been corrected in the notes.

The proof does **not** give a positive lower bound for the exit Snell square
root chi. Approaching total internal reflection can still cause derivative
singularities. Weak-wedge ambiguity and inverse conditioning also remain.
The conservative final position bound is about 84 million model distance units;
boundedness alone does not imply useful numerical scaling or fast inversion.

The algebraic core is checked in [OpticalMargins.lean](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/formal/Risley/OpticalMargins.lean).
The physical-prior mapping and complete graph equivalence remain paper proofs.
Three additional [ProjectiveLift.lean](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/formal/Risley/ProjectiveLift.lean)
lemmas establish endpoint-scale and finite-incidence facts. Both new files
compiled with zero `sorry`. Their six lemmas supplement the previous nine
local algebraic lemmas.

## Implemented certificate machinery

- [projective_graph.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/projective_graph.py) gives a quadratic,
  bounded homogeneous graph. Every original physical system embeds. The
  numerical relaxations use rational angular outer bounds and include chi=0;
  feasibility is not a strict physical-existence certificate.
- [optical_bounds.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/optical_bounds.py) makes the new exact
  prior-derived bounds explicit and intersects them with observation bounds.
  A four-sample diagnostic tightened 232 auxiliary coordinates with no observed
  containment violation. This numerical check supplements the analytic proof.
- [polynomial_lp.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/polynomial_lp.py) builds a rational
  McCormick relaxation after coordinate scaling.
- [moment_cuts.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/moment_cuts.py) adds exact products of
  affine constraints and nonnegative square cuts proposed by eigenvectors.
- [poly_dual.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/poly_dual.py) verifies bounds using exact
  rational coefficients and a correction for every dual residual. Numerical
  solver status is never a guarantee.
- [sparse_moment.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/sparse_moment.py) produces numerical SDP
  proposals; all reported statuses are explicitly uncertified.

The LP verifier passed 49 controls. Moment cuts passed 21 controls, including a
toy upper bound tightened from 0.625 to 0.500000000010193 while retaining exact
feasible boundary points. These controls are not optical recovery results.

## What the full-prior experiments actually found

All tests used a fixed synthetic fixture. Its true parameters were used only
to generate observations, not supplied to an optimizer as a local box, seed,
known coordinate, ordering choice, or calibration. The ideal sample interval
was exactly 1/20, with observation allowance 1e-6 in model position units.

**Two-sample SDP:** 17.58 seconds total, including a 15-second solver cap.
The speed objective stayed near its rational outer prior boundary. Status
`optimal_inaccurate`; no certified narrowing. Two samples are only four
position coordinates, so this was an implementation diagnostic.

**Ten-sample SDP:** 35.27 seconds total, including a 25-second solver cap.
Twenty observations, all eighteen physical unknowns. Again no useful speed
narrowing and status `optimal_inaccurate`. The 19-by-19 physical moment block
had numerical rank 18 at the declared threshold. Evaluating the model equations
at its mean coordinates gave a maximum scaled residual about 0.659. Those means
are not a physical solution. Finite iteration and residual errors prevent an
optimal-relaxation conclusion.

These SDP prototypes used constraint-support bags plus one physical-parameter
bag, maximum matrix dimension 19, with shared moments and affine equality/RLT
products. They did **not** instantiate the earlier Cartesian junction-tree
construction with size-65 blocks. There is no running-intersection or sparse
hierarchy convergence claim for the tested bag selection.

**Ten-sample LP plus three square-cut rounds:** 89.0 seconds. The lifted LP had
10,931 variables. Of 40 bound proposals, nine produced exact certificates and
31 reached their individual time caps. Adding 144 valid square cuts did not
give a useful parameter contraction. All encoded prior intervals remained.

**Follow-up with the new optical bounds and a reusable solver basis:** 82.06
seconds, stopped at the predeclared computation budget. It attempted 32 of 36
coordinate objectives; 31 numerical solves reached their time caps. All 32
finite dual proposals nevertheless produced valid residual-corrected bounds,
and none narrowed the prior. The four unattempted source-position objectives
remain explicitly unattempted. All eighteen parameters stayed free in every
attempt. No runtime advantage from basis reuse is established by this study.

An independent standard-library Fraction replay verified **all 41 stored bound
certificates**, their LP prefixes, hashes, and exact corrections in 4.53 seconds.
These bounds certify the stated outer intervals, not recovery or physical
impossibility. The evidence supports **no useful narrowing within these budgets**;
it does not prove that every first-order relaxation must fail.

Evidence: [global audit](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/global_bounds_audit.json),
initial LP (outside the public snapshot),
optical-bound LP (outside the public snapshot),
ten-sample SDP (outside the public snapshot).

The local numerical dependencies were installed only in `.codex-deps`;
existing NumPy/SciPy versions were preserved. Solver caps and external watchdogs
were separate because canonicalization is outside the SCS solve-time limit.
[SCS settings](https://www.cvxgrp.org/scs/api/settings.html),
[HiGHS model modification and reuse](https://ergo-code.github.io/HiGHS/dev/guide/basic/).

## Exact compatibility of the test observations

[projective_exact_witness.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/projective_exact_witness.py)
constructs and encloses one exact full-18 parameter point for the saved ten-sample
observations. It uses 80-bit outward dyadic rational intervals and integer square
roots. Every division and physical branch is checked with a strict sign bound:
429 strict guards and 120 finite nongrazing intersections passed. All twenty
position outputs differ from the saved observations by at most

\[
 \frac{17804599111}{1208925819614629174706176}
 <1.473\times10^{-14}<10^{-6}.
\]

The check completed in 1.140 seconds under a 60-second hard limit. An independent
read-only audit verified the arithmetic logic, recorded bounds and source hashes.
Both global LP studies use the same observations, allowance and exact times k/20,
so this witness establishes compatibility for both studies.

The point is specified by exact rational transformed coordinates. Its native
speeds and angles are their inverse-atan images, and need not equal the displayed
floating-point generation vector. Exact inner bounds prove membership in the
original physical prior. The numerical generation vector only selects the
witness; no accuracy assumption about its floating-point transform enters the
enclosure proof.

Existence follows from composing exact, well-defined algebraic operations and
the graph identities. Merely finding intervals whose equation residuals contain
zero would not prove existence. Python integer/Fraction/isqrt correctness and
the paper's model-equivalence arguments remain dependencies; this calculation
is not a full Lean formalization. It is a known feasible forward witness, not
an inverse recovery, uniqueness certificate or newly resolved archived case.

Evidence: [exact witness](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/projective_exact_witness.json),
[independent audit](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/projective_exact_witness_audit.json).

## Next priority

Keep the prior-wide optical theorem and exact certificate checker. Before
scaling a global relaxation, strengthen the relations that keep its moments
consistent with one physical ray trace: eliminate linear intermediate states,
derive stronger two-interface identities, or test selected larger moment blocks.
Each improvement should first produce a nontrivial verified bound on the same
fixed full-prior fixture. More population reruns would not address the failure
observed here.

The project still lacks a practical deterministic algorithm that finishes every
admissible case with recovery, ambiguity, or inconsistency. No archived case was
newly resolved in this pass.
