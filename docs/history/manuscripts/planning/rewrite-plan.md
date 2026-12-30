> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REWRITE_PLAN.md)

# Paper blueprint: full-18 recovery and deterministic resolution

## November 1, 2026 working-solver update

The user explicitly requested advancement of the actual working solver and
paper preparation after reviewing Lisa's edits. The current integrated
independent-axis pipeline and its limits are documented in
`../experiments/solver_finish_2026_11_01/README.md`. It recovers 30/30 standard
numerical records, including all 28 physically admissible full records;
the two TIR-clipped controls are excluded from physical-recovery claims.
A separate fixed-budget sample recovers 10/12 numerically (9/11 physical),
with two timeouts. These are finite numerical results, not global guarantees.

`main.tex` now describes the hybrid/raw-line/precision workflow and separates
full-record compatibility from conditional local accuracy. Draft placeholder
values and obsolete residual-to-guarantee claims were removed, and the new
evidence is included through `solver_validation_2026_11_01.tex`. The newer
coupled-vector inverse remains a distinct model and result. Broader validation,
the remaining numerical timeouts, mathematical review, journal formatting and
the existing provenance limitations remain publication work.

Updated September 16, 2026. This supersedes the July blueprint, preserved in
`archive/REWRITE_PLAN_pre_evidence_2026-09-16.md`.

## Standing scope

**Latest direction, September 16:** the user rejects further case hunting,
including small targeted recovery cohorts, and requests one mathematical theory
for the complete eighteen-parameter problem. Stop individual-case repair runs.
The priority is a universal inverse relation and a complete decision theorem
over observation space, including singular and ambiguous systems. Distinguish
finite mathematical decidability from a practical all-case algorithm. The
earlier numerical allowances and proposed experiments below are historical;
they do not authorize more recovery trials under this latest direction.

The current theorem is [UNIVERSAL_FULL18_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/UNIVERSAL_FULL18_THEORY.md).
Its structural corollary eliminates a fixed instantaneous optical trace once,
leaving eighteen shared physical variables for any exact uniform-grid record.
It gives a fixed-model polynomial decision-complexity bound with potentially
enormous constants. The instantaneous one-axis threshold sign template is now
constructed: 11,197 root-free polynomial atoms, 119,105 arithmetic nodes, and
degree upper bound 17,408, saved in
[`axis_construction.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/axis_construction.json).
Four substitutions give the two-axis observation band. Exact original-prior
endpoints are also implemented, with Sturm-validated algebraic root isolation.
The full-18 binding now explicitly constrains the threshold signs, adds the
allowance guard, embeds the original prior, and substitutes exact rotors with
positive denominator clearing. Its saved
[`full18_binding.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/full18_binding.json)
materializes only symbolic sample k=1: all eighteen physical unknowns remain
free, alongside two observation symbols and eta. The bound artifact has
42,541 polynomial atoms and degree upper bound 60,416. The API accepts distinct
nonnegative indices at exact dt=1/20; degree depends on the largest index, so
the O(n) theorem requires consecutive indices or largest index O(n).
No multi-observation inverse decision or data recovery was performed in that
construction pass. The later decision-query implementation described below
supersedes its earlier unbuilt-engine status; the universal partition and
selectors remain uncomputed.

The subsequent exact simplification pass is recorded in
[EXACT_SIMPLIFICATION_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_SIMPLIFICATION_PROGRESS.md). Prior-based
and structural sign reductions lower the axis atom count from 11,197 to 9,901.
The retained plain binding of that template lowers the full-18 k=1 count from
42,541 to 38,507 and removes 34 constant-true guard entries. Arithmetic nodes
fall 2.2% to 416,712 and compressed size falls 2.6% to 4,083,364 bytes. The
degree upper bound remains 60,416. The exact rotor-norm shortcut produces a
larger arithmetic circuit with the same atom count and degree bound, so it is
preserved as an ablation and not selected. A distributive variant reached its
500,000-node cap and produced no complete predicate.
The remaining bottleneck is high-degree threshold comparison and exact inverse
decision, rather than merely the number of physical guard slots.

**Current implementation status.**
[EXACT_DECISION_ENGINE.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_DECISION_ENGINE.md) records the implemented
[`exact_smt_graph.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_smt_graph.py),
[`exact_native_accuracy.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_native_accuracy.py),
[`exact_recovery_queries.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_recovery_queries.py) and
[`exact_real_backend.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_real_backend.py). The code now
expresses both compatibility and the full18 compatible-center/universal-truth
accuracy question, with a bounded exact-real solver interface. The small graph
retains eighteen physical unknowns and adds thirty trace variables per sample;
it trades auxiliary dimension for shorter expressions. The native tangent
constants have compact exact circuits, which do not lower their algebraic
degree.

The complete symbolic optical queries have been parsed, type checked and
checked for quantifier scope only. **No optical solver check has been run.**
Backend decision controls used synthetic algebraic examples. There is no
optical decision-runtime evidence, new archive resolution or recovery result.
SAT/UNSAT output is trusted solver evidence, not an independent proof
certificate; construction/isolation budgets can fail and solver resource
limits can produce UNKNOWN. These outcomes must remain distinct from a proved
accuracy obstruction.

The query-export example uses exact rational 1/1,000,000 native tolerances as
an encoding control, not a new research acceptance threshold. Exact rational
1/1000 is also distinct from the binary64 rational represented by archived
`0.001`; preserve the intended boundary convention explicitly.

[STRUCTURED_THRESHOLD_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/STRUCTURED_THRESHOLD_ELIMINATION.md)
adds an exact eight-root last-prism threshold construction. Its axis-template
degree upper bound is 16,896 instead of 17,408, with forty fewer polynomial
atoms and somewhat larger arithmetic/storage counts. This is a modest local
representation improvement, not a new full18 degree bound or an inverse
decision. The priority is useful exact full18 decisions and accountable costs
using these structures, with no new recovery cohort.

The earlier instruction authorized focused deterministic mathematical and
numerical development with small, predeclared checks and hard time limits.
That allowance produced the results below and is superseded by the latest
direction above. The population replay and its repair pass remain stopped.
An unfinished queue is not a proof
obligation to fill by brute force. The first implementation and validation
results are recorded in [ALGEBRAIC_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_PROGRESS.md).

The subsequent bounded global tests and prior-wide optical theorem are in
[DETERMINISTIC_GLOBAL_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/DETERMINISTIC_GLOBAL_PROGRESS.md). The tested
low-order outer relaxations did not narrow parameter intervals within their
time budgets.
GLOBAL_OPTICAL_MARGINS.md corrects the earlier unbounded-grazing concern for
this prior, without providing a positive exit TIR margin or recovery theorem.

[ELIMINATION_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ELIMINATION_PROGRESS.md) now supplies a certified
data-dependent collective bound: the fixed ten-sample scan requires at least
one wedge above 0.442 degrees, with every other parameter retaining its full
prior. It also reduces the quadratic graph from 1,730 to 903 variables, while
retaining all eighteen physical unknowns, and proves a source-position
amplification bound of 11/2. The small reduced-LP test did not produce a useful
positive bound by itself. These are supporting results; they do not resolve
the archived inverse tail. The user's subsequent correction explicitly
prioritizes recovering all eighteen parameters or resolving archived failures.

[FULL18_RECOVERY_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FULL18_RECOVERY_PROGRESS.md) records the resulting
four additional numerical recoveries: one development case, two successes in a
frozen three-case pilot, and a separate five-order repair of its retained
failure. A physical weak-prism response dictionary detects the coupled sideband
pattern, then full nonlinear completion recovers all eighteen coordinates.
The earlier mathematical target was a verified frequency/background coverage
argument for that mechanism, followed by full-18 accuracy certification.
[PHYSICAL_DICTIONARY_CERTIFICATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_DICTIONARY_CERTIFICATION.md)
states the conditional exclusion and separation theorems and their unverified
numerical obligations. Do not present these numerical recoveries as executions
of the conditional certificate or as a population guarantee.

## Working title

Full-parameter Risley-prism inversion: physical frequency recovery and deterministic limits

## Central question

Which physically admissible systems can explain the observed time series within
a declared hard position-error allowance, and how far apart are their parameters?

The target is the full eighteen-parameter inverse, with every coordinate unknown
and assessed at its stated native tolerance. The internal fourteen-plus-four
affine decomposition does not fix four parameters, remove their uncertainty,
or replace the target with a fourteen-parameter benchmark.

The exact deterministic minimax error, for positive coordinate tolerances and
unrestricted estimator outputs, is half the compatible-set diameter. Equivalently,
R*(eta) = omega_tau(2 eta)/2. This elementary identity organizes the evidence;
it does not claim novelty for a general optimal-recovery principle or provide a
computable global inverse by itself.

## Mathematical thread

1. **Declare the model and acquisition.** Reduced per-axis physics, ordered
   calibrated samples, known fixed dimensions, bounded parameter domain, positive
   branch margins, application-specific coordinate tolerances. Samples do not
   establish continuous-time physical regularity between them.
2. **Establish local stability where justified.** A verified weighted bound on
   C J - I below one gives a quantitative local inverse inequality. The saved
   audit contains 15,759 admissible truth-centered local boxes; some are tiny.
   This is conditional on the arithmetic enclosure assumptions and gives neither
   global uniqueness nor a blind initialization.
3. **Explain the weak limit algebraically.** A zero wedge removes speed and phase.
   A zero FIRST wedge additionally allows its glass index to be exchanged for
   beam-position offsets while preserving the complete downstream ray. Along
   a compensated fixed-gain family, two integrations bound the output change
   by K |u| |Delta n|. Later prisms need separate analysis.
4. **Turn indistinguishability into a negative theorem.** Two physically valid
   systems compatible with the same y impose a half-separation error floor.
   Distinguish this actual-observation statement from a midpoint observation
   constructed for a uniform minimax bound. The saved 723421 example supplies
   a concrete threshold; the symbolic K is not yet a certified population bound.
5. **Explain algorithmic repairs without turning them into guarantees.** Gain
   coordinates are an invertible reparameterization. Spectral collisions merge
   torus coefficients, while physical local rank can remain full. Search and
   optimization changes alter which solution is found, not information in the
   physical data. Saved ablations and negative results delimit these claims.

Current self-contained statements and proofs: `failure_geometry.tex`, included
by `main.tex`. Readable evidence map and outstanding gaps: `FAILURE_THEORY.md`.

## Evidence to report

- Retained archive: 669,574 noiseless cases; 651,172 numerical recoveries and
  18,402 failures at native max error below 0.001. Do not infer a physical
  population success rate before auditing admissibility among successes.
- Failed population: 2,643 proved branch violations; 15,759 local boxes.
- At eta=1e-5 and native tolerance .001: the frozen stored pairs prove 6,701
  actual-observation accuracy obstructions. Other stored thresholds differ;
  this partition does not explain noiseless failure.
- Completed targeted cohorts: 339 near fits + 30 stratified + 6 exact collisions
  (375 adaptive development cases), plus 16 fresh frozen-policy cases. Preserve
  that separation; 391/391 is not the population rate of one solver.
- The stopped replay is partial evidence. Preserve baseline failures and adaptive
  repairs separately. Its unfinished queue contributes no success counts.
- Read-only recount gives 500 distinct saved recoveries before the new physical
  dictionary work; stale summaries showed 499. Four new recoveries bring the
  saved total to 504, with 15,255 admissible cases still without a saved recovery.
  The frozen new pilot is 2/3, not 3/3; its separate adaptive order repair and the
  selected development case must remain separate. Observations for these four
  were regenerated with the current model because original cloud arrays and
  exact executable revision are unavailable.

## Proof obligations to prioritize

The user's request to search for stronger theory led to
[ALGEBRAIC_INVERSE_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_INVERSE_THEORY.md). That phase's exact
polynomial representation and native-unit comparison work are now implemented,
along with the bounded decision-query layer. The current priority is the
computational and evidentiary gap between those complete formulas and useful
full18 exact decisions. Real-algebraic theory covers boundary questions in
principle; no practical all-case runtime follows. Earlier allowances for
bounded recovery checks do not authorize additional case evaluations.

The user's subsequent priority is an algorithm that can handle the admissible
tail with a defensible result. The concrete design and direct proofs now live
in [GLOBAL_INVERSE_DESIGN.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_INVERSE_DESIGN.md). It is a mathematical
design, not a complete implemented global solver. Its regional exclusion
primitive has now passed bounded checks; see ALGEBRAIC_PROGRESS.md. The first
priority in that earlier phase was recovering or validly resolving actual
cases while the population replay stayed stopped. The complete-inversion assessment is recorded in
[FULL18_RECOVERY_TARGET.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FULL18_RECOVERY_TARGET.md).

**Previous bounded-experiment priority, now superseded.** Start from the newly working physical-dictionary mechanism. Establish
   deterministic bounds for background/glass uncertainty and the Taylor
   remainder; turn frequency profile scores into validated lower bounds on
   continuous cells; preserve all physical orders. Connect any resulting
   confinement to all-eighteen-coordinate accuracy, rather than treating a
   small residual as success. The four numerical recoveries are evidence for
   pursuing this route, not proof that its global hypotheses hold.

1. Develop useful exact decisions from the implemented compatibility and
   compatible-center/universal-truth queries, preserving all eighteen unknowns,
   zero wedges, collisions and strict physical branches. Exact native constants
   and a bounded solver interface now exist; optical query validation has
   stopped at parsing, types and scope. Assess threshold/affine structure,
   degree growth and auxiliary-variable costs before interpreting synthetic
   backend performance as optical evidence. The eight-root threshold identity
   lowers its instantaneous degree bound modestly; it does not lower the saved
   full18 bound. Preserve exact rational-versus-binary64 tolerance conventions,
   construction failures and UNKNOWN, and distinguish trusted SAT/UNSAT from
   independent certificates. Per-record transformed rational/algebraic model
   extraction is implemented but unexercised on optical decisions. Universal
   observation-space success/adversary selectors, useful obstruction certificates
   and practical decision cost remain open; the failed distributive construction
   does not justify repeating it at a larger node budget.
2. Develop global exclusion with exact affine elimination: fourteen nonlinear
   coordinates, four-variable outer linear programs, verified dual residual
   lower bounds and affine-coordinate enclosures. Preserve all physical
   orderings and collision branches. Tight directional bounds, complete domain
   coverage and arithmetic provenance are needed before claiming a practical
   global inverse. Conditional convergence needs compact regular domains,
   convergent arithmetic and strict decision gaps; it gives no useful runtime
   bound on the whole original prior.
3. Bound the mixed derivative of the compensated weak-first-wedge family using
   explicit optical margins and permitted parameter ranges. First derive the
   formula and dependence on assumptions; do not silently substitute an SVD or
   fitted sensitivity for a uniform finite-path bound.
4. Characterize which nuisance directions remain for weak later prisms and when
   external glass or source calibration removes the first-plate ambiguity.
5. State collision phase readout for grouped temporal coefficients and sampled
   frequency aliases. Isolate sufficient initialization conditions from physical
   identifiability assumptions.
6. Complete the logical and arithmetic provenance chain: current artifacts omit
   some runtime/scaling dependencies and store hashes of preconditioners instead
   of self-contained interval proof objects. Existing replays share primitives.

The latest authorization permits exact symbolic construction, algebraic
controls and read-only audits; it forbids further archived-case hunting.
No practical all-case convergence rate, sharp wedge cutoff or guaranteed
recovery time is asserted while these obligations remain open. The exact
instantaneous template, full-18 symbolic binding, exact native comparisons and
bounded decision-query layer are implemented. The full optical queries have
not undergone a solver check, and no universal partition, practical runtime
guarantee or additional archive resolution has been obtained.

## Manuscript status

The abstract, principal claim statements, local-identifiability paragraph,
constructive ambiguity theorem, segment floor, local hardware verdicts,
validation narrative, limitations and conclusion now follow the evidence.
The old blueprint's Fisher guarantees and recovered-or-impossible promise are
retired. Existing Fisher formulas are auxiliary model-dependent diagnostics.
Historical placeholder figures/values elsewhere remain draft material and must
be tied to saved evidence or removed before submission. The physical-model
exposition, literature claims and unreviewed auxiliary results still need a
complete submission review. The current PDF has not been regenerated by this
mathematical editing pass.
