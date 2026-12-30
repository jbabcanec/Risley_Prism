> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_SIMPLIFICATION_PROGRESS.md)

# Exact simplification: fewer sign tests, high degree remains

September 16, 2026. This pass uses symbolic construction, exact algebraic
controls and saved-artifact inspection. No observations, archived cases,
optical forward evaluations or inverse optimizers were used. All eighteen
physical unknowns and the original parameter prior remain represented.

## Result

The retained simplification reduces the saved symbolic k=1 full-18 predicate
from **42,541 to 38,507 polynomial sign atoms**, a 9.5% reduction. It reduces
43 named sign-conjunction entries to the nine nontrivial conditions. The
36 coordinate-bound comparisons remain in the embedded exact prior.

Arithmetic nodes fall from **426,042 to 416,712** (2.2%), and compressed size
falls from **4,191,046 to 4,083,364 bytes** (2.6%). The maximum syntactic degree
upper bound remains **60,416**. The retained path therefore makes the circuit
modestly smaller but does not remove the high-degree inverse-decision
bottleneck. Construction took 13.094 seconds versus 12.125 seconds for the
frozen baseline; these single construction records establish no runtime
improvement. They are not inverse-solver timings or recovery results.

The complete records are
[`full18_binding.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/full18_binding.json)
and [`prior_structural_plain_full18_1.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/prior_structural_plain_full18_1.json).
Both use only symbolic sample index k=1 at exact dt=1/20, with two observation
symbols and eta free. No multi-observation inverse decision has been run.

## Exact changes

The proofs are in [EXACT_SIMPLIFICATION_LEMMAS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_SIMPLIFICATION_LEMMAS.md).

1. **Use the original prior to remove redundant physical guards.** Positive
   glass entry roots and intersections follow from the declared prior. The
   selected transmitted root implies forward propagation. The first exit
   radicand is bounded below by 413/24000. The second and third exit-radicand
   guards remain strict and must remain in each axis predicate.
2. **Use the proved positive output denominator.** On that domain,
   sign(T/L-q)=sign(T-qL), so the extra L factor can be removed. This is a
   prior-dependent equivalence, not an identity for arbitrary unrelated
   instantaneous inputs.
3. **Simplify exact sign expressions.** Extract common factors from sums,
   factor root-free products, and replace signs that follow algebraically.
   A positive summand cannot be deleted merely because its sign is known.
4. **Test the rotor identity before clearing denominators.** The exact map
   satisfies U_i²+W_i²=a_i², including zero wedges and every nonnegative sample
   index. The new binder verifies each annotated 1+V_i²+W_i² expression and
   replaces it by 1+a_i². The identity and implementation passed their checks,
   but this materialization is larger than binding the same template without
   the shortcut. It is retained as an ablation, not the selected code path.
   Both paths drop only accepted constant sign guards and retain false guards.

The full-18 binder embeds the original binary64-endpoint prior and the required
domain of the specialization. It does not substitute supplied values for any
physical parameter or divide by a wedge, speed, or speed difference. Zero-
wedge, zero-speed and exact-collision strata are preserved.

## Measured construction stages

- The frozen unrestricted instantaneous axis template contains 11,197 atoms,
  119,105 arithmetic nodes and 16,850 sign nodes, with degree upper bound
  17,408.
- Prior-based guard/denominator simplification gives 10,829 atoms, 116,895
  arithmetic nodes and 16,289 sign nodes. Construction took 12.406 seconds.
  See [`prior_only.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/prior_only.json).
- Adding structural sign simplification gives 9,901 atoms, 116,309 arithmetic
  nodes and 15,106 sign nodes: 11.6% fewer atoms than the frozen axis template.
  The degree upper bound remains 17,408. Construction took 13.578 seconds.
  See [`prior_structural.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/prior_structural.json).
- Binding that template with exact rotor-norm replacement gives 38,507 atoms,
  473,588 arithmetic nodes and 58,712 sign nodes, in 12.687 seconds. Three
  radial nodes were verified and 34 constant-true guard slots removed. The
  degree upper bound remains 60,416. The compressed artifact is 4,448,047 bytes.
  See [`prior_structural_full18_1.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/prior_structural_full18_1.json).
- Binding the **same** prior/structural template with the frozen original
  binder, then removing accepted constant guard slots, gives the retained
  38,507 atoms, 416,712 arithmetic nodes and 58,712 sign nodes. Its degree
  upper bound remains 60,416, its compressed size is 4,083,364 bytes, and
  construction took 13.094 seconds. This comparison isolates the norm
  shortcut: it adds arithmetic nodes and bytes without reducing sign atoms
  or the degree bound, so the plain binding is selected.

The syntactic degree bounds may overestimate expanded degree because the
circuits retain unexpanded sums and products. An unchanged bound does not
prove that no further exact cancellation is possible. It does show that this
pass has not established a lower decision-polynomial degree.

## Preserved unsuccessful construction

The separate distributive variant expands squares with at most four terms and
flattens scalar multiples of sums. Its small free-polynomial controls passed,
but construction reached **500,000 arithmetic nodes** at the threshold
comparison after **30.172 seconds** and stopped. It produced no complete
predicate and supplies no improved atom count or degree result. The failed
attempt remains saved in
[`distributive_variant.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/distributive_variant.json).
It was not rerun with a larger cap.

## Verification and limitations

[`exact_prior_axis_audit.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/exact_prior_axis_audit.json)
checks that the prior-specialized recurrence retains the same numerator,
denominator and nine root radicands, together with the required domain and
strict later-exit guards. Its serialized-circuit checks verify exact rational
coefficients, the reported counts, and the radial metadata.

[`rotor_simplify_check.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/rotor_simplify_check.json)
records exact free-polynomial norm identities, synthetic substitution and
constant-guard controls, prior preservation, and rejection of incorrect radial
patterns. These checks do not evaluate optical fixtures. Full compiler
equivalence is not established by test coverage alone; it relies on the
mathematical transformation proofs and the implementation audit. Frozen
baseline sources and artifacts remain unchanged.

The selected plain-binding artifact passed the independent
[`exact_plain_binding_audit.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/exact_plain_binding_audit.json):
hashes, the exact original prior, all eighteen live variables, nine required
constraints, removed constant-true guards, axis mapping and complete dependency
reachability were checked. This audit did not rerun the binder or an optical
model; the verified degree upper bound remains 60,416.

The independent
[`exact_rotor_simplify_audit.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/exact_rotor_simplify_audit.json)
checks the saved norm-binding artifact: all eighteen live physical variables,
the unchanged original prior, four observation bounds, four retained strict
exit guards, three verified radial substitutions, and all 34 removed guards.
It also verifies the reported counts and source/input/output hashes.

Three local lemmas in
[`ExactSimplification.lean`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/formal/Risley/ExactSimplification.lean) passed
Lean with no diagnostics: positive forward output from the stated root
hypotheses, equivalence of a nonnegative comparison after multiplication by
a positive denominator, and positivity of the rotor denominator. The saved
[`lean_exact_simplification_check.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/lean_exact_simplification_check.json)
records the external build and matching repository source. This formalization
does not cover the entire Python compiler, the full prior-to-hypothesis map,
or inverse recovery.

## The next bottleneck

The read-only
[`structure.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/simplification_2026_09_16/structure.json)
locates the original degree growth: the axis threshold comparison reaches
degree upper bound 17,408 and uses 10,963 atoms, while every physical guard has
degree upper bound at most 512. At bound sample k=1 the x-axis threshold reaches
60,416, versus at most 2,048 for its physical guards. Simple extraction of
structurally visible common positive rotor-denominator factors found no
atom-wide reduction. This does not rule out deeper polynomial identities.

The next target is the threshold and inverse-decision structure: preserve the
affine geometry/source dependence where useful, avoid needless repeated
radical-norm expansion, and assess exact decision methods on the factored
representation. The two axes share fourteen physical coordinates; each axis
adds its own beam tangent and source position. That separation is a structural
opportunity, not permission to fix the four remaining unknowns.

An exact engine must still decide compatibility and the quantified full-18
accuracy condition, then produce a compatible estimate or a valid obstruction.
No universal fast solver, practical all-case runtime, unique recovery, or
resolution of additional archived failures follows from these simplifications.
No further archived-case hunting is part of this direction.
