# Exact backend using shared rotor powers

October 14, 2026. The shared-rotor reformulation is now connected to an
executable exact real-algebraic backend. **The completed experiments do not
demonstrate an end-to-end speedup.** Every full-record query remains unresolved
at its stated time or memory limit. No compatible scanner has been excluded
by an unresolved result.

## Fixed problem and exact scope

Both encodings use the same coupled three-dimensional vector-Snell scanner,
all 200 observations in
[the original scan record](../../continuation_2026_10_13/roundtrip_demo/scan_input.json),
exact times `k/20`, and the original
coordinate error allowance `1/2000000 = 5e-7`. Observations remain the original
six-decimal strings. The record SHA-256 is
`fe1a194df574aaa58dee8a1362781b439457f4333984b3f87297a4c5dc28e056`.

All eighteen original native ranges are retained:

| Parameters | Original range, inclusive |
| --- | --- |
| Three rotation speeds | -3.5 to +3.5 Hz |
| Three wedges and three phases | -18 to +18 degrees |
| Three glass indices | 1.3 to 1.8 |
| Two beam angles | -25 to +25 degrees |
| Two source coordinates | -5 to +5 |
| Common gap | 2 to 15 |
| Screen distance | 50 to 200 |

There is no supplied local neighborhood, candidate, truth, saved inverse
projection, spectral initialization, or distinct-speed assumption. Zero
wedges and colliding, signed, or zero speeds remain in the formula. Physical
prism order, positive refraction roots, transmission signs, and forward
surface traversal are enforced identically in both versions.

Angular limits are exact algebraic numbers. Sturm-validated isolating
intervals identify those constants; they do not replace or narrow the native
ranges. Glass endpoints are the exact rationals `13/10` and `9/5`.

## Implementation

- `compiler.py` constructs either the direct-power or shared-power polynomial
  graph. The lifted variant uses radix 16 and retains all eight combinations
  of the two circle charts. Their Boolean selectors remain free; no chart
  is selected from an estimated scanner.
- `compact.py` optionally eliminates 6,600 deterministic helper variables,
  substituting their definitions in every remaining equation and inequality.
- `benchmark.py` runs matched queries in fresh, sequential worker processes,
  recording source and input hashes, resource limits, timings, status, and
  backend statistics. The installed isolated backend is Z3 5.1.0.0 from
  `.codex-deps/z3_exact`.

The feasibility pipeline uses `simplify`, `tseitin-cnf`, and exact `nlsat`
with `zero_accuracy=0`, `inline_vars=False`, no randomized assignment or
variable shuffling, and seed zero. It omits `solve-eqs` preprocessing, which
could erase the shared representation. Default NLSAT ordering is enabled.
The optional `giant_first` experiment changes assertion encounter order and
disables reordering while preserving the exact constraint multiset. The
public Z3 API does not expose the final internal variable map, so this is
an ordering strategy, not verification of a particular projection order.

The `project_gap` query is actual existential quantifier elimination:
all coordinates except gap, including chart Booleans and internal rays, are
quantified, and Z3 `qe` is called with nonlinear elimination enabled. A
projection is accepted only if the result is precise, has no residual
quantifiers, and has no free coordinate other than gap. Its internal
preprocessing and elimination order are controlled by the QE backend; the
NLSAT feasibility flags do not force the same choices inside `qe`.

SAT means nonemptiness, not a description of all solutions. UNSAT excludes
exactly the queried compatible set. UNKNOWN, timeout, memory exhaustion, or
an incomplete quantified residual excludes nothing. These runs produced
neither a complete compatible-set decomposition nor a completed gap range.

### Exact helper elimination

Each removed equation has the explicit form `a = f(previous variables)`.
The implementation checks that each selected variable has exactly one such
definition and that the dependency graph is acyclic. Recursive substitution
then removes the definitions and rewrites **every** remaining assertion.
Every assignment of the retained variables has exactly one extension to the
removed helpers. This proves equality of the existential compatible sets,
without division, rank assumptions, numerical pivots, or additional branches.

The eighteen physical coordinates, three shared rotations, chart selectors,
sampled tilts, five positive optical roots per sample, and intersection
positions are retained. This pass eliminates redundant definitions; the
remaining nonlinear elimination is still expensive.

## Measured representation sizes

| Submitted formula | Real variables | Boolean chart variables | Assertions | Maximum polynomial degree | Expression DAG nodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 11,218 | 0 | 15,437 | 401 | 68,619 |
| Shared rotor | 11,221 | 3 | 16,025 | 41 | 70,746 |
| Direct, helper elimination | 4,618 | 0 | 8,837 | 401 | 55,219 |
| Shared rotor, helper elimination | 4,621 | 3 | 9,425 | 41 | 57,346 |

This execution uses the exact existential optical graph, with sample-specific
auxiliaries. It has **not** compiled the earlier theoretical predicate with
all sample roots eliminated and only 18 or 21 shared real coordinates.
Consequently the measured input-degree comparison is **401 versus 41**.
The earlier bounds **1,076,096 versus 108,416** concern the different,
fully sample-eliminated representation. Neither degree ratio is a measured
runtime ratio. The lifted graph also adds variables, chart cases, and nodes.

## Full-record benchmark results

Each row compares the same full original prior, all observations, and the
same hard error allowance. Memory limit: 768 MB per worker. Times below are
seconds spent in the solver phase, excluding compilation and instrumentation.
Each configuration has one matched pair; no population or statistical claim
is made.

| Query and setting | Direct | Shared rotor | Interpretation |
| --- | --- | --- | --- |
| Feasibility, default ordering, 15 s | 15.22: timeout | 15.23: timeout | Both UNKNOWN |
| Gap projection, 15 s | 14.80: memory limit | 12.46: memory limit | Both UNKNOWN; earlier failure is not a speedup |
| Feasibility, encounter ordering, 60 s | 60.21: timeout | 4.46: memory limit | Ordering made lifted memory behavior worse |
| Feasibility after helper elimination, default, 15 s | 15.11: timeout | 15.12: timeout | Both UNKNOWN |
| Gap projection after helper elimination | 60.05 total wall: terminated | 60.05 total wall: terminated | Both UNKNOWN; no solver completion time |

For the last row the backend did not return at its requested internal
15-second timeout. The parent terminated each worker at its external
60-second wall limit, including about 10 seconds of construction and
instrumentation. Those are total wall times, not completed solve times.

Uncompacted construction took approximately 1.1--1.4 seconds. Construction
including helper elimination took approximately 4.6--5.0 seconds; the
elimination pass itself took 3.47--3.65 seconds in that pair. Diagnostic DAG
traversal and metadata serialization add further wall time and are recorded
separately through phase timestamps. No build-time saving is claimed.

Saved evidence:

- `benchmark_summary.json`: compact comparison of all ten queries.
- `full200_benchmark/results.json`: initial feasibility and gap-QE comparison.
- `ordered_full200_benchmark/results.json`: 60-second ordering comparison.
- `compact_full200_benchmark/results.json`: helper-eliminated feasibility.
- `compact_full200_projection/results.json`: helper-eliminated gap projection.

Every folder contains its plan, input hash, and individual results. The later
compact runs also archive the three local implementation files in
`source_snapshot/`; these are evidence snapshots, not standalone relocated
packages. Earlier runs preceded that archiving feature. Their plans record
source hashes. Optional ordering and compaction were added between experiments;
within each pair the implementation and configuration were the same except
for direct versus lifted rotor encoding.

## Verification and replay

`check_compiler_contract.py` independently checks all original prior atoms,
all 800 observation inequalities, 3,400 strict physical guards, 1,000 optical
root equations, the identical optical graph, and all eight chart combinations
on the complete record. The
[rotor-lift folder](../../continuation_2026_10_13/analytic_rotor_lift/)
contains the independent symbolic Snell/geometry identities, exact-prior
minimal-polynomial checks, and prior exact rotor-atlas tests.

`check_compact_contract.py` independently uses a topological sort and Z3's
substitution operation to verify the helper pass, rather than reusing its
recursive rewriter. It checks all 6,600 definitions and every remaining
assertion in both complete graphs, retained outputs and coordinates,
unchanged original inputs, and both ordering strategies. Both compiler and
compact contract checks pass. These are exact structural checks of the
compiler transformations, not completed nonlinear inverse queries.

Run from the repository root, choosing a fresh output directory:

```powershell
python research/full18/continuation_2026_10_14/elimination_backend/check_compiler_contract.py
python research/full18/continuation_2026_10_14/elimination_backend/check_compact_contract.py
python research/full18/continuation_2026_10_14/elimination_backend/benchmark.py --modes feasibility,project_gap --timeout-ms 15000 --memory-mb 768 --output research/full18/continuation_2026_10_14/elimination_backend/replay_direct_lifted
python research/full18/continuation_2026_10_14/elimination_backend/benchmark.py --compact --modes feasibility,project_gap --timeout-ms 15000 --memory-mb 768 --output research/full18/continuation_2026_10_14/elimination_backend/replay_compact
```

The benchmark defaults to **all** samples. A satisfiable subset does not
establish full-record compatibility; an exact UNSAT subset would exclude
the full set containing those constraints. All experiments saved here use
all 200 samples. The complete analytic
inverse remains constructed in principle; its practical full-prior execution
remains unfinished. These tests identify a failure of this backend strategy
to finish within its budgets, not a failure of the inverse theorem or a proof
that the reformulation can never improve another elimination strategy.
