> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/VERIFIED_LP_CONTRACTOR_2026_09_27.md)

# Singleton-aware verified LP contraction for shared polynomial cells

The new adapter is
`risley_lattice/verified_lp_contractor_2026_09_27.py`. It composes the existing
quadratic outer LP and exact dual verifier with a shared polynomial network,
including singleton hardware/auxiliary coordinates and call-local cuts.
Existing modules and frozen results were not modified.

The executed nonoptical control passes **46 checks**. In its main fixture,
18 shared hardware coordinates and two auxiliaries remain in the original
20-coordinate map. The equations

    c*u=3*h,  u+h=1,  c=3,  h,u in [0,1]

leave `h,u` in `[0,1]` at the natural interval contractor's fixed point.
The verified LP contracts both exactly to `[1/2,1/2]`. This is correlation
across constraints, not a tighter independent evaluation of either equation.
The fixture is an abstract rational network; no optical record was formed.

## Integration interface

    adapter = VerifiedLPContractor.from_network(network)
    result = adapter.contract(
        bounds,
        extra_constraints=local_cuts,
        coordinates=selected_original_indices,  # omitted: all coordinates
        max_rounds=1,
        max_proposals=64,
        time_limit=1.0,
        include_events=False,
    )

The constructor also accepts `(variable_names, constraints, shared_indices)`
with `shared_indices` as a keyword; `from_graph(graph)` preserves the full
18-coordinate graph prefix. Constraints may be the existing graph
`Constraint/Polynomial` objects or the existing network's compiled terms.

`bounds` contains a finite ordered rational interval for every original
coordinate. Exact singletons are allowed. Inputs follow `poly_dual`'s exact
rational conversion semantics: a floating number denotes its stored binary
rational value, not an automatically outward-rounded real coefficient.

Results use `status='excluded'` only after a verified contradiction.
Otherwise `status='unresolved'`, including when all coordinates are fixed
or no bound can be improved. The returned nonempty `box` always has the
original coordinate count and index map. `changed_indices`,
`changed_shared_indices`, `shared_indices`, `retained_coordinate_count`,
proposal counts and per-round reduction maps are supplied. `include_events`
adds the accepted bound proofs and their actual proof boxes for replay.

An optional `proposer(lp,index,sense,time_limit)` hook replaces numerical
proposals. `index=None` requests an upper bound on the zero objective for
exclusion; other indices refer to the current **reduced** LP coordinates.
The proposer receives a private copy of that LP. An exception, missing
certificate or failed verification leaves the corresponding box unchanged.
A numerical failure flag alone is neither positive nor negative evidence:
any supplied valid dual may still certify a bound by residual correction.

## Exact singleton elimination and the preserved outer-set invariant

At each round, substitute every singleton `x_i=c_i` in every base and local
polynomial. In particular, `x_i*x_j` becomes `c_i*x_j`, `x_i^2` becomes
`c_i^2`, and zero products disappear exactly. Repeated occurrences of a shared
coordinate use the same value and map; no sample-specific hardware copies
are introduced. The remaining coordinates retain their original order and
have strictly positive widths, as required by `build_relaxation`.

Constant constraints are checked with their exact original semantics:
`eq`, `ge`, `gt`, and `ne` are all distinguished. A false constant gives a
separately rechecked contradiction. True constants can be removed. For
nonconstant constraints, the existing outer LP relaxes `gt` to `ge` and
omits `ne`; neither operation can remove a compatible point. An all-singleton
consistent system returns unresolved without invoking an optimizer.

For each remaining coordinate, the existing LP normalization is
`x=center+scale*z` with positive scale. Every compatible point lifts to
the existing McCormick/square outer relaxation. A verified normalized bound
therefore gives an original-coordinate bound by this exact affine map.
Intersecting it with the current interval preserves every compatible point.
An empty intersection is a contradiction, never a heuristic exclusion.
The next round rebuilds from the contracted box and eliminates any newly
created singletons. Bounds within a round are all proved on that round's
outer box and remain valid on its subsequently narrowed subsets.

## The acceptance boundary is the actual LP

`verify_lp_proposal(lp,proposal,index=...,sense=...)` reconstructs an exact
`poly_dual.verify_bound` result using the **actual** LP rows, RHS values,
bounds and requested objective, taking only dual multipliers from the
proposal. It then requires the canonical witness context and the claimed
exact bound to match that reconstruction. It does not merely replay an
arbitrary witness's self-declared problem.

Thus a valid certificate for another box, objective, constraint system or
sign cannot authorize contraction here. Floating objective values, solver
status and a `verified` flag are not authorities. Signed equality multipliers
and nonnegative inequality multipliers remain subject to exact residual
correction over the full lifted box. Poor duals can yield weak but safe bounds;
negative inequality multipliers or corrupt contexts are rejected. The
canonical comparison also distinguishes Boolean and integer indices.

The report records all module input/source hashes. This source-level adapter
does not provide a standalone verifier for an arbitrarily edited whole-run
summary; accepted events are replayed by rebuilding their reduction from
their recorded proof box and the original constraints.

## Local cuts and bounded effort

Extra constraints are created for one `contract` call and never stored in
the adapter or base network. They must already be proved necessary on the
entire input cell; for example, a separately verified rotor-support cut may
be passed on the branch for which its premise holds. This adapter checks the
resulting LP algebra, not the external optical provenance of a cut.

For disjunctions, apply the appropriate local cuts in each child call, then
take the hull of surviving child boxes. Do not attach one child's cuts to
that hull or to siblings. The control checks that opposite local cuts can
tighten opposite halves while their survivor hull recovers the parent.
Repeating a base call after a cut or local exclusion reproduces the base
result, demonstrating the absence of persistent cut leakage.

Round and proposal budgets are finite. The proposal time limit controls the
optimizer call, not all Python construction/verification wall time. Exhausted
budgets retain the remaining uncertainty. There is no completeness,
termination-to-solution, physical existence, or full18 recovery claim.

## Reproduction

Run `python experiments/verified_lp_contractor_2026_09_27_control.py`.
The report is
`experiments/results/constructive_turbo_2026_09_27/verified_lp_contractor_2026_09_27.json`.
Controls include shared correlation, exact quadratic singleton substitution,
new singletons on a later round, all four constant relations, strict/nonzero
boundary branches, local-cut scope, actual-LP witness rebinding, forged rows/
bounds/objectives, private-proposer mutation, residual-corrected poor duals,
exceptions, zero budgets and preservation of existing source files. All
optical evaluation counters are zero.
