> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SHARED_POLYNOMIAL_CONTRACTORS_2026_09_27.md)

# A shared-coordinate polynomial contractor and constructive disjunction

September 27, 2026. Implemented in
`risley_lattice/polynomial_contractors.py`. This is a sound whole-cell
pruning component for the supplied rational quadratic constraints. It
retains every variable and has a direct adapter for the existing reduced
graph, including all eighteen transformed physical coordinates.

The concrete result is stronger than an API: exact nonoptical controls
show contraction of one common hardware coordinate by two sample
constraints, rejection lost by giving samples independent hardware, and
shared-coordinate constructive disjunction that contracts a cell where
the unsplit network stalls. There is no claim of an optical inverse,
whole-prior contraction rate, or successful physical recovery.

## 1. Interface and invariant

    network = PolynomialContractorNetwork.from_graph(graph, extra_constraints)
    result = network.contract(bounds, max_steps=10000)
    disjunction = network.cid(bounds, coordinate=9, slices=4)

`bounds` supplies one finite rational interval per graph coordinate.
Singleton intervals are supported. `from_graph` requires the existing
first-eighteen physical-coordinate convention and includes every
equality and inequality. Extra constraints enter the same network.
All occurrences of coordinate `i` reference the same interval. The
`shared_indices` metadata never removes, fixes, or duplicates coordinates.

Write `S` for the real solution set of every supplied constraint, using
the supplied relations `eq`, `ge`, `gt`, and `ne` exactly. On input box
`B`, a returned box `C` obeys

    S intersection B subset C subset B.                 (1)

`status="excluded"` means a proved empty intersection. Every nonempty
output is `status="unresolved"`, even at a propagation fixed point.
There is no `feasible` output. A box may contain excluded boundary
points, disconnected feasible components, or no solution at all.

The adapter inherits the semantics of the supplied graph. In particular,
the existing reduced graph uses closed outer branch guards. This module
does not turn those guards back into a strict physical-existence claim.
For an original graph relation supplied as `gt` or `ne`, however, the
strict relation is preserved in the rejection test below.

## 2. Exact range and term isolation

Coefficients and interval endpoints use `Fraction`, with the repository's
`poly_dual.exact_rational` conversion. A supplied floating number denotes
its exact stored binary value; it does not denote a decimal enclosure.
Thus this adapter does not erase the existing distinction between a
native stored-binary prior endpoint and an intended exact decimal prior.
It propagates whichever exact rational bounds the caller supplies; their
validity as physical outer bounds remains a separate obligation.
Specifically, `ReducedTransferGraph` uses the native stored-binary glass
bounds `Fraction(float(LO[i]))` and `Fraction(float(HI[i]))`; the separate
generic `algebraic_graph.build_graph` uses exact `13/10` and `9/5`.
Quadratic monomials are constant, linear, squares, or products of two
distinct coordinates. Repeated-variable squares use their exact real
interval image rather than multiplying two independent copies.

For a constraint polynomial `p`, its natural interval range `P(B)` is
formed by summing the enclosed monomials. It contains `p(x)` for every
`x in B`. The exact rejection conditions are:

- `p=0`: zero lies outside `P(B)`.
- `p>=0`: the upper endpoint of `P(B)` is negative.
- `p>0`: the upper endpoint of `P(B)` is nonpositive.
- `p!=0`: both endpoints of `P(B)` are zero.

A range that crosses zero is inconclusive for a nonzero guard. Strict
positivity with range `[0,b]`, `b>0`, is also unresolved. The program
does not replace a failed margin test with an exclusion.

For each nonconstant term `t` of `p=t+r`, enclose the other terms by
`R=[rlo,rhi]`. Every solution of an equality satisfies

    t in [-rhi,-rlo].

Every solution of a nonnegative or strictly positive inequality satisfies
the weaker closed condition `t>=-rhi`. Intersect that necessary term
range with the current image of the term. An empty intersection excludes
the cell. Otherwise divide by the nonzero rational coefficient and
propagate its product/square range back to its coordinates:

1. A linear term gives a direct interval intersection.
2. For distinct-coordinate `x*y in T`, if the current interval for `y`
   excludes zero, then `x in T/Y` is necessary. Repeat with the updated
   interval for `x` to contract `y`. If a divisor contains zero, skip
   that division; retain the cell and count the skipped operation.
3. For `x^2 in [L,H]`, intersect with the nonnegative range, enclose the
   square roots, intersect both signed root branches with the current
   interval, then take their hull. This keeps both possible signs and
   boundary roots. The square-root bounds reuse `DyadicContext.sqrt`
   with outward integer rounding. All subsequent interval endpoints
   are exact rationals.

Term isolation may overestimate because the same variable occurs in
other terms. This loses pruning power but does not invalidate (1): each
step uses a necessary condition for the original compatible point.
Sequentially updating factors is sound because every update has already
preserved that point. No division by an interval containing zero occurs.

## 3. Queue and resource semantics

Each variable stores the set of constraints in which it occurs. A bound
change queues every dependent constraint, including the current one if
necessary. A later sample can therefore tighten hardware already used
by an earlier sample, which is then revisited. This is the concrete
feedback path missing from independent per-sample elimination.

By induction, every range rejection is sound, every accepted bound
update preserves (1), and any finite sequence of queue operations
preserves (1). The procedure can stop before a fixed point without
changing that conclusion.

`max_steps` limits constraint visits. `max_rational_bits` stops when a
primitive rational endpoint exceeds a specified numerator/denominator
bit size. These produce `step_limit` or `rational_bit_limit`, preserving
the current sound outer box. The bit cap is an arithmetic-growth guard,
not an operating-system wall-clock guarantee. A partially processed
constraint cannot justify claiming a fixed point or feasibility.
All input validation failures remain errors rather than empty cells.

Exact rational iteration can converge without reaching a finite fixed
point; the step budget therefore matters even on tiny graphs. The method
claims no global complexity bound.

## 4. Constructive disjunction over shared hardware

CID uses a finite closed partition of one declared shared coordinate.
The slices cover the original interval, including their common boundary
points. Apply the entire contractor network to every slice and return
the coordinatewise hull of all outputs not proved empty.

For any `x in S intersection B`, a covering slice contains `x`. That
slice cannot be soundly excluded; (1) keeps `x` in its contracted output,
and the final hull keeps it too. Consequently CID obeys (1). It rejects
the parent cell only when every covering slice is proved empty.

A total visit budget is shared across branches. Exhausting that budget
retains every unprocessed slice unchanged. An unresolved child remains
in the hull. Arithmetic limits and overlapping slice boundaries cannot
be silently discarded. CID contracts any graph coordinate reached by
propagation, not just the sliced coordinate.

This implements the basic sound constructive-disjunction rule described
by Chabert and Jaulin's
[Contractor Programming](https://doi.org/10.1016/j.artint.2009.03.002)
and Neveu, Trombettoni and Araya's
[Adaptive Constructive Interval Disjunction](https://doi.org/10.1007/s10601-015-9180-3).
Adaptive scheduling from the latter is not implemented here. See
`GLOBAL_INVERSION_RESEARCH_2026_09_27.md` for the primary-source audit.

## 5. Concrete controls

Run `python experiments/polynomial_contractor_control_2026_09_27.py`.
The source-hashed report is
`experiments/results/universal_attack_2026_09_27/polynomial_contractor_control.json`.

**Shared contraction.** Keep eighteen distinct shared coordinates and
two sample-local quantities `u,v`. For the shared coordinate `h in [1,3]`
and `u,v in [0,1]`, the two sample constraints

    h+u=2,  h+v=3

contract `h` to `{2}`, `u` to `{0}`, and `v` to `{1}`. The first sample
alone leaves `h in [1,2]`; the second alone leaves `h in [2,3]`. Every
other shared coordinate remains present. These are synthetic rational
constraints, not a claim about a particular glass or observed scan.

**Shared exclusion.** Changing the second equation to `h+v=4` makes the
common-hardware system inconsistent and the network excludes it. Giving
the second sample an independent copy `hcopy` falsely restores apparent
compatibility: `(h,u,hcopy,v)=(1,1,3,1)` is an exact rational witness for
that altered model. The correct network never makes this substitution.

**CID exclusion beyond unsplit propagation.** On `[-1,1]^2`, the equations
`x*y=1` and `x+y=0` leave the unsplit primitive network unresolved.
Two closed slices of the shared `x` coordinate prove the entire cell
empty. This is a genuine dependency gain, not an input-side narrowing.

**CID contraction beyond unsplit propagation.** Replacing `x+y=0` by
`x+y>=0` leaves the same unsplit box unchanged. Four closed `x` slices,
each propagated through both constraints, contract both shared
coordinates to `{1}`. All other slices are soundly excluded.

The controls also verify strict/nonzero branch behavior, zero
coefficients, zero-containing divisors, an impossible zero product,
both signs of a quadratic root, a singleton boundary root, an irrational
root enclosure, and unresolved step/bit budgets. Exhaustive coefficient
choices for 729 scalar quadratics and four relations give 2,916 calls
and preserve 118,098 exactly compatible rational grid points. Further
queue/CID controls use asymmetric, signed and singleton boxes, including
resource-limited branches. These controls supplement the proof above;
finite grid points alone would not prove (1).

The actual two-sample reduced graph is compiled and its complete
coordinate/constraint interface checked with zero contraction visits.
No optical point or record is evaluated. The demonstration has not yet
measured contraction of an observed full18 optical compatible set.

## 6. Remaining work and scope

This first component propagates short polynomial constraints. It does
not yet call the specialized rotor disk checker, a joint affine-fiber
LP contractor, selected-support parameter-cell certificates, or corner
Taylor cuts. The intervals can lose substantial mixed dependence;
CID only recovers the dependence exposed by the chosen finite slices.
Skipped zero-containing divisions are deliberately conservative.

Proved affine substitutions should be applied before ordinary interval
evaluation when possible. For example, a necessary rotor cut
`b0+b1+Gamma>=0` and proved identities `b0=b1=p-2` give the direct shared
cut `2p-4+Gamma>=0`. Keeping only independent intervals for `b0,b1`
alongside those equalities can lose their common dependence on `p`.
The queue shares coordinate identities exactly, but it is not a general
symbolic elimination engine and does not automatically find this cut.

Integration can use the returned shared-coordinate intervals as outer
cells and request more targeted tightening when a short rotor certificate
needs sharper sample constraints. Such callback composition must be
audited before use. Validity for a supplied graph is not a proof of the
graph's full physical equivalence, and a nonempty lifted box is not a
physical witness. Full18 inversion, including the native transmitted
fifteen-degree configurations, remains open.
