> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROFILED_COVER_2026_09_27.md)

# Exact resumable coverage for generic affine expression cells

This is a coverage and scheduling layer, not a new optical inverse theorem.
`risley_lattice/profiled_cover_2026_09_27.py` uses the frozen v5 exact
expression/affine-profile gates and optionally the v6 correlated cofactor gate.
Its controls evaluate only explicitly abstract expressions. No optical DAG,
observation record, physical state or inverse candidate is evaluated.

## 1. Prior work and the new scope

`ATTACK_GLOBAL_EXCLUSION_2026_09_17.md`, section 5, already proves conditional
fair fourteen-dimensional positive-gap coverage, gives conservative finite
dyadic counts, and separates physical-domain classification from residual
exclusion. `ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md` already improves
the regularity on bounded-data compatible classes. The current
`PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md` states the extension-profile
version; `CENTER_PROFILE_ACCURACY_BRIDGE_2026_09_27.md` explains why a rational
coefficient problem must be frozen while exact LP budgets increase.

There are existing executable controllers. `t5_monotone_search.py` has a
floating optical stack search with numerical LP status and sensitivity splits;
it is not the exact resumable certificate implemented here. The
`wedge_release_bounds_affine_cover_control.py` experiment already verifies
an exact closed binary partition and resumes a specialized six-dimensional
gain cover with source hashes. `observable_distance_components.py` has a
bounded exact two-dimensional interval splitter. The new contribution is a
generic source/data/settings-bound event replay, FIFO service, resource
escalation and frozen LP state, composed with the current verified gates.
Neither subdivision nor conditional finite-gap completion is claimed as new.

## 2. Mathematical object and certificate invariant

Let Q be a finite closed rational input box, with singleton coordinates
allowed, and Z any finite closed four-coordinate rational affine box. A fixed
generic DAG supplies named coefficients beta_i(q), A_ij(q), on its defined
domain. Targets y_i, nonnegative allowances eta_i and threshold t>=0 are
caller-owned exact data. Define

    f(q,z) = max_i ( |beta_i(q)+A_i(q)z-y_i| - eta_i )_+,
    V(q) = min_{z in Z} f(q,z).

The program never substitutes an upper formula witness for physical
existence. It seeks only exclusions V(q)>t. Native optical interpretation
requires a separate source-agreement proof and the appropriate data-domain
premise; arbitrary undefined or extra extension points cannot be declared
physically impossible from this generic interface.

Every saved state has a finite binary tree rooted at Q. An internal node
records a coordinate, its exact rational midpoint and both closed children.
Leaves are either pending or independently certified excluded. Therefore

    Q = union(pending leaves) union(excluded leaves),

with shared split faces retained in both adjacent children. Every compatible
defined (q,z) belongs to a pending leaf. The invariant is accounting of the
whole initial box, even when many leaves are unresolved. The field
`coverage_complete=True` means this accounting invariant; only
`all_cells_excluded=True` means the pending cover is empty.

No width tolerance converts a leaf into an exclusion. Equality at the noise
threshold survives because every excluding test is strict. Coordinates with
zero initial width remain present and are never divided by their width.

An LP leaf stores one verified whole-cell expression enclosure and the actual
four-column interval problem extracted in the caller's row order. Exact
primal/dual replay gives l <= V(q) <= u for every defined q in the leaf,
with a common affine witness for the upper bound. Only l>t removes it.
The coefficient uncertainty is already in this LP; there is no second
coefficient-radius or spatial-modulus subtraction. The optional v6 gate
removes a cell only after its whole-cell correlated expression has a strict
validated surplus; its rational point support proposal alone never removes it.

## 3. Deterministic state machine

Pending paths are serviced FIFO. Each finite quantum handles exactly one
phase on the head path and appends any unresolved continuation at the tail.
Optional cofactor work is one bounded attempt per leaf, followed on failure
by the mandatory direct interval/LP path.

Arithmetic resource refusals (`node_limit`, `operation_limit`,
`rational_bit_limit`) retry the SAME cell with higher precision/caps.
Validated square-root/reciprocal domain refusals cause a split when a
positive-width coordinate exists; a singleton retries at higher precision.
Caught external exceptions or malformed proposals retain the cell and retry
the affected mandatory phase; a cofactor exception proceeds to the direct
phase. Persistent faults may prevent completion but cannot certify exclusion.

Once arithmetic succeeds, its coefficient problem B is frozen. Every LP
retry uses exactly this B; no new enclosure or midpoint is substituted.
Write

    D(B) = max_i [ diam(beta_i) + sum_j M_j diam(A_ij) ],
    M_j = max(|Z_j.lower|,|Z_j.upper|).

For depth d and precision round r, epsilon=2^(-d-r)>0. An LP attempt either
excludes, or is permitted to refine the cell once its ACTUAL verified gap
g=u-l satisfies g<=D(B)+epsilon. Otherwise it requeues the identical B with
larger LP caps. This test does not claim the relaxation was solved exactly.
It avoids waiting forever for g<=epsilon when the independent coefficient
family itself has nonzero optimistic/robust gap. At exact completion that
gap is at most D(B), by the earlier coefficient-policy theorem, so this
positive-tolerance gate eventually opens on every fixed finite rational B.

Refinement bisects a coordinate maximizing current width / initial width;
ties use the original DAG input order. Both children are constructed before
the parent becomes a split. Children inherit the learned precision round.
For a singleton, refinement instead increases its precision round, clears B,
and begins arithmetic again. Thus precision can increase without depth.

At arithmetic level L=d+r, bits=base_bits+increment*L; increment is positive.
Every other arithmetic cap grows as (base+1)*2^L-1. All LP caps, including
row and sign-branch caps, use that same formula with the independently
increasing LP retry level. A user base cap of zero therefore cannot freeze
the budget forever. Optional cofactor caps remain fixed because that route
is not needed for completeness.

## 4. Coverage, fairness and conditional termination are separate

**Coverage is unconditional on success.** Each verified transition preserves
the binary partition and only strict mathematical exclusion removes a leaf.
Unprocessed, refused, failed and unresolved cells remain accounted for. A
finite call budget may stop with either child or any LP retry still pending.

**FIFO service fairness.** A queued task has finitely many predecessors;
later tasks append behind it. Continued execution therefore eventually
services each queued task. This does not give a useful wall-clock bound.

**Geometric fairness.** Along an infinite chain of splits, normalized longest
side bisection sends every initially positive width to zero. A coordinate
with positive limiting normalized width would eventually dominate every
coordinate already made smaller, and so would have to be bisected again.
Singleton axes remain intact. Precision level grows along that chain.

**Resource fairness.** On one frozen B, repeated scheduled LP calls grow all
required caps without changing the problem. The exact finite LP has a finite
Bland-simplex completion budget, so eventually g<=D(B)+epsilon unless an
earlier strict exclusion succeeds. This invokes actual successful proposals;
permanent external failures or a permanently imposed finite caller budget
do not satisfy the premise. Arithmetic has analogous eventual success only
when its domain and interval enclosure hypotheses are satisfied.

**Positive-gap completion theorem.** Assume the chosen DAG is defined and
continuous on compact Q; along shrinking boxes and increasing precision its
interval arithmetic eventually succeeds and its coefficient widths tend to
zero. In particular, zero square-root operands must have an interval-safe
construction (such as an explicit square or max with zero), denominators
must have an eventual nonzero enclosure, and unused retained source nodes
must also satisfy their domains. Assume exact resources are allowed to grow,
calls eventually succeed, and

    inf_{q in Q} V(q) >= t + gamma,  gamma>0.

Then continued execution eventually empties the pending cover. Indeed any
infinite split branch has D(B)->0 and epsilon->0. At each nonexcluding
refinement, u>=V(q)>=t+gamma whereas l<=t would imply g>=gamma, contradicting
g<=D+epsilon for sufficiently small cells. A stationary singleton likewise
raises precision until D+epsilon<gamma and then excludes. A task cannot
remain forever in a fixed LP retry under the resource premise. Arithmetic
is eventually safe locally by hypothesis. The finitely branching tree
therefore cannot be infinite (Koenig's lemma), and FIFO eventually finishes
the finitely many required quanta.

This theorem is for the CHOSEN EXTENSION profile over the whole starting box.
Physical infeasibility alone need not imply its gap: unphysical extension
fits or closure ghosts can persist. No observed record supplies gamma here.
Undefined reciprocal boundaries, cancellation-obscured zero roots, feasible
points, equality cases and insufficient resources may remain unresolved
forever. The driver does not classify physical domains or certify uniqueness.

## 5. Replay, checkpoints and limits

Public APIs are `start_cover`, `advance_cover`, `verify_cover`,
`encode_checkpoint`, and `decode_checkpoint`. The first six arguments are
the actual DAG, starting input box, ordered coefficient-output rows, targets,
allowances, and full affine box. Advance/verify take the saved state seventh.
Every call also supplies the same threshold, normalized settings and optional
`source_tag`. A source adapter can use a declaration fingerprint as the tag.
`start_cover` normalizes these declarations without evaluating the DAG.

Replay reconstructs the FIFO tree from its event log, freshly verifies
actual-cell arithmetic and cofactor proofs, and replays actual-row LP
primal/dual witnesses. It compares the entire saved tree/frontier against
the reconstruction. Source, root bounds, data, row order, affine bounds,
threshold, settings and declaration tag cannot silently change on resume.
The exact JSON codec preserves Fractions, tuples/lists and immutable compiled
DAGs; decoding alone establishes no validity. Duplicate keys and malformed
encodings are rejected. A decoded checkpoint must still be verified.

LP replay proves mathematical witnesses, not historical execution telemetry:
the frozen LP backend does not bind its diagnostic pivot counters to the
proposal caps. The ordinary driver calls use the scheduled caps, but a
valid externally supplied stronger LP witness remains a valid proof. Failure
messages are diagnostic only; a claimed failure can retain/refine, never
exclude. Resource fairness describes the actual successful scheduled run,
not an adversarial sequence of fabricated failure events.

`max_steps` counts new service quanta, not prior event replay, wall-clock time,
allocation, temporary integer size or parsing cost. The supplied state is not
mutated, so an interrupted call cannot destroy the caller's saved cover.
No total practical runtime or full optical recovery claim follows.

## 6. Abstract controls

`experiments/profiled_cover_control_2026_09_27.py` independently checks exact
split unions, strict boundary survival, all fourteen coordinate slots and
four native affine priors, singleton precision, zero-cap recovery, frozen LP
retry, FIFO service near an undefined boundary, context/proof corruption,
exception retention, exact checkpoint resumption, a nonlinear shared-atom
cofactor acceleration, and mandatory fallback after a bounded cofactor failure.
The report binds this note and the actual module dependencies. All evaluated
expressions are abstract; no optical source numerical wrapper is exercised.
