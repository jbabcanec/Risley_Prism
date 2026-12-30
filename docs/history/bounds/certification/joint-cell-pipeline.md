> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/JOINT_CELL_PIPELINE_2026_09_27.md)

# Bounded joint-cell propagation with local rotor feedback

Date: 2026-09-27. Implementation: `risley_lattice/joint_cell_2026_09_27.py`.
Control: `experiments/joint_cell_control_2026_09_27.py`.
Source-bound report: `experiments/results/universal_attack_2026_09_27/joint_cell_control.json`.

## Result and scope

`JointCellContractor` now connects the existing exact polynomial contractor,
reduced-graph rotor ports, continuous-speed rotor exclusion, checked rotor RHS
cuts, and optional verified LP contraction. It can apply closed constructive
disjunction (CID) to one shared physical coordinate. Every supplied constraint
and all eighteen physical coordinates remain in every child network. A
nonempty output is always **unresolved**; only proof-backed removal of every
covering child returns exclusion.

The active control constructs a **nonoptical rotor-only algebraic interface**
directly. It has the eighteen transformed physical coordinates, native binary
glass bounds, rational angular outer bounds, third-rotor identities, and three
explicitly synthetic affine sample equations. It has no ray-transfer,
sample-output, or observation constraints. No optical record, physical state,
or forward model is evaluated. Consequently these results establish a reusable
integration component, not a full eighteen-parameter inverse solution or a
claim about recovery at any wedge angle.

## Interface and retained model

The constructor takes a reduced graph, optional extra polynomial constraints,
physical-order rotor indices, and selected row supports. The network contains
the complete supplied equality and inequality lists plus those extras. Rotor
indices select necessary constraints; they do not permute the physical prisms.
The first eighteen graph coordinates stay shared across every sample.

Each propagation call rebuilds the network from all base constraints and only
the local cuts valid for that child. Optional `VerifiedLPContractor` is created
from this same network; its normalized LP is rebuilt using the current box.
The LP adapter eliminates singleton variables exactly and reconstructs all
original coordinates afterward. Floating-point optimization only proposes
certificates; the adapter checks them against the actual current LP using
exact rational arithmetic before accepting bounds or exclusion.

The default cut maker uses the independently checked rotor-cell norm bound and
the existing source-cell validator. An optional cut maker and checker must be
provided together. This is an explicit **trusted proof-extension boundary**:
the checker must prove the necessary RHS lower bound against the actual rows,
radius, speed interval, and nonnegative multipliers it receives. The driver
constructs the resulting graph polynomial itself. A proposed polynomial is
never trusted. The controls use the independently checked rational Bernstein
backend for this extension.

Native float endpoints are interpreted as exact stored binary rationals, not
as outward enclosures of arbitrary intended decimal values. The reduced-port
adapter verifies the actual native glass prior descriptors. Its rational
angular caps and strict-guard relaxations remain outer relaxations. Supplying
a correct source graph and externally justified narrower initial bounds is a
caller obligation; this driver does not establish a new equivalence theorem
for the entire optical graph.

## Preservation argument

Fix any point satisfying every supplied graph constraint and lying in the
input box. Exact polynomial term isolation preserves that point. The same is
true of every verified LP bound. Each rotor port follows from the validated
rotor identities and outer bounds on the current box, so a verified whole-cell
rotor exclusion cannot remove a compatible point.

For a wedge interval containing zero, the two closed children impose
`a <= 0` and `a >= 0`; together they cover the parent, and zero belongs to both.
On a sign child, each accepted rotor RHS cut is necessary throughout that
entire source child. Subsequent contraction only takes subsets, so the cut
remains valid until that child is finished. **Every local cut is discarded
before the sibling hull is formed.** The next sibling, rotor, round, or CID
child rebuilds its own network. A sign-local cut therefore cannot cross to the
opposite sign through a hull.

Closed CID slices cover the entire chosen coordinate interval, including
shared endpoints. Every unresolved or resource-limited child is retained.
Taking a coordinatewise hull of surviving children preserves their union.
These facts give preservation by induction through every bounded driver step.
Exclusion is valid only when no covering child survives. Nonempty hulls do not
prove feasibility, physical transmission, uniqueness, or existence.

A fingerprint covers variable names, physical names, time step, sample count,
bounds, prior descriptors, and all supplied polynomial constraints. A changed
source graph before or during processing causes the driver to discard its
results and return the original box unresolved. This protects against stale
captured networks; it is not a concurrency protocol for arbitrary external
mutation of other implementation objects.

## Resource limits and scheduling

Constraint visits, rotor calls, cut calls, and LP proposals are global budgets
across amplitude signs and CID children. `max_rounds` is per CID child, so the
total number of outer rounds is at most the number of children times that cap.
Additional caps limit rows, endpoint bit sizes, cuts, and slice allocation.
These are finite-work controls, not operating-system wall-clock guarantees for
arbitrary rational arithmetic or user-provided proof hooks.

Original constraints receive a rotating initial priority across polynomial
passes; local cuts precede them. The priority advances by the number of
original constraints reached in the initial queue. An unchanged box does not
stop the process after a truncated polynomial pass while visit budget remains.
The regression with 130 inert equalities followed by `n1 >= 3/2`, per-pass cap
128, total cap 256, and two rounds reaches the late constraint and narrows the
shared glass coordinate to `3/2`.

The report exposes original constraint indices visited. This is an aggregate
diagnostic, not a claim that every constraint was visited on every leaf. The
driver does not maintain a persistent queue across child boxes. Very small
caps can be consumed by local cuts, and finite rounds can leave constraints
unvisited. Such outputs remain unresolved; neither `preserving_hull` nor
unchanged bounds are labeled a full-model fixed point or a completeness
certificate. LP proposal limits likewise do not imply every target has been
optimized.

## Shared-hardware control

Write the synthetic shared coordinates at indices 16 and 17 as `x` and `v`.
Their names in the physical interface are `source_x` and `source_y`, but here
they serve only as symbolic coefficients. Three synthetic equations are

```
U0 = v + x - 1
U1 = v
U2 = v + x - 1.
```

The complete third-rotor polynomial recurrence remains enforced, with
`h3 in [-1/100,1/100]` and tan-wedge radius at most `1/3`. The sample equations
give the exact cancellation

```
U0 - 2 U1 + U2 = 2(x - 1).
```

Two necessary rotor cuts bound this second difference from both sides across
the entire speed interval. The Bernstein backend preserves the cancellation
in the continuous rotor normals. For the radius and interval above, the ideal
bound implies `|x-1| <= (2/3)/10001`. Verified LP transfers these necessary
cuts through the shared affine equations. The implemented LP endpoints can be
slightly wider because its verified rational dual proposals include residual
correction; the exact rational report is authoritative.

The three LP variants each use 384 polynomial visits and 9 LP proposals.
The interval-only reference uses one 128-visit pass with LP disabled:

* Interval-only propagation retains approximately `[1/3, 5/3]` for `x`.
* LP and sign branching without rotor cuts retain approximately
  `[0.9976477400021907, 1.0023522599978094]`.
* The default derivative norm cuts do not improve that LP interval here.
* Bernstein rotor cuts plus verified LP retain approximately
  `[0.9999333399993331, 1.0000666600006678]`.

The last interval is over **35.28 times narrower** than the same-budget uncut
LP interval. Both amplitude signs are retained and processed; four accepted
cuts are discarded in two child-local sets before the hull. All eighteen
physical coordinates remain present, including native glass intervals and
the other unused hardware coordinates.

This gain depends on shared hardware across samples. If the three equations
may use independent `x_k,v_k`, the cancellation above disappears. For example,
the identically zero rotor permits the three separate assignments
`(x0,v0)=(4/3,-1/3)`, `v1=0`, and `(x2,v2)=(2/3,1/3)` within the declared
individual bounds. It does not permit those different values to be silently
substituted for one shared `x,v`. The implementation uses a single coordinate
for each throughout; it does not combine independently adjustable per-sample
hardware intervals as though they described one device.

The control also tests the entire synthetic cell `x in [0.99,0.9999]`:
the same-budget uncut LP leaves it unresolved, whereas the joint Bernstein
cuts and verified LP exclude both covering amplitude signs. This is an exact
algebraic exclusion of a synthetic cell, not an optical recovery result.

## Validation

The source-bound control reports 37 passing checks. Besides the combined
contraction and exclusion, it covers continuous-speed exclusion of both signs,
one-call retention of an unfinished sign, zero-wedge preservation, closed CID
coverage under zero and exhausted budgets, slice-cap fallback, all-coordinate
retention, and the late-constraint scheduling regression.

Independent integration review is recorded in
`paper/JOINT_CELL_INDEPENDENT_AUDIT_2026_09_27.md` and
`experiments/joint_cell_independent_audit_2026_09_27.py` (67 checks after the
scheduling fix). A separate review checks global LP budgeting, original extra
constraints, and graph mutation during proposal generation. The component
audits remain separate from any claim about full-prior inversion sharpness.
