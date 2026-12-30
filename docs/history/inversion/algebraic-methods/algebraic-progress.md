> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_PROGRESS.md)

# Full-18 deterministic inversion: implementation results

Subsequent full-prior tests and the new global optical theorem are recorded in
[DETERMINISTIC_GLOBAL_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/DETERMINISTIC_GLOBAL_PROGRESS.md). This note
preserves the earlier implementation and regional checks.

September 16, 2026. The latest user instruction authorized bounded numerical
checks alongside mathematical development. The stopped population campaign was
not restarted. No new inverse recovery is claimed in this note.

## What we have gained

The exact polynomial formulation is now executable. A verified exclusion
primitive can reject an entire specified region while retaining all four
geometry/source coordinates over their complete prior. The equation graph has
an explicit sparse decomposition whose largest block does not grow when time
samples are added. Nine local algebraic lemmas have been checked in Lean.

Together these provide concrete ingredients for a deterministic global inverse.
They do not yet give a practical complete solver or classify additional archived
failures.

## 1. An executable polynomial graph

[algebraic_graph.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/algebraic_graph.py) constructs exact
rational-coefficient equations without any true parameters or observations.
All eighteen physical coordinates remain unknown. Intermediate ray variables
and rotation variables are auxiliaries, not extra calibrated inputs.

The optional quadratic rotation construction has `44+132*m` total variables
at m samples. At 40 samples it has 18 physical variables, 5,306 auxiliaries,
6,386 equalities and 1,687 branch inequalities. Every equality and branch
polynomial has degree at most two. Quadratic equalities remain nonconvex.

Five fixed systems were checked at 40 samples each: an ordinary system, zero
first wedge, equal signed speeds, opposite signed speeds, and the saved weak
case 723421 endpoint. Numerical witnesses had maximum scaled equation residual
3.22e-16. The quadratic graph's outputs differed from the existing interval
model's midpoint by at most 8.53e-14 position units. Both encodings passed;
zero-wedge hidden speed/phase changes preserved the output, and a negative
square root was rejected by its branch guard.

These are floating-point implementation checks, not exact-root certificates.
Exact rational observations also produce exact linear observation inequalities.
Algebraic prior endpoints are symbolic descriptors; root isolation is not yet
implemented. The graph uses exact decimal glass bounds [13/10,9/5], which differ
from the literal binary64 endpoints in `model.LO/HI`.

The graph's times are exactly k/20. The tested `np.arange` timestamps differ by
up to 1/5629499534213120 seconds. Canonical floating-model discrepancies are
recorded separately, reaching approximately 2.27e-9 on the weak fixture. Neither
a timing allowance nor a universal simulator-discrepancy allowance was proved.

Evidence: [graph check](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/graph_check.json).

## 2. Verified exclusion of a region

[affine_exclusion.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/affine_exclusion.py) uses exact affinity
in workpiece distance, gap and the two beam-position offsets. Their entire
four-coordinate prior remains free in each linear relaxation. Interval
evaluation encloses the coefficients over a box in the other coordinates.
No coordinate of the full eighteen-vector is assumed known.

For the enclosing constraints Gz<=h, |z|<=1, a proposed nonnegative multiplier
vector lambda gives the directly checkable implication

`lambda^T h + ||G^T lambda||_1 < 0  =>  the entire region is infeasible.`

The LP proposes multipliers; final verification uses exact rational arithmetic
over the saved coefficients. A separate signed projection gives a rigorous
lower bound on residual throughout the region. Coefficient enclosures still
inherit the existing `ivx` A-fp/A-libm assumptions and the affine model identity.
A failed physical enclosure is a refusal, never an exclusion certificate.

Four deliberately shifted strong-speed regions were excluded at eta=1e-8.
All four known-feasible controls were retained. The zero-wedge invisible-speed
alternative was also retained. Enlarged-noise, negative-multiplier and
elementary-function-domain controls passed. An independent standard-library
Fraction replay checked all four stored dual signs and residual bounds.

The first nonlinear boxes were tiny: radii approximately 1e-10 times prior
widths. The four affine coordinates remained free over their full prior.
These truth-assisted synthetic fixtures test the primitive, not blind recovery,
broad prior pruning, or actual archived observations. Each uses 96 samples over
4.8 seconds; the latest initial validation pass took 1.84 seconds.

Evidence: [proof records](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/affine_exclusion.json).

### Fixed check of wider regions

A predeclared follow-up tested three shifted fixtures at nonlinear radius
fractions 1e-8, 1e-6, 1e-4, 1e-3 and 1e-2 of each coordinate's prior width:
15 regions, with a 120-second total numerical budget and 3-second LP limits.
There were **11 verified exclusions and four interval physical-margin refusals**.
No runtime errors remained in the completed check. The widest excluded radii
were 1e-4 for case 29640 and 1e-3 for cases 367816 and 723421. A truth-centered
feasible control at radius fraction 1e-4 was correctly retained.

For scale, a radius fraction of 1e-3 allows each speed to vary by +/-0.007,
each wedge/phase by +/-0.036 degrees, each glass index by +/-0.0005, and each
beam angle by +/-0.05 degrees, simultaneously. Workpiece distance, gap and
both source positions still range over their complete priors. These regions
are substantially wider than the initial controls, but do not cover the full
nonlinear prior or prove that the global search will be affordable.

Total charged experiment time was 3.84 seconds, including a conservative
two-second charge for an invocation interrupted by a Dropbox checkpoint lock.
Completed results were preserved before continuing the fixed list. A physical
refusal is inconclusive; it is not proof that every system in that box is invalid.

Evidence: width checks and certificates (outside the public snapshot).

## 3. Sparse structure with a precise size bound

[ALGEBRAIC_SPARSITY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_SPARSITY.md) gives an explicit tree of
overlapping variable groups, proves that every constraint fits in a group and
that groups sharing a variable stay connected, and derives auxiliary bounds
on a declared regular domain. It also explains the restrictions introduced by
positive optical margins; they cannot be imposed silently on the whole prior.

For the implemented quadratic graph, the largest group contains 64 variables,
independent of sample count. The corresponding first-order moment matrix has
dimension 65. The implemented cubic graph requires order two, with maximum
dimension 1,431. Three-sample symbolic checks verified every equation/guard
support and every variable's connectedness for both constructions.

At 1,600 samples there would be 19,200 optical blocks. Storing one padded packed
65-by-65 matrix per block would use about 329 MB. This is arithmetic on block
sizes, not measured solver RAM or a runtime forecast. Overlap constraints,
localizing matrices and solver workspaces add cost. Higher relaxation orders
grow sharply, and first-order tightness has not been demonstrated.

## 4. Checked local algebra

[AlgebraicLift.lean](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/formal/Risley/AlgebraicLift.lean) contains nine checked
lemmas: positive half-angle denominator; rotation, initial-normal and rotor
norm identities; Snell norm factorization and unit-direction preservation;
intersection reconstruction and guarded uniqueness; tangent-difference norm.
`lake env lean Risley/AlgebraicLift.lean` returned zero with no diagnostics in
the external pinned build. Both source copies are identical. The whole graph's
equivalence to the forward model is not yet a Lean theorem.

Separately, a small independent sparse-polynomial checker using only exact
rational arithmetic verified six identities and four negative controls.

Evidence: [Lean check](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/lean_check.json),
[exact identities](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/exact_identities.json).

## Next decision that matters

Implement and test the first sparse quadratic relaxation on a small fixed
full-18 instance. Its output must be a verified exclusion, verified coordinate
bound, certified compatible system, or explicitly inconclusive result.
Floating-point SDP status alone cannot establish any of those guarantees.

The important question is whether low-order bounds become informative over a
substantial part of the declared prior. If they remain loose, identify the
missing valid inequalities or required higher moments before scaling sample
count. Preserve exact zero-wedge ambiguity and all allowed prism orders and
speed collisions. Nothing here supplies a universal fast-recovery theorem.
