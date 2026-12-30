> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PARTIAL_GENERATOR_CATALOG_INDEPENDENT_AUDIT_V14_2026_09_27.md)

# Independent audit of the partial-generator catalog

The reviewed kernel is `partial_generator_catalog_v14_2026_09_27.py`, with
`PARTIAL_GENERATOR_CATALOG_V14_2026_09_27.md` and its author control/report.
No substantive correctness defect was found. This audit reads the proof and
source, then uses distinct generic exact matrices and label catalogs. It
does not import, compile or evaluate an optical model, instantiate an
optical observation, or certify a physical candidate cell.

## Missing-amplitude inference

The frame gate forms the actual rational complex Gram matrix and verifies
`V*V-sigma^2 I >= 0`. Its elimination is correct for Hermitian matrices:
a positive pivot permits an exact Schur complement; a zero diagonal in a
positive semidefinite matrix requires its remaining row and column to be
zero. The implementation refuses a nonzero off-diagonal at such a pivot.
Hermitian symmetry is guaranteed by its internally constructed Gram; the
private PSD routine is not being offered as a verifier of arbitrary
unvalidated matrices.

From the separately supplied representation and norm premises,

`r=V b+e+transport`, `||r||<=R`, `||e||<=E`, `||transport||<=T`,

the conclusion `|b_j| <= (R+E+T)/sigma` is correct. For an omitted fitted
label, `b_j` equals its original coefficient. The three API names ending
in `energy_upper` mean **Euclidean norm bounds**, not squared energies;
the code, docstrings and theorem consistently use this convention.

The returned square root is an upper bound for a nonnegative rational
radicand: exact perfect-square quotients are returned exactly, and other
values are rounded upward on a dyadic grid using integer inequalities.
No lower denominator is approximated in the wrong direction: the frame
gate uses the exact supplied `sigma^2`, and the selective gate uses the
exact squared target correlation.

The frame proof only certifies the supplied rational matrix. A whole
physical cell still requires a regional matrix lower bound, correct full
retained-label representation and a true residual/tail/transport bound.
These obligations remain explicit. A matrix at an isolated point does not
become a regional certificate through this API.

## Selective functional and aliases

For `c_l=w*V_l`, the triangle and Cauchy–Schwarz inequalities give

`|b_j| <= (|w*r|+||w|| E+sum_(l!=j)|c_l|B_l)/|c_j|`.

The code recomputes all complex inner products with conjugation, refuses
zero target correlation and refuses an absent nuisance cap whenever its
correlation is nonzero. Exact zero leakage needs no cap. Nuisance columns
may therefore alias each other without invalidating a selective bound for
a distinct target. If the target itself aliases a nuisance, uncapped
cancellation is correctly unresolved. A merged spectral-line magnitude
cannot substitute for either individual coefficient magnitude.

The nuisance bounds concern residual coefficients after subtracting the
partial fit. They cannot silently be replaced by bounds on original
coefficients alone. The note states this requirement explicitly. The
selective bound does not waive the catalog theorem's separate all-label
separation premise.

## Catalog selection and complete candidate coverage

The selection proof is conditional on an injective correspondence of each
detected catalog entry to a true retained label, full `B_K` separation,
valid detected magnitude/frequency intervals and a bound `Gamma` on every
omitted generator. The kernel does not infer these premises from peaks.

After earlier generators are selected, a remaining nongenerator must use
an unselected generator coordinate; otherwise it is pruned as a bounded
integer combination. That supporting generator is either detected and
unpruned, or omitted with magnitude at most `Gamma`. Thus its magnitude is
bounded by `M=max(Gamma, remaining detected uppers)`, and the frozen gap
rules out selecting a nongenerator with lower magnitude greater than
`(1-gap)M`.

Pruning uses radius `(K+1)epsilon`. A combination of selected frequency
estimates accumulates at most `K epsilon`, and a catalog estimate adds one
more `epsilon`. The strict premise
`separation > 2(K+1)epsilon` protects every different retained label,
including undetected generators and zero-amplitude labels. DC removal is
safe under the same premise. Exact aliases, zero separation and the equality
boundary are retained as unrestricted unresolved branches.

Each unselected generator consequently remains in a detected alternative
or in the weak branch

`d |A_j| <= (400/3) Gamma`.

The code retains this distance correlation and uses the lower distance
prior only for an additional coordinatewise sine cap. `Gamma=0` keeps the
zero-wedge fiber with unrestricted speed and phase. All injections into the
three physical prism slots are retained: sorting selected spectral entries
does not identify the original optical ordering or make prism permutations
a symmetry. If a lattice work cap is reached, the unpruned alternatives
are retained. An omitted detected harmonic can add a redundant candidate;
it cannot remove a true generator.

The union is a compact conditional description, not an implemented optical
cover controller. All physical parameters and native prior constraints
still need to be imposed when that description is instantiated. In
particular the all-label separation premise is genuinely stronger than
separation of visible lines.

## Independent evidence

The new control uses a non-Fourier rectangular complex matrix and checks
all principal minors of proposed shifted Gram matrices independently with
exact SymPy algebra. It tests a legitimate zero pivot and an indefinite
zero-pivot case. A distinct complex functional isolates its target while
two nuisance columns alias; another functional demonstrates the refusal
and capped bounds when targeting the alias pair.

A degree-three abstract label system has63 labels and exact sampled
separation1. All eight generator-presence patterns, four independent
harmonic-omission patterns and two resource budgets give64 candidate-cover
checks. Frequency errors are nonzero. The test verifies preservation of
every generator and physical-slot ambiguity. Additional cases cover exact
frequency lifts, strict amplitude equality, zero missing caps, malformed
inputs, changed actual contexts, forged certificates and outward radicals.

All interfaces retain `source_binding_verified=False` and
`actual_optical_recovery_proved=False`. The independent report binds the
reviewed module, note, author script/report and this audit's source files.
