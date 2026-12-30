> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_SUPPORT_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of exact cofactor support extraction

Date: 2026-09-27. Reviewed
`risley_lattice/cofactor_support_2026_09_27.py` and
`paper/COFACTOR_SUPPORT_2026_09_27.md`, including the optional
`prefer_optical_padding` heuristic. The exact simplex and polynomial
compiler are preexisting audited dependencies; this review checks their
support-extraction interface rather than repeating their full audits.

Outcome: no remaining correctness defect found. The independent control
passes 61 checks and additionally verifies 32 exact normalized-kernel
directions generated during compression. All executed rows, coefficients
and DAGs are abstract algebraic objects. No optical graph, observation,
physical state, optical expression or forward value is evaluated.

## Supplied weights and native box support

For bands `|A_i z-b_i|<=e_i` and the four-coordinate box Z, let
`h=A^T lambda` and append the identity prior rows. The augmented weight
vector `(lambda,-h)` is exactly in the left kernel. Its separation profit
is

```
G=lambda^T b-sum_i e_i |lambda_i|-max_(z in Z) h^T z.
```

This is precisely the code's weighted band-center sum minus weighted radii:
for a prior coordinate with center c_j and radius r_j, its contribution is
`-h_j*c_j-|h_j|*r_j`. Strict positivity contradicts compatibility. The four
identity rows remain present even when a coordinate interval is a singleton;
its radius is then zero, with no division by width. Optical rank loss,
zero rows, collisions of abstract rows and zero coefficients are retained.

The caller must incorporate any excess-profile threshold in the optical
radii before calling this module. The appended native radii are exactly
half-widths and receive no such addition. A final replay checks the actual
supplied effective radii. No deterministic measurement provenance is inferred
from those rational numbers.

## Compression proof and independently checked invariants

Write the nonzero initial weights as `sigma_i*x_i`, with x_i>0. Compression
uses the matrix with columns `(sigma_i*B_i,1)`. Every nonzero null direction
v preserves both the left-kernel equation and total mass `sum x_i`. The
normalization row gives `sum v_i=0`, so v has both positive and negative
entries. The nonnegative segment `x+t*v` has two finite endpoints; choosing
the endpoint according to the sign of the profit slope cannot decrease the
profit. At least one coordinate becomes exactly zero and is removed.

Termination without a null direction means these normalized columns are
independent. They number at most five. The original signed rows still have
the positive null vector x, and adding the normalization row raises rank by
one, so their rank is exactly support size minus one. They form a circuit;
there is no unstated generic-rank hypothesis.

The independent control instruments the null-direction return without
changing it, and verifies every returned direction against the ACTUAL
normalized matrix using separate exact scalar products. Four deterministic
dense rational cases have different row counts, mixed signs, nonzero box
support and unequal radii. Their initial positive margins are prescribed
algebraically. The control independently checks final kernel membership,
sign compatibility, preserved total mass, nondecreasing profit and circuit
rank through nonzero exact minors. Thus this is more than replaying the
author's reported rank or recomputing its final hash.

## Rank padding and determinant certificate

A circuit of size c has rank c-1. Greedily adding a row that raises rank
preserves the zero-padded circuit vector in the enlarged left kernel. The
four native identity rows span all columns and guarantee completion to rank
four after exactly 5-c additions. Trying unused observation rows first is
a sound optional heuristic: every accepted row still raises rank, and the
identity fallback retains the guarantee.

The resulting five-row matrix has a one-dimensional left kernel. Its
cofactor vector is therefore proportional to the old circuit padded with
zeros. The final orientation may change, but `abs(C)-E` remains positive.
The code sorts the support and THEN reconstructs all cofactors, which avoids
an ordering-sign error. Added padding rows have zero cofactors and are not
discarded from the support.

The audit independently computes determinants using the permutation formula,
checks the complete `(v,C,E)` against actual rows and identity priors, and
requires strict positive violation. Selected rank-zero rows and a zero
violation margin both remain unresolved. The final certificate verifier
reconstructs from caller-owned bands and bounds; it need not trust the
compression history. Changed material selected-row centers, effective radii,
prior bounds, cofactors, margin and scope flags are rejected.

## Exact LP dual to separating weights

For fixed coefficients the positive-excess minimax LP uses signed rows

```
A_i z-rho <= b_i+e_i,
-A_i z-rho <= -b_i+e_i,
z in Z,   0<=rho<=cap.
```

All coefficient radii are zero. The sign argument passed to the interval
row constructor consequently has no effect, and the supplied Z is the full
box, including negative source coordinates. No hidden positive-orthant
restriction is introduced.

For nonnegative signed-row multipliers mu^+,mu^-, set
`lambda=mu^- - mu^+`. Independently expanding the residual-corrected dual
gives the raw lower bound

```
lambda^T b-sum_i e_i(mu_i^++mu_i^-)
-max_Z (A^T lambda)^T z
+cap*min(0,1-sum_i(mu_i^++mu_i^-)).
```

The last term is nonpositive, and `|lambda_i|<=mu_i^++mu_i^-`. Thus G is
at least this raw lower. If the reported verified lower is strictly positive,
it equals the raw lower after the backend's nonnegative clamp, so G is also
positive. The code checks that inequality before accepting compression.
This argument does not require optimization completion: a valid partial
dual suffices. A zero or unfinished lower supplies no separator.

An independent fixture uses all four free native coordinates. In normalized
coordinates x_j centered on Z, its residuals are x_j and
`x_0+2*x_1+3*x_2+4*x_3-1`, with allowances
`(1/100,2/100,3/100,4/100,1/20)`. The exact minimax excess is `13/220`,
obtained by balancing the signed constraints; the balancing point lies
strictly inside the native box. The LP's lower and upper equal that value.
The control independently reconstructs every primal band inequality, the
box-corrected dual formula above, and the resulting augmented profit G.

Zero/limited-pivot solves retain valid brackets. A deliberately forged
optimizer return with claimed positive lower and optimal status but zero
actual multipliers is rejected as a source of separation: fresh dual replay
returns lower zero. A foreign infeasible primal is rejected against the
actual rebuilt rows and box. Optimizer metadata therefore cannot replace
the exact witness checks.

## Proposal versus regional proof

A support found at rational coefficients is only a proposal for a nonlinear
cell. Its certificate flags state that whole-cell source replay is required.
The independent audit connects this proposal to the generic correlated
compiler on the earlier September 17 five-row family. At q=0 the optional
observation-first padding selects the five observation rows. A SEPARATE
whole-interval compilation and outward evaluation on q in [-1,1] then proves
surplus at least 1/4. The interval statement comes from that second proof,
not from the point separator or its chosen support. This is a generic
algebraic example, not an optical region or recovery result.

Elimination, pivot and rational-size limits remain explicit. Failed
compression returns no final support; unsupported weights return unresolved.
Rational-size checks bound retained results, not temporary elimination
arithmetic or parsing memory. No universal runtime or boundary-decision
claim follows from finite exact compression.

The independent control is
`experiments/cofactor_support_independent_audit_2026_09_27.py`; its
source-hashed report is
`experiments/results/universal_attack_2026_09_27/cofactor_support_independent_audit.json`.
It binds the reviewed source/note, the frozen LP backend, correlated compiler,
this audit and its control. Optical construction, numerical evaluation and
contractor entry points are patched to raise throughout execution.
