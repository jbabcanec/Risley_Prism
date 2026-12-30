> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_SUPPORT_2026_09_27.md)

# Exact support extraction for affine cofactor certificates

Date: 2026-09-27. Implementation:
`risley_lattice/cofactor_support_2026_09_27.py`.
Only abstract rational affine bands are instantiated. No optical coefficient
matrix, observation, physical point, forward value or optical expression is
evaluated. This module proposes a small support for a later source-bound
whole-cell cofactor expression; a rational-point violation does not certify
an optical neighborhood.

## 1. Prior result and present contribution

`REGULAR_COUPLED_EXCLUSION_2026_09_17.md` already proves that augmenting the
four-column observation matrix with four native identity rows makes its
five-row cofactor inequalities complete, including all lower-rank optical
strata. Its proof uses Rockafellar's classical elementary-vector results,
*The elementary vectors of a subspace of R^n* (1969), Theorems 1 and 3,
[author text](https://sites.math.washington.edu/~rtr/papers/rtr020-ElemVectors.pdf).
Neither that completeness result nor conformal circuit decomposition is new.

The present contribution is executable exact support extraction from one
supplied separating vector, optionally proposed by the existing rational
minimax LP. It avoids enumerating all binomial(m+4,5) row subsets. Its final
certificate is independently reconstructed from the actual supplied bands;
the compression history need not be trusted. Source-dependent cofactor
compilation and regional sign verification remain separate obligations.

## 2. Exact inputs and identity augmentation

Input optical bands are `|A_i z-b_i|<=e_i`, with a nonempty rational m-by-4
matrix A, rational centers b, radii e_i>=0, and a finite rational box
`Z=product_j[l_j,u_j]`. The native box is unchanged:

```
Z=[50,200] x [2,15] x [-5,5] x [-5,5].
```

Append rows `B_(m+j)=unit_j`, centers `c_j=(l_j+u_j)/2`, and radii
`r_j=(u_j-l_j)/2`. Write the augmented matrix, centers and radii as B,d,a.
Its rank is exactly four, even with zero optical rows or singleton native
coordinates. The prior radii are never given an optical-noise allowance.
If an excess-profile threshold t is used, the caller's optical e_i must be
its allowance_i+t; no t is added to the identity-prior rows.

Given any rational optical weights lambda, set

```
h=A^T lambda,
w=(lambda,-h),
G=sum_i [w_i*d_i-a_i*|w_i|].                         (1)
```

Then B^T w=0 exactly. If G>0, multiplying compatible augmented bands by w
would imply G<=0, a contradiction. This is equivalently the full-box
support bound

```
G=lambda^T b - sum_i e_i |lambda_i| - max_(z in Z) h^T z.
```

Nonseparating weights return unresolved. They do not establish feasibility.

## 3. Finite sign-compatible compression

Let S be the nonzero support of w, sigma_i=sign(w_i), x_i=|w_i|>0,
`a'_i=sigma_i B_i`, and `p_i=sigma_i d_i-a_i`. Initially

```
sum_i x_i a'_i=0,      sum_i p_i x_i=G>0.
```

Form the five-by-|S| matrix with columns `(a'_i,1)`. If its columns are
dependent, rational row reduction supplies a nonzero v with

```
sum_i v_i a'_i=0,      sum_i v_i=0.
```

The last equality forces both positive and negative entries. The allowable
line segment `x+t v>=0` has finite endpoints

```
t_minus=max_(v_i>0)(-x_i/v_i)<0,
t_plus =min_(v_i<0)(-x_i/v_i)>0.
```

If p^T v>=0 choose t_plus; otherwise choose t_minus. Kernel membership and
sum x are preserved, the separation objective does not decrease, and at
least one support coordinate becomes zero. Drop every zero and repeat.
This needs at most initial_support-1 eliminations. Each elimination solves
a matrix with only five rows; exact rational bit growth can still be large.
There is no combinatorial search through five-element subsets.

At termination the normalized columns are independent, so |S|<=5. Their
unaugmented rank is exactly |S|-1: they have the positive kernel vector x,
and adding one normalization row raises rank to |S|. Thus the remaining
signed weights form a support-minimal kernel circuit, with positive
separation still at least G. This proof requires no generic rank condition,
strict complementarity, positive source gain or nonzero optical pivot.

## 4. Padding and the final independently checked cofactor

If the circuit has c<5 rows, its rank is c-1. Greedily append native identity
rows that increase rank, until rank four. The identity rows span all four
columns, so exactly 5-c such rows suffice. The resulting support contains
five distinct augmented row indices. Sort that support, then recompute its
cofactors in the chosen order; do not silently reuse a differently ordered
sign vector.

An optional `prefer_optical_padding=True` first tries unused optical rows
that increase point rank, then falls back to the identity rows. The default
is False and preserves identity-first behavior. Either choice has the same
pointwise proof: added rows get zero weights in the extended circuit, and
the final left kernel is one-dimensional. Choosing a remaining optical row
can preserve useful parameter dependence when the support is later compiled
over a nonlinear cell; that is a proposal heuristic, not a regional guarantee.
In the September 17 abstract family at q=0, it chooses all five optical rows
instead of padding its four-row circuit with the native distance row.

For ordered I=(i_0,...,i_4), define

```
v_r=(-1)^r det B_(I without i_r),
C=sum_r v_r d_(i_r),
E=sum_r |v_r| a_(i_r).                               (2)
```

The five-row matrix has rank four, so its left kernel is one-dimensional
and v is nonzero. The compressed circuit padded with zeros belongs to that
kernel. Therefore v is a nonzero scalar multiple of it, and `|C|-E>0`.
Every padded row has cofactor zero; it is retained literally. No determinant
division occurs in the final certificate. Intermediate exact Gaussian
elimination may of course divide by a nonzero rational pivot.

`cofactor_separator` computes (2) from actual bands and the ordered support.
`verify_cofactor_separator` reconstructs those rows, cofactors, prior box and
margin without trusting compression records or reported row-reduction rank.
A changed selected row, bound, cofactor or scope claim is rejected. A
five-row support of rank below four gives zero cofactors and unresolved
status, not feasibility. Consumers must require both successful replay and
strict positive violation; a valid vacuous certificate is not an exclusion.

## 5. Obtaining weights from one exact full-box LP

`propose_support` builds the fixed-coefficient positive-excess minimax LP

```
min rho,   rho>=0,   z in Z,
 A_i z-rho <= b_i+e_i,
-A_i z-rho <= -b_i+e_i.
```

The existing `_simplex`, `_primal`, and `_dual_lower` routines from
`affine_fiber_profile_2026_09_27.py` are reused unchanged. There is one full
Z LP, not an affine-sign branch: coefficient interval radii are exactly
zero, so the sign symbols in that row constructor have no effect. The
actual rows and actual full bounds are used in primal and dual replay.

For the nonnegative row multipliers mu_i^+,mu_i^-, choose
`lambda_i=mu_i^- - mu_i^+`. The dual's residual-corrected lower is no larger
than G in (1). Indeed the dual subtracts
`e_i(mu_i^++mu_i^-)`, whereas G subtracts only `e_i|lambda_i|`; the dual
also includes `cap*min(0,1-sum mu)`, a nonpositive correction for the
bounded rho coordinate. Its box contribution is precisely `-max_Z h^T z`.
Thus a strictly positive verified LP lower supplies a separating lambda,
even if the LP optimization stopped early. The code checks G>=lower.

If the exact minimax value is positive and resource limits permit completion,
the existing finite exact LP solver supplies such a positive lower, and the
finite compression produces a violated support. Arbitrary fixed caps have
no such guarantee. A zero or unfinished lower is unresolved, and this API
does not claim feasibility even when the actual affine problem is feasible.

## 6. Limits and controls

Elimination and rational-bit caps return unresolved without a final support.
The bit cap limits retained coefficients/results; it is not a hard bound on
input parsing or temporary elimination arithmetic. An initial separating
margin and work counters are diagnostic, not a substitute for replaying the
final cofactor certificate. No outer nonlinear region is excluded here.

The generic cofactor compiler receives the five distinct augmented indices
in the caller's optical-row order, with native row indices m through m+3.
It must recompile those coefficients from the actual shared nonlinear source,
bind its own target/noise context, and verify an oriented C-E or -C-E bound
over the intended whole cell. A support proposed from rational midpoint
coefficients remains only a proposal for that later calculation. All four
native affine unknowns and all fourteen nonlinear unknowns remain unknown.

`experiments/cofactor_support_control_2026_09_27.py` passes 62 checks on
abstract exact bands. It includes unequal noise, zero optical matrices,
singleton priors, a genuine five-row circuit, a twenty-row separator reduced
in eighteen steps, dense mixed-column sign-compatible compression, exact
cofactors checked by independent permutation determinants, support-order
orientation, rank-zero vacuity, caps and corrupt/foreign certificate rejection.
The optional optical-first preference and guaranteed identity fallback are
also checked. The report is
`experiments/results/universal_attack_2026_09_27/cofactor_support_control.json`.
No optical evaluation or actual whole-cell separator is claimed.
