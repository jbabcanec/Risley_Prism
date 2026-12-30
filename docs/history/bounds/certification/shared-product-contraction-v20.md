> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SHARED_PRODUCT_CONTRACTION_V20_2026_09_27.md)

# Joint contraction with one distance and three wedge products

This extends the v19 sixteen-vertex product support calculation from one
separating contrast to the intersection of several necessary contrasts.
It is a generic exact contractor, not an optical recovery result. The v19
source compiler, reverse-flattening gain theorem, shared-dual selector and
v16 shared-noise flow results remain prior ingredients. Their frozen files
are unchanged.

## 1. One retained product domain

Write `x=(d,r1,r2,r3)`, with `d_lo>0` and

\[
 d\in[d_-,d_+],\qquad a_j^-d\le r_j\le a_j^+d,
 \qquad 0\le a_j^-\le a_j^+.
\]

For optics, a closed wedge-sign sector can use
`r_j=d*abs(sin(ax_j))`. Here the amplitude intervals are exact generic
inputs: any conversion or source enclosure remains a caller obligation.
The domain P is exactly the convex hull of the sixteen points
`(d,d*a1,d*a2,d*a3)` with d and each a at an endpoint. Indeed the original
set is described by the displayed linear inequalities, and a point is a
convex combination of endpoint amplitudes at its fixed d, then of the two
distance endpoints. This also proves the claim when intervals are
singletons or amplitudes vanish.

Let additional **jointly necessary** rows be `A*x<=b`. Their intersection
with P retains the same four variables in every contrast. Empty interior,
equality and zero-wedge faces are not removed.

## 2. Verified residual support, with no exact cancellation requirement

For arbitrary exact nonnegative multipliers mu and objective c, every
point in the intersection satisfies

\[
 c^Tx\le\mu^Tb+\max_{v\in\operatorname{vert}P}
                 (c-A^T\mu)^Tv. \tag{1}
\]

The corresponding lower bound is

\[
 c^Tx\ge-\mu^Tb+\min_{v\in\operatorname{vert}P}
                 (c+A^T\mu)^Tv. \tag{2}
\]

Thus a strict negative upper bound for the zero objective proves
incompatibility. Coordinate bounds may be intersected because all concern
the same feasible set; a reversed interval also proves incompatibility.
Division by the positive retained distance gives the safe amplitude outer
bounds `max(a_lo,r_lo/d_hi)` and `min(a_hi,r_hi/d_lo)`. These are safe
enclosures, not an exact fractional optimization algorithm.

The correction in (1) is often strictly stronger than an independent
coordinate-box correction. Take `d in [1,4]`, `a1=a2=1`, `a3=0`, and the
two cuts `r1<=2`, `r2>=3`. Each cut individually intersects P. Adding them
gives a constant -1 and residual `r2-r1`: support on P is zero, proving
`0<=-1`. Independent product intervals assign the residual upper bound 3
and fail. This is a common-distance incompatibility, not a frequency or
optical uniqueness theorem.

A second fixture has `d in [1,8]`, amplitudes `[1/2,1]`, `[1/4,3/4]`,
`[0,1/2]`, and cuts `r1+r2>=5`, `r1<=3`, `r2<=2`. Exact witnesses contract
the joint domain to `d in [3,6]`, `r1=3`, `r2=2`, `r3 in [0,3]`; in
particular `a2 in [1/3,2/3]`. Generic feasible vertices independently check
these ranges.

## 3. Original errors are shared across contrasts

For ordered original row IDs and sample/axis keys, suppose a caller has
proved, uniformly on the source cell,

\[
 \lambda^TF\le\beta+c^Tx.
\]

For each axis a assume the original N-sample error satisfies
`sum e_ka^2<=N*eta_a^2`. Then a necessary cut is

\[
 -c^Tx\le\beta-\lambda^Ty+
 \sum_{a=0}^1\sqrt{N\eta_a^2\sum_{k\text{ on }a}\lambda_k^2}. \tag{3}
\]

The implementation encloses each square root outward by exact dyadic
integer arithmetic. It preserves N even when only some rows are used.
Free axis baselines require exact zero axis mass, unless their contribution
has already been included in the supplied support bound.

Intersecting separately valid cuts is safe despite their correlated noise.
A nonnegative combination can be sharper: first combine the **original
row weights** and source supports, then charge the error support of this
single combined vector. Never interpret contrast residuals as independent
measurements. The helper requires identical data, IDs, keys, N and RMS
budgets before combining. It does not prove the source support premises.

For example, on four unrelated generic rows with N=4, one-axis RMS 1 and
values `(4,2,0,0)`, use contrasts `(1,-1,0,0)` and `(0,1,-1,0)` with source
supports r1 and r2. Their sum has weights `(1,0,-1,0)`. Each separate
noise support and the combined support equal `sqrt(8)`, rather than the
combined support being their sum. At four dyadic fractional bits the upper
root is `23/8`. Individual cuts impose only `r_j>=-7/8`; the combined cut
imposes `r1+r2>=9/8`. On the shared domain `r1=r2=d/4`, this gives
`d>=9/4`. This fixture is generic and is not an instantiated optical scan.

## 4. Implementation and provenance

`shared_product_contraction_v20_2026_09_27.py` rebuilds the actual problem
from exact intervals and labelled cuts. Numerical LP outputs propose only
nonnegative multipliers; status, objective and any modified private LP are
not evidence. Every accepted bound is recomputed as (1) or (2) using exact
Fractions and sixteen original product vertices. A frozen independent
box-residual checker supplies a weaker consistency comparison.

The default proposer uses an elastic zero-objective problem followed by
eight coordinate objectives. This bounded proposal schedule is not a
complete LP optimizer and has no finite-discovery claim. Poor multipliers
remain sound after residual correction, but may make no progress. A failed
proposal, unavailable optimizer, cap, or missing witness leaves the domain
unresolved; no existence claim follows from retention. Strict inequalities
are needed for exclusion; boundary equality survives.

Replay binds the actual domain, rows, objectives, multipliers and declared
settings. It certifies mathematical consequences, not solver runtime or
historical work. Exact bit caps limit accepted rational inputs/results,
not every intermediate allocation. Ratio contraction and all four
coordinate ranges remain in the returned object.

The interface for the coupled RMS profile is `product_linear_support`:
after exact cancellation of unbounded baseline/output coefficients, a
bounded four-variable residual can be supported on this same P. Caller
whole-cell coefficient bounds and all original optical constraints remain
separate obligations. All source/optical/full18 success flags in this
generic kernel are false. No optical, rotor, observation or forward-model
numerical evaluation occurs in the controls.
