> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COEFFICIENT_PARTITION_PROFILE_ADDENDUM_2026_09_27.md)

# Finite coefficient policies for the affine profile

Date: 2026-09-27. This is a mathematical addendum to
`AFFINE_FIBER_PROFILE_2026_09_27.md`, not a change to its checked backend or
its stronger single-witness return contract. No optical observations, states,
forward evaluations, extension evaluations, or graph contractions are used.

## 1. Quantifiers and prior work

The existing backend `risley_lattice/affine_fiber_profile_2026_09_27.py`
returns a lower bound valid for every coefficient choice and one affine
hardware vector valid for the whole interval family. In its notation, let

```
f(C,z) = max_i (|beta_i + A_i z - y_i| - eta_i)_+,
V(C)   = min_(z in Z) f(C,z),
L(B)   = min_(C in B) V(C),
W(B)   = max_(C in B) V(C),
R(B)   = min_(z in Z) max_(C in B) f(C,z).
```

Here Z is the unchanged compact four-coordinate hardware box, B is a
nonempty compact Cartesian coefficient box, and all eta_i are fixed
nonnegative deterministic allowances. Minima and maxima exist. The exact
optimistic LP computes L(B); the exact robust LP computes R(B). In general
`L(B) <= W(B) <= R(B)`, with a strict last inequality possible. All sign
branches, rank loss, singleton hardware coordinates and zero source gain
remain included.

Invocations of the exact backend use rational interval endpoints, targets,
allowances and hardware bounds. The continuity inequalities themselves also
hold for real compact boxes.

The distinction between a common decision and a decision adjustable after
uncertainty is realized is established robust-optimization theory. The
primary source Ben-Tal, Goryashko, Guslitzer and Nemirovski, *Adjustable
robust solutions of uncertain linear programs*, Mathematical Programming
99 (2004), 351-376, DOI
[10.1007/s10107-003-0454-y](https://doi.org/10.1007/s10107-003-0454-y),
defines these quantifiers in (5)-(6). Its Theorem 2.1 requires uncertainty
independent across individual inequality constraints. The two signs of
each absolute-residual constraint here share the same uncertain A and beta,
so that hypothesis does not hold. Its finite-vertex Theorem 2.2 and
tractability Theorem 3.1 require fixed recourse coefficients; our adjustable
hardware is multiplied by uncertain A, so those theorems cannot be imported
as a finite exact solver for W(B). The author text was checked at
`experiments/results/universal_attack_2026_09_27/research_affine_fiber/adjustable_robust.txt`.

The existing September 17 affine-profile and fourteen-coordinate subdivision
results remain prior work. The contribution below is an elementary,
quantitative specialization: bounded hardware gives a rank-independent
finite policy approximation using the already verified interval LPs, and
also proves exactly which exclusion bottleneck that approximation cannot
improve. No novelty claim is made for adjustable robust optimization.

## 2. A uniform coefficient metric

Put `M_j=max_(z in Z)|z_j|`, and define

```
d(C,C') = max_i (|beta_i-beta'_i| + sum_j M_j |A_ij-A'_ij|),
D(B)    = max_i (width(beta_i) + sum_j M_j width(A_ij)).
```

This is a pseudometric if a hardware coordinate is identically zero, which
causes no difficulty. The reverse triangle inequality, the 1-Lipschitz
positive-part operation, and the maximum over rows imply, uniformly in z,

```
|f(C,z)-f(C',z)| <= d(C,C'),
|V(C)-V(C')|    <= d(C,C').                       (1)
```

For the second inequality, use a minimizing hardware vector for one
coefficient choice as a competitor for the other, then exchange the two
choices. Neither minimizer uniqueness nor continuity of a minimizer is
needed. In the native box, `M=(200,15,5,5)`. Every pair of points in B has
distance at most D(B), and the coefficient midpoint C0 has distance at most
D(B)/2 from every point in B.

Consequently,

```
0 <= R(B)-L(B) <= D(B),
0 <= R(B)-W(B) <= D(B)/2.                         (2)
```

For the first line take a minimizing pair (C*,z*) for L(B). Its same z*
has residual at most L(B)+D(B) at every C in B, so is a robust competitor.
For the second line choose a minimizer z0 of V(C0): its worst residual on
B is at most V(C0)+D(B)/2, which is at most W(B)+D(B)/2. These statements
concern the exact optima, not an arbitrary unfinished numerical proposal.
They hold for every fixed target and every deterministic allowance vector.

## 3. A finite cover and its exact policy guarantee

Let `B=union_(s=1..S) B_s` be a finite closed box cover, with every B_s a
nonempty subset of B. On each child choose an exact robust minimizer z_s.
At overlapping boundaries use any containing child, for example the first
one in a fixed ordering. The resulting finite policy supplies one whole
hardware vector per coefficient choice; it does not choose separate
hardware for different rows or samples. Set

```
L_all = min_s L(B_s),
U_policy = max_s R(B_s),
D_max = max_s D(B_s).
```

Then

```
L_all = L(B),                                      (3)
V(C) <= f(C,z_s) <= R(B_s) <= U_policy  for C in B_s,
0 <= U_policy-W(B) <= D_max/2,                     (4)
f(C,z_s)-V(C) <= D(B_s)  for C in B_s.             (5)
```

Equation (3) is exact union/minimum algebra, not an asymptotic statement.
Equation (4) follows by applying the second line of (2) in each child and
using `W(B)=max_s W(B_s)`. Equation (5) follows from the first line of (2)
and `L(B_s)<=V(C)`. Thus no smooth or continuous optimizer selection is
required, even at rank changes or nonunique fibers.

For B with rational endpoints and any rational epsilon>0 there is a finite rational cover with
`D_max<=2 epsilon`. One explicit construction divides every nonsingleton
coefficient interval into n equal pieces, where
`n=max(1,ceil(D(B)/(2 epsilon)))`. If p coefficient entries have positive
width, this tensor cover has at most n^p boxes. Exact rational robust LP
solutions then give `U_policy-W(B)<=epsilon`. This is a finite existence
and approximation statement, not a practical complexity bound: p can be
as large as five times the number of output rows, far exceeding fourteen.

The old API's common-witness semantics must not be attached to this result.
Here `forall C exists z_s` replaces `exists z forall C`. In particular,
U_policy can be below R(B), and no single listed z_s need attain U_policy
on the whole parent B. The policy is a profile upper bound, not one
identified physical system.

## 4. Exact certificates and resource limits

Suppose the existing independently checked backend returns child bounds
`l_s<=V(C)<=u_s` for every C in B_s, with a common child witness z_s.
Complete coverage alone gives valid bounds

```
min_s l_s <= V(C) <= max_s u_s  for every C in B.
max_s l_s <= W(B) <= max_s u_s.                    (6)
```

The first lower bound is the one useful for excluding compatibility over
the parent. The second lower bound brackets the worst profile and cannot
be substituted for that exclusion lower bound.

The quantitative errors in (2)-(5) require exact LP optima or separately
certified optimization gaps. If `l_s>=L(B_s)-delta_L` and
`u_s<=R(B_s)+delta_U` uniformly, then

```
max_s u_s - max_s l_s <= D_max + delta_L + delta_U,
0 <= max_s u_s-W(B) <= D_max/2 + delta_U.          (7)
```

The lower zero and baseline upper returned after resource exhaustion are
valid bounds but do not automatically satisfy these gap assumptions. The
existing exact rational solver proves completion by exact primal/dual
agreement; uncapped Bland termination supplies finiteness for each child.
No capped status or small box diameter alone proves a small reported gap.

Unprocessed coefficient children must retain a valid parent bound and
parent hardware witness, or remain represented with other verified bounds.
Every child must remain covered. Parent witnesses remain valid on subsets;
retaining the better of a checked child upper and inherited parent upper
ensures that refinement cannot worsen the policy upper. A future checker
must bind the actual coefficient subboxes, complete cover, original target,
allowances, hardware box, row identities and each exact child certificate.
No such policy wrapper is implemented here.

## 5. A finite strict improvement with exact arithmetic

Reuse the free algebraic fixture in the existing independent backend audit:
Z=[-2,2]^4, four residuals z_j, and a fifth residual `sum_j c_j z_j-5`,
where each c_j independently belongs to [1,2]. There are no allowances.
For each fixed c,

```
V(c)=5/(1+sum_j c_j).
```

Indeed residual at most rho implies |z_j|<=rho and
`5<=rho+sum c_j |z_j|<=(1+sum c_j)rho`; equality is attained with all
z_j=5/(1+sum c_j). Thus L=5/9 and W=1. Any common robust witness has
rho>=5/3: letting S=sum z_j, the all-one and all-two choices give
`S>=5-rho` and `2S<=5+rho`, hence rho>=5/3. All z_j=5/6 attains that
bound, so R=5/3.

Split each coefficient interval into [1,3/2] and [3/2,2], giving 16 closed
children. If l is the sum of the four child lower endpoints, the sum of
their upper endpoints is l+2. In that child set

```
z_j=5/(l+1)  for all j.
```

The fifth residual ranges exactly from -5/(l+1) to +5/(l+1), and every
identity residual equals 5/(l+1). Since 4<=l<=6, this vector belongs to Z.
The lower-corner coefficient choice has profile 5/(l+1), proving
`R(B_s)=W(B_s)=5/(l+1)` exactly. Therefore the sixteen-witness policy
improves the upper from 5/3 to 1 and closes the worst-profile gap in one
finite refinement. The parent exclusion lower remains exactly 5/9.
This is a proof about an abstract linear family, not an optical trace or
an execution of sixteen new LP solves.

## 6. Where this helps, and where it cannot

For a nonempty true optical coefficient image S={C(q)} contained in B,
the pointwise enclosure `min_s l_s<=V(C)<=max_s u_s` remains valid on S.
Its upper also bounds the worst profile over S. The lower `max_s l_s`
in the second line of (6), however, concerns the worst profile over the
entire Cartesian B and need not bound the worst profile over S: the leaf
responsible for that lower bound might have no realizable point in S.
For example beta in[0,1], Z={0}, y=0, leaves[0,1/2] and[1/2,1], and
S={0} give max_s L(B_s)=1/2 while max_(C in S)V(C)=0. No physical
realization of a coefficient leaf is inferred here. Refining a
complete cover of the same Cartesian B cannot improve its exact optimistic
lower by (3). Unrealizable coefficient choices remain somewhere in that
cover. A stronger physical exclusion lower needs additional correlations,
proved removal of coefficient regions, or subdivision of the nonlinear
physical coordinates and recomputation of sound coefficient enclosures.
The policy theorem supplies none of those facts. Improvements to unfinished
LP lower certificates are computational improvements, not recovery of lost
optical correlations.

At one clipped-extension center there is a single exact coefficient matrix,
enclosed by finite-precision interval arithmetic. A policy upper remains a
valid upper bound for that center's profile, even without knowing which
coefficient child contains the exact matrix. It does not by itself select
one hardware witness guaranteed to work at that center, let alone throughout
the surrounding physical cell. To recover the original common-witness gate,
one must resolve a containing child or independently validate a candidate
hardware vector on the remaining uncertainty. Boundary decisions and zero
residual slack do not come with an automatic finite termination guarantee.
Positive validation slack can be useful but must be proved.

More directly, if center coefficient enclosures shrink to the exact matrix,
then D(B) tends to zero and the unpartitioned exact backend already has
`R(B)-L(B)<=D(B)`. Therefore additional arithmetic precision alone closes
the static-witness gap at a fixed center. Coefficient partitioning is an
optional tradeoff for adaptive profile-value bounds, not a substitute for
the missing validated extension evaluator. The existing graph coefficient
adapter encloses physical graph solutions; it does not automatically enclose
the clipped extension at unphysical centers. Physical validity, the required
data-derived margins, and original-residual verification remain separate
obligations under the existing profile notes.

The concrete recommendation is to preserve the current common-witness API
and prioritize validated center coefficient enclosures or correlated optical
cell bounds. A separately typed finite-policy certificate can be added if
a measured value-bound bottleneck warrants it. This addendum proves that
such a policy can converge and can be strictly stronger on the upper side;
it does not strengthen the present exact global exclusion lower, establish
optical feasibility, or solve the full eighteen-parameter inverse.
