# Smaller-degree equations for the complete wide-range analytic inverse

This continues the complete coupled-vector inverse and its
[output-directed algebraic queries](../../continuation_2026_10_12/query_directed_global_inverse.md).
It changes the exact representation of sampled rotation, while retaining
the original broad physical prior, every sample, every physical branch,
and the original measurement allowance. No candidate parameter estimate,
supplied neighborhood, higher-precision observations, or numerical fit is used.

**Proved and implemented:** a shared rotor-power representation lowers the
existing conservative terminal-polynomial degree bound at 200 samples from
1,076,096 to 108,416, a factor of 1201/121, approximately 9.93. It adds three
shared real coordinates and eight overlapping coordinate charts.
**Not established:** a better total elimination complexity bound, a measured
runtime speedup, or a practical completed wide-range inverse. The new front
end emits rotor expressions and linking equations; it is not a QE backend.

## 1. What becomes large in the existing analytic solver

Write the original sampled rotor node as

    z(v) = (1+i v)^2/(1+v^2),  v=tan(pi N/20).

For wedge slope r and phase half-angle f, the exact exit-plane tilt is

    U(k)=r (1+i f)^2/(1+f^2) z(v)^k.

The final sample uses k=199. Direct substitution in the
[five-root compiler](../../theory/reduced_algebraic_inverse_addendum.md)
gives its existing bound D(6k+7), with instantaneous degree bound D=896.
The number 1,076,096 is a conservative degree bound, not an observed degree
of every polynomial and not a runtime measurement.

## 2. One shared giant rotation per prism

Choose an integer m and introduce a representation of z(v)^m. Write

    A_m(v)+i B_m(v)=(1+i v)^m,
    A_m(v)^2+B_m(v)^2=(1+v^2)^m.

Use one extra real coordinate w in [-1,1] and a chart sign sigma in {-1,+1}:

    giant = sigma (1+i w)^2/(1+w^2).

The exact linking equation is

    A_m(v) w - B_m(v)=0             when sigma=+1;
    B_m(v) w + A_m(v)=0             when sigma=-1.

Each equation has degree at most m+1. No additional radical is introduced.

These are two coordinate descriptions of the whole unit circle, not two
restricted physical priors. If |A_m|>=|B_m|, use sigma=+1 and w=B_m/A_m.
Otherwise use sigma=-1 and w=-A_m/B_m. The selected denominator is nonzero.
Conversely either linking equation with |w|<=1 implies giant=z(v)^m.
The selected pivot obeys

    |pivot| >= (1+v^2)^(m/2)/sqrt(2) >= 1/sqrt(2).

Thus the representation has no denominator singularity on its real chart.
The point giant=-1 is retained by sigma=-1,w=0. The charts overlap at +/-i;
overlap duplicates a coordinate representation, not a physical solution.
All eight sign combinations for the three prisms must be retained.

## 3. Signed remainder powers

For the sample k define

    q=floor((k+floor((m-1)/2))/m),  r_k=k-mq.

Then z(v)^k=z(v)^(r_k) giant^q. For a negative remainder, use the exact
conjugate identity

    z(v)^(-p)=(1-i v)^(2p)/(1+v^2)^p.

There is no division by a possibly vanishing sine or cosine. All substitution
denominators are products of 1+f^2, 1+v^2 and 1+w^2 and are strictly positive.
Consequently the original optical sign-clearing rules remain valid.

At K=200, m=16 minimizes the maximum q+|r_k|, with smallest linking degree
among tied choices. The maximum is 19. A tilt numerator has degree at most
2(q+|r_k|)+3 and its denominator at most 2(q+|r_k|)+2. Applying the original
three-denominator clearing argument gives

    D [6 max_k(q+|r_k|)+7] = 896 (6*19+7) = 108416.

The three new linking equations have degree at most 17 (17 on the positive
chart and 16 on the negative chart). The original five-root coordinate
choice h,c2,c3 is retained; native refractive indices are queried through
their existing exact reconstruction equations or fixed-threshold tests.

| Representation | Shared real variables | Sample degree bound | Extra links | Chart cases |
| --- | ---: | ---: | ---: | ---: |
| Existing direct powers | 18 | 1,076,096 | none | 1 |
| Shared signed powers | 21 | 108,416 | 3, degree at most 17 | 8 |

For general K, choosing m of order sqrt(K) gives maximum q+|r_k| of order
sqrt(K). Both linking and sample degrees are O(sqrt(K)), while the variable
count stays 21. For the fixed optical compiler and rational measurements
of bit size tau, elementary coefficient heights are O_*(tau+sqrt(K));
the fixed algebraic prior constants and coefficient-field costs remain
charged as in the original theorem. The star hides optical compiler
constants, not the sample count.

## 4. Exact preservation of the complete inverse

Let Phi(x;y,eta) be the original compiled predicate in eighteen shared
coordinates, including the original prior, strict transmission and traversal
conditions, and all observation slabs. For each chart sign vector sigma,
replace each rotor expression by the identity above and append its three
links and -1<=w_j<=1. Call the resulting predicate Psi_sigma(x,w;y,eta).

Then, for every allowed record and error allowance,

    {x: Phi(x;y,eta)}
      = union_sigma projection_x { (x,w): Psi_sigma(x,w;y,eta) }.

Proof: every original x supplies a covered chart for each z(v_j)^m. The
link identities make all sampled tilts identical, so every original
observation and physical predicate has exactly its old truth value.
Conversely the links force giant_j=z(v_j)^m, so every retained lifted point
projects to an original compatible point. This proof uses no rank,
separation, nonzero-wedge, small-angle or genericity assumption.

Zero wedges keep their arbitrary original phase and speed fibers. Colliding
or negative speeds, prior endpoints, strict physical boundaries, and noisy
positive-dimensional solution sets are handled exactly as before. Refractive
indices and geometry are neither fixed nor restricted. Native range queries
and counterexample queries may therefore use this representation without
changing their answers. An implementation must union all eight charts.

## 5. What the degree reduction does and does not prove about cost

The existing one-block projection bound has the form s^(2n) d^O(n), with
coefficient and output costs charged. Replacing n=18 by n=21 while reducing
d does not by itself prove a smaller overall bound or a useful runtime.
The graph has intrinsic dimension eighteen, but that fact alone does not
justify inserting eighteen into the theorem while keeping the smaller d.

There is a narrower precise comparison. For a fixed square selection of
eighteen original observation equations, the old isolated-complex-root
Bezout bound is D_old^18. In each lifted chart, its eighteen substituted
equations plus three links have bound at most 17^3 D_new^18. Summing all
eight charts gives the sharper safe bound (17+16)^3 D_new^18. This is a
root-count bound for that selected equality system; it is not the number
of compatible systems, a noisy-set decomposition bound, or a runtime claim.
Positive-dimensional cases still require complete algebraic handling.

Eliminating w immediately by substituting B_m/A_m or -A_m/B_m restores the
old high powers. A backend must retain and exploit the shared representation
for it to help. Identifying such an elimination order or backend, and testing
its whole-query cost, remains necessary. This continuation does not relabel
a low-cost local solve as completion of the broad analytic inverse.

## 6. Executable front end and checks

`rotor_lift.py` supplies exact polynomial links, a signed sample-power plan,
and factored numerator/positive-denominator expressions suitable for the
existing instantaneous compiler. It emits `compiler_plan.json`, including
all eight sign combinations and all 200 sample exponents. Selecting a radix
takes O(K) scalar operations; emitting the plan takes O(K) entries. This is
front-end work, not the cost of solving its output equations.

`check_rotor_lift.py` proves four symbolic link identities and four circle
atlas identities, compares 1,400 exact rational sampled rotations and
4,200 exact signed/zero-wedge tilts, and checks the pivot and plan bounds.
These checks validate the implementation alongside the general equivalence
proof above. They do not run a full inverse or read generator truth.

Run from the repository root:

```powershell
python research/full18/continuation_2026_10_13/analytic_rotor_lift/rotor_lift.py
python research/full18/continuation_2026_10_13/analytic_rotor_lift/check_rotor_lift.py
```

The imported scientific sources are unchanged.
