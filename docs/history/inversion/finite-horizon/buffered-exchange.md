> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_BUFFERED_EXCHANGE_2026_09_17.md)

# Finite buffered witness exchange, and the exact boundary it cannot decide

September 17, 2026. Mathematical deduction and exact synthetic controls only.
No optical model evaluation, inverse decision, observation input, archive
read or case search. All eighteen native coordinates remain unknown.

The useful result is an explicit outer-iteration bound: with a gap between
the radius used to choose centers and the radius used to request witnesses,
every returned witness advances a native coordinate extremum. The resulting
bound is linear in dimension and in the ratio of these radii. It does not
depend on a packing number, an optical Jacobian, or the number of components
of the compatible set. Exact global subqueries are still required.

For the original strict target 0.001, an inner radius 0.0009 gives at most
325 counterexample additions. A terminal failure at that inner radius is
**not** an impossibility certificate for the original target. The method
instead supplies a bounded exchange module, a two-sided decision route away
from exact tolerance equality, and a precise description of the remaining
global oracles. It does not finish T5 or establish useful optical execution.

## 1. The two sets must not be conflated

Let S be the nonempty set of all full18 systems compatible with the declared
finite observations and deterministic allowances. Let Z be the allowed output
set. Two contracts are:

- arbitrary native output: Z is the original native prior rectangle;
- compatible physical output: Z=S.

Restricting arbitrary centers to that rectangle is harmless in the infinity
norm, since clipping a coordinate to the prior interval cannot increase its
distance from any compatible system. A third physically admissible but not
necessarily compatible convention requires its own Z.

On the moderate-observation domain of the existing regularity theorem, S is
compact and strictly physical at the sampled rays. For the two contracts
above Z is compact as well. Define

    r_Z = min over z in Z of max over theta in S ||z-theta||_infinity.

Strict target tau is achievable exactly when r_Z<tau. For Z=S this need not
be half the largest coordinate width: disconnected fibers can miss the
ambient center rectangle. The previous center-geometry and regular-decision
notes already establish these facts; they are not new results here.

An initial exact compatibility query must first establish S empty, or supply
one compatible witness. This initialization is itself an unresolved global
computational requirement, not free input from simulation truth.

## 2. A bounded exchange module without global extremization

Fix scalar radii 0<=a<b and start with a nonempty finite W subset S. Repeat:

1. Find a center z in Z satisfying |z_j-w_j|<=a for every w in W and every
   native coordinate j, or certify that no such center exists.
2. If a center exists, find any theta in S with |z_j-theta_j|>=b for at least
   one j, or certify that none exists.
3. In the latter case return z, certified strictly b-accurate for all of S.
   Otherwise add the returned theta to W and repeat.

An empty center query returns a certificate that no allowed output achieves
even non-strict a-accuracy for W, and therefore none does for S. These are two
different radius contracts; the module does not pretend to resolve the gap.
Every positive witness and every negative answer must be certified. A local
fit, failed numerical search, or timeout cannot answer either query.

**Finite exchange theorem.** In d native coordinates, any selection of valid
centers and counterexamples makes at most

    N = 1 + floor(2*d*a/(b-a))                             (1)

counterexample additions. There are at most N+1 calls of each query type.
The bound concerns query counts, not the cost of a global optical query.

To prove (1), let l_j and u_j be the current witness extrema and put

    Phi(W) = sum_j (u_j-l_j)/(b-a).

Every feasible center satisfies u_j-l_j<=2a, hence Phi<=2da/(b-a).
If a new counterexample has theta_j>=z_j+b, the old u_j<=z_j+a, so its
addition increases that coordinate range by at least b-a. The negative
case uses theta_j<=z_j-b and old l_j>=z_j-a. Thus every addition increases
Phi by at least one. Before the Nth addition the first N-1 additions have
already raised Phi by at least N-1, but a center must still have existed.
This proves (1), including the possible final addition that makes the next
center query infeasible. If the initial witness ranges are nonzero, the same
proof subtracts Phi(W_initial) from the bound.

Only a witness attaining each current l_j and u_j needs to be retained.
At most 2d systems preserve all witness-center constraints exactly, even
though other compatible witnesses have been discarded. This is compression
of a discovered finite set, not knowledge of the extrema of the full S.
The proof needs no convexity, local injectivity, spectral separation, or
connectedness of S or Z. Boundedness follows already from a successful center
query; no original-prior range enters (1).

For d=18, a=9/10000, b=1/1000, formula (1) gives 325 additions and at most
326 calls of each type, retaining at most 36 witness systems. The successful
output meets the original strict 0.001 rule. The alternative output excludes
only non-strict 0.0009 accuracy. No optical query has been executed here.

## 3. A complete outer decision away from the exact minimax boundary

On compact S,Z take eps_k=tau/2^(k+1), k=0,1,..., and run two modules at each
level, fairly interleaving their work if query cost is not bounded:

- the success module uses (a,b)=(tau-eps_k,tau);
- the obstruction module uses (a,b)=(tau,tau+eps_k).

A successful success-module output is a certified answer to the original
strict target. An empty obstruction-module center query proves no center
has non-strict tau accuracy, which certainly rules out strict tau accuracy.
The other two possible outputs only bracket the decision and are retained
as such. Their witnesses may be reused at later levels.

If r_Z<tau, eventually eps_k<tau-r_Z. Then the success module cannot reject
its center query, because a genuine center of radius at most tau-eps_k is
feasible for every W subset S. Its finite exchange theorem forces success.
If r_Z>tau, eventually eps_k<r_Z-tau. The obstruction module cannot certify
a strictly tau+eps_k-accurate center. It therefore eventually rejects its
center query and proves the original obstruction. No known lower bound on
|r_Z-tau| is needed for qualitative eventual termination, provided every
exact global query terminates. A useful execution bound would need both a
quantitative decision margin and useful bounds for those queries.

This gives a complete outer exchange scheme on the two open cases r_Z<tau
and r_Z>tau. At r_Z=tau, compactness makes strict accuracy impossible, but
neither buffered conclusion is forced. Exact boundary information remains
necessary. This is a narrower and more explicit missing condition than
"more regularity": optical branch margins do not bound |r_Z-tau|.

## 4. Exact empirical minimax centers do not repair the equality loop

The previous regular-decision counterexample can be strengthened without
changing its map. Take the identity forward model, compatible set S=[-1,1],
allowed centers Z=S and tau=1. Initialize W with 1 and -1/2. Its unique
empirical Chebyshev center is z_0=1/4. At every step return

    w_k = -1+z_k/2,       z_(k+1)=z_k/4.

The new witness is compatible and violates the strict target by

    |z_k-w_k| = 1+z_k/2 > 1.

It is the new smallest witness. The next exact empirical minimax center is
(1+w_k)/2=z_k/4, and its empirical radius is 1-z_(k+1)<1. Every finite
step is legitimate, even with globally optimal empirical center selection.
Yet r_Z=1, so strict recovery is impossible. The extremal witness -1 is
never selected. All expressions are rational. This is a synthetic algorithmic
counterexample, not a newly identified optical fiber.

## 5. What the existing optical ingredients do and do not supply

For compatible outputs, the center query is exactly

    S intersect product_j [u_j-a, l_j+a] != empty.         (2)

It is an all18 compatibility query with tighter native coordinate intervals.
Its four affine intervals can be intersected with the original affine prior
and passed to the complete augmented cofactor criterion. The other fourteen
intervals restrict the nonlinear domain; none is a known calibration.
For arbitrary outputs the center query is just intersection of intervals in
the native prior and requires no optical search.

The adversary query is a union of 36 sets of the form

    S intersect {theta_j>=z_j+b},
    S intersect {theta_j<=z_j-b}.                         (3)

These are precisely coordinate-violation problems. On the regular compact
observation class, an empty set in (2) or (3) has an observation-specific
positive residual gap on its closed restricted domain, when that domain is
nonempty. The earlier positive-gap exclusion theorem then gives eventual
fair-subdivision exclusion. Its conservative cost is still impractical.
The terminal guarded quartic and exact affine elimination can tighten these
queries, but they do not decide their fourteen-dimensional nonlinear signs.

More importantly, a positive-gap exclusion mechanism is not by itself a
constructive witness mechanism when the query is nonempty. A singleton or
lower-dimensional exact fiber need not contain any rational sample or open
feasible box. Certifying and constructing a compatible algebraic witness,
or a sound set representation that can replace it in this module, is an
additional obligation. Local root machinery handles only its proved cases.

Consequently the smallest honest computational contract has three parts:
complete existential feasibility/witness queries of (2)--(3), a useful cost
for those queries on the declared scope, and a boundary mechanism for
r_Z=tau. The exchange theorem controls repetition after those query
obligations have been met; it does not assume them solved by regularity.

Outside the moderate-observation class, the original strict physical domain
may be noncompact. The finite buffered bound remains valid, but identifying
strict recovery with r_Z<tau may fail: S=(0,2), Z containing 1, tau=1 has
pointwise strict recovery at 1 while its supremum error equals one. Existing
attainment flags and critical-closure distinctions must therefore be kept.

Nothing here depends on equal time spacing. Each fixed timestamp and noise
contract defines its own S. This does not equate exact rational-grid optical
data with floating optical outputs, or infer a discrepancy allowance.

## 6. Attribution and controls

Finite-accuracy exchange methods are established semi-infinite optimization
methods. For example, Zhang, Wu and Lopez describe finite approximate
termination using sufficiently violated constraints rather than a global
maximizer in [A New Exchange Method for Convex Semi-Infinite Programming](https://epubs.siam.org/doi/10.1137/090767133).
The present proof supplies an elementary native-infinity-norm range bound
and does not import their convexity assumptions into the nonconvex set Z=S.
Harwood, Papageorgiou and Trespalacios give a counterexample to a claimed
approximate lower-level convergence rule in [A note on semi-infinite program
bounding methods](https://arxiv.org/abs/1912.01763). Exact query contracts and
the explicit progress inequality are therefore stated rather than inferred
from the word "exchange." No claim of inventing the general method is made.

The accompanying exact synthetic controls check the extremal progress
inequality, finite-set witness compression, radius-gap decision implications,
the strengthened equality sequence and the explicit full18 count. They do
not call an optical forward model or decide an optical inverse instance.
No frozen earlier proof or evidence file is changed.
