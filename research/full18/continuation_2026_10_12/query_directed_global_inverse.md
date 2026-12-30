# Direct coordinate queries for the exact global full18 inverse

Date: October 12, 2026. New mathematical continuation of report revision 13.
The imported sources and their certificates are unchanged.

## Result and scope

The completed inverse need not construct an eighteen-dimensional cylindrical
algebraic decomposition in order to compute all eighteen exact coordinate
ranges, decide the native accuracy target, or return a minimax center. Each
coordinate range is a projection with **one existential block and one free
variable**. Applying a block quantifier-elimination algorithm, followed by
univariate root isolation, gives a singly exponential bound in the parameter
dimension for these outputs.

For a compiled predicate with `s` polynomials, degree at most `d`, and `n`
shared coordinates, the resulting schematic bound is

    n (s d)^{O(n)}

arithmetic operations, with polynomial coefficient-bit factors and the
encoding costs specified below. Here `n=18`. This replaces the conservative
`(s d)^{2^{O(n)}}` CAD route for this particular output task. It is an
application of an established real-algebraic algorithm to the existing optical
compiler, not a new general quantifier-elimination theorem.

It does not construct every full-dimensional compatible-set cell, prove
uniqueness for every record, or demonstrate a useful runtime at 200 samples.
The compiler degree and coefficient sizes can still be prohibitive. No new
optical record, recovery campaign, practical QE implementation, or formal
verification is claimed here.

## 1. Exact input and compiled predicate

Fix the record `y`, an exactly encoded nonnegative observation allowance
`eta`, the original native prior, and the original clock `k/20`. Use the
original eighteen-coordinate bijective chart from
[the completeness theorem](../theory/global_inverse_completeness.md):

    r_j = tan(pi a_j/180),    f_j = tan(pi phi_j/360),
    v_j = tan(pi N_j/20),     s_l = tan(pi beta_l/180),

with the three indices and four geometry coordinates unchanged. Let `x` be
this chart vector. The sample-local compiler gives the quantifier-free
Boolean predicate

    Phi_eta(x) = Prior(x) AND AND_{k=0}^{K-1} Q_k(x;y_k,eta).

`Q_k` includes the exact sampled optical branch, strictly positive physical
guards and traversal conditions, and the observation bands. All samples use
the same eighteen coordinates. Denominators are cleared only as justified by
the original compiler. Its compatible set is

    S_eta = {x : Phi_eta(x)}.

The prior bounds `S_eta`; the strict physical guards can make it nonclosed.
No regularity, frequency separation, nonzero wedge, or finite-fiber assumption
is added. In particular, singular points and positive-dimensional ambiguities
remain represented by this exact predicate.

Let `s`, `d`, and `L` denote the number of polynomial atoms, maximum degree,
and coefficient bit bound after the chosen compilation, respectively. Also
charge the Boolean formula length. With fixed optics, clock and rational data,
the existing construction supplies `s=O(K)`, `d=O(K)` and
`L=O(tau+K)`, with its large fixed compiler constants retained. These statements
do not mean that dense expansion is inexpensive.

## 2. One-block projection theorem

For coordinate `i`, replace `x_i` by a free real variable `t` and form

    P_i(t) := EXISTS x_{-i} Phi_eta(x_1,...,x_{i-1},t,x_{i+1},...,x_n).  (1)

There is exactly one quantified block of `n-1` variables and one free
variable. Apply the block quantifier-elimination theorem to obtain a
quantifier-free univariate formula `psi_i(t)` equivalent to (1).

The precise external ingredient is [Basu, Algorithms in Real Algebraic
Geometry: A Survey, Theorem 2.16, pp. 11-12](https://www.math.purdue.edu/~sbasu/raag_survey2011.pdf).
For one quantified block of size `k` and `ell` free variables, that theorem
gives arithmetic complexity

    s^{(k+1)(ell+1)} d^{O(k)O(ell)}

and output polynomial degrees `d^{O(k)}`. For integer input coefficients of
bit size at most `L`, its intermediate and output integer bit sizes are
bounded by `L d^{O(k)O(ell)}`. The theorem applies to arbitrary Boolean sign
formulas, so strict inequalities are included.

Putting `k=n-1` and `ell=1` gives the stated block-elimination bound
`s^{2n} d^{O(n)}`; for `n=18` its displayed power of `s` is 36. Formula
processing, output-size accounting and subsequent univariate arithmetic
remain charged. A conservative bound for the complete procedure is
`(s d)^{O(n)}` arithmetic operations with polynomial bit factors. This is the
appropriate overall bound, rather than treating the displayed exponent 36
as a precise end-to-end implementation cost.

Isolate and order all real roots of the nonzero polynomials appearing in
`psi_i`. Evaluate `psi_i` on every point and every intervening interval; signs
are constant on each open interval. This gives the exact projected set as a
finite union of points and open or closed intervals. This final step is
univariate root and sign determination; it does not require a decomposition
of the original eighteen-dimensional space.

If this projection is empty, `S_eta` is empty, and the output is inconsistency.
Otherwise define

    l_i = inf {t : psi_i(t)},     u_i = sup {t : psi_i(t)}.                 (2)

They are finite real algebraic endpoints. Record separately whether each
endpoint belongs to the projection. This construction also handles an
isolated feasible point or a projection whose endpoint is approached only
through strictly physical systems. It never replaces `S_eta` with the set
obtained by weakening all strict inequalities.

Performing the construction for all eighteen coordinates proves the claimed
exact envelope algorithm. It requires no joint cell adjacency, connected-
component decomposition, or generic root enumeration.

## 3. Exact native accuracy and an explicit center

For an unchanged coordinate, its native interval endpoints are `l_i,u_i`.
The requested native radius `delta_i` is possible precisely when

    u_i-l_i <= 2 delta_i.                                                (3)

For an angular or speed coordinate the native map is

    T_i(t) = c_i atan(t)/pi,

where `c_i=180` for wedges and beam angles, `360` for phases, and `20` for
speeds. Every present chart interval lies inside `(-1,1)`, so
`1+l_i u_i>0` and `atan(u_i)-atan(l_i)` lies in `[0,pi/2)`.
For `2 pi delta_i/c_i < pi/2`, the exact native test is

    u_i-l_i <= tan(2 pi delta_i/c_i) (1+l_i u_i).                          (4)

For larger requested tolerances the angular test is automatic on this
chart. Rational `delta_i` makes the tangent comparison constant algebraic;
its effective algebraic encoding and arithmetic must be charged.

For `delta_i=0.001`, the constants in (4) are `tan(pi/90000)` for wedges and
beam angles, `tan(pi/180000)` for phases, and `tan(pi/10000)` for speeds.
The unchanged-coordinate threshold in (3) is `1/500`.

If `S_eta` is nonempty and every test passes, take the native midpoint in
each coordinate. Its chart representative is `(l_i+u_i)/2` in unchanged
coordinates and, for an angle-like coordinate,

    m_i = (l_i+u_i) /
          [sqrt((1+l_i^2)(1+u_i^2)) + 1-l_i u_i].                        (5)

The denominator is positive and
`atan(m_i)=[atan(l_i)+atan(u_i)]/2`. Thus the center has an exact algebraic
chart representation even though the native angular numbers need not be
algebraic. It guarantees every requested native coordinate error for every
compatible system. It is the unrestricted minimax center. It need not itself
belong to `S_eta`; requiring a compatible center is a different problem.

Equality in (3) or (4) is a passing case. The proof uses infima and suprema,
so open physical boundaries cause no exception. Bisection alone would not
provide a terminating exact equality decision; this algebraic construction
does.

If one native diameter is strictly larger than `2 delta_i`, the projected
set contains two actual values with a separation above that threshold.
Choose algebraic values in its retained endpoint neighborhoods (or retained
endpoint points) close enough to preserve the strict separation, and use
existential sample extraction on the two fixed-coordinate fibers. This gives
two actual compatible systems, not excluded boundary limits. The same
singly exponential real-algebraic sampling machinery suffices for these
additional witness queries.

## 4. Why retain geometry in this fallback

The four geometry coordinates are affine at fixed optics, and the existing
mixed-strict circuit compiler can eliminate them. It introduces `O(K^5)`
potential support combinations and cross-sample degree constants. That is a
valid alternative, but a smaller variable count does not automatically imply
lower total complexity.

The direct one-block method keeps those four coordinates and retains the
`O(K)` sample-predicate count. It does not enumerate all geometry circuits.
The geometry LP remains useful for finding and certifying local exclusions
before this exact fallback is needed.

The five-root reduced index chart is also compatible with this theorem.
For unchanged reduced coordinates use the same one-coordinate substitution.
To query an original glass index `t`, retain all eighteen reduced shared
variables and add its exact reconstruction equation and `t>0`:

    t^2 (1+|s|^2) = h^2+|s|^2              for n_1,
    t^2 (1+|s|^2) = (1+|s|^2)+c_j          for n_j, j=2,3.

This uses one quantified block of 18 variables and one free variable, rather
than the block of 17 above. Its complexity remains singly exponential; the
block theorem's displayed `s` exponent becomes 38. The exact coupled prior
and positive-index selection are essential. Projecting `h` or `c_j` alone
would not give the native-index range.

## 5. Smaller practical queries and safe sample refinement

For a proposed exactly represented center `c`, let `Bad_c(x)` mean that at
least one native coordinate is farther than its target radius from `c`.
It has an exact polynomial-sign encoding under the same chart conventions.
The single existential query

    EXISTS x [Phi_eta(x) AND Bad_c(x)]                                    (6)

either produces a counterexample or proves the proposed center accurate,
provided nonemptiness is established separately. A candidate fit therefore
needs a global exclusion certificate only outside its allowed native box.
It does not need a decomposition or classification of every system inside
that box. Failure of this particular center says nothing by itself about
whether another center could attain the target.

Equivalently split (6) into the 36 one-sided native-coordinate queries. For
an optical-coordinate query, restrict its optical chart range to the
corresponding strict exterior interval. For a geometry-coordinate query,
append that strict affine exterior halfspace to the same shared-geometry
system used by the existing LP. All original sample constraints still
apply. If every exterior query is excluded, there is no need to subdivide
and certify every compatible fiber inside the accepted native box. A
separate exact compatibility witness establishes nonemptiness. This is a
different stopping objective from the current engine's strong whole-box
retention test.

Each existential query can use the following exact sample-refinement loop.
Write `H(x)` for its fixed prior and query constraints, and begin with a
subset `I` of sample indices. Solve

    EXISTS x [H(x) AND AND_{k in I} Q_k(x)].

If it is infeasible, the full query is infeasible. Otherwise obtain an exact
witness and check all omitted `Q_k` at that witness. If they all hold, it is a
full-query witness. If one fails, add that sample to `I` and repeat. Each
failed full check adds a previously absent sample; the procedure terminates
after at most `K-|I_initial|` additions and one final solve.

This is a complete lazy wrapper around a complete existential oracle, not a
claim that numerical fits make that oracle complete. An interval evaluation
whose sign remains undecided must be refined or resolved exactly; it is not
a counterexample. Checking every omitted physical guard is as necessary as
checking every measurement band. No fixed small global sample-core bound is
proved. The five-row Helly bound applies to affine geometry at fixed optics,
not to the nonlinear optical sample sets. A late sample still has its actual
rotor exponent, so small core cardinality alone does not bound polynomial
degree by that cardinality.

## 6. Encoding, extension and remaining complexity

The clean complexity statement uses rational measurement endpoints and a
fixed exact clock. Fixed algebraic prior and target constants can be handled
through explicit real algebraic encodings; their degrees and heights are
not free. If independently encoded algebraic observations are permitted,
use the existing sample-local isolated-root compilation or charge the full
coefficient-field degree. Do not silently form an uncharged compositum of
all observations. Arithmetic bounds over an ordered coefficient ring are
not bit-runtime bounds without this accounting.

With `eta` also free, the direct projection has two free variables `(eta,t)`
and still one existential block. The same block theorem gives a singly
exponential quantifier-free description of the full coordinate projection.
Additional analysis occurs only in this two-dimensional output space to
extract endpoint functions and inclusion flags. This extension does not
require returning all cells in the original nineteen-dimensional family.
The fixed-allowance theorem above already supplies the exact native target
decision requested for any one admissible measurement-error contract.

The remaining practical costs include the large root-elimination degree,
rotor powers up to sample 199, coefficient growth, degeneracies, and the
implementation cost of exact block elimination. A recurrence lift can keep
individual equations low-degree by adding variables, but then the variable
count grows with the record; that trade alone is not a complexity proof.
Likewise, sparse dual cuts and sample refinement can improve encountered
instances without guaranteeing a small global optical search.

The useful research consequence is precise: **full compatible-set CAD is not
an unavoidable cost of the required recovery and uncertainty outputs**.
The next practical effort can target counterexample and coordinate-extremum
queries, exploiting the exact optical graph and shared geometry, with this
stronger complete fallback as the reference semantics.

