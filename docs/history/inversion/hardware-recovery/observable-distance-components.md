> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OBSERVABLE_DISTANCE_COMPONENTS_2026_09_22.md)

# Complete distance branches from last-prism coefficient ratios

The five-coordinate observable hardware reduction can be reduced to four
continuous coordinates **with a finite distance-branch list**. Connectedness
of that list is not assumed. At most 25 components suffice on the original
distance range with the established rational beam/position outer bounds.
Each component contains at most one solution of the last pure cubic ratio.
This does not assert a globally unique distance or solve extraction of flat
Taylor coefficients from the native record.

The exact implementation is `risley_lattice/observable_distance_components.py`;
`experiments/observable_distance_components_control.py` writes
`experiments/results/observable_hardware_route_2026_09_22/distance_components.json`.
No optical observation is generated, read, or fitted.

## 1. The branch domain

Fix the last glass `n`, constant `C`, and quadratic ratio `R=B/L²`, with
`L!=0`. Here `n,C,R` are exact rational values; interval observables need a
separate extension. Write

\[
 T=7/15,\quad Q=C-dt,\quad
 k=\sqrt{n^2+(n^2-1)t^2},\quad H=1+t^2.
\]

Use the compact domain

\[
 50\le d\le200,\qquad |t|\le T,\qquad |Q|\le25.
\]

The beam theorem in `OBSERVABLE_HARDWARE_ROUTE_2026_09_22.md` proves
`R_t>3/(20d)` throughout this domain. Thus each distance has at most one
beam root. It exists exactly when the nonempty interval

\[
 t_-(d)=\max\{-T,(C-25)/d\},\qquad
 t_+(d)=\min\{T,(C+25)/d\}
\]

satisfies `R(t_-(d),d)<=R<=R(t_+(d),d)`. The feasible distance set is closed:
it is the projection of a closed subset of this compact two-dimensional
domain. Its boundary can only occur at a domain endpoint, a beam boundary,
a position boundary, or a switch in the formulas for `t_-` and `t_+`.
Indeed, an interior beam root continues by the implicit function theorem.

## 2. Finite algebraic boundaries

After clearing positive denominators, the sign of the observed ratio minus
the model ratio is the sign of

\[
 P=2R(k-1)(kdH-Qt)^2-k^2dtH(3k-1)+2Q(k^2H+t^2).
\]

On a beam boundary `t=+T` or `-T`, put `Q=C-dt` and reduce `P` modulo
`k²=n²+(n²-1)t²`. This gives

\[
 A(d)\sqrt D+B(d),\qquad D=n^2+(n^2-1)T^2>1,
\]

where `A,B` have degree at most two. Every boundary distance is a root of
the rational norm `B²-A²D`, of degree at most four. The norm is not the zero
polynomial. For nonzero `R`, neither conjugate has a zero quadratic leading
coefficient. For `R=0`, the linear coefficient of `P` is
`-t[D H(3k+1)+2t²]`; it is nonzero for both `k=+sqrt(D)` and `-sqrt(D)` on
the stated ranges. The positive-radical sign remains a separate constraint.

On a position boundary `Q=+25` or `-25`, put

\[
 a=C-Q,\quad t=a/d,\quad v=dk,
 \qquad v^2=n^2d^2+(n^2-1)a^2.
\]

Reduce the polynomial `d^5 P` modulo this quadratic equation for `v`.
The result is `A(d)v+B(d)`, with `A` even of degree at most six and `B` odd
of degree at most seven. The norm

\[
 B(d)^2-A(d)^2\{n^2d^2+(n^2-1)a^2\}
\]

is an even polynomial of degree at most 14, hence a polynomial of degree at
most seven in `d²`. It has at most seven positive roots. It cannot vanish
identically: if `a!=0`, its radical is not a square in `Q(d)`, so a zero
norm would require `A=B=0`. The degree-six coefficient of `A` is `2Rn²`;
when `R=0`, its degree-four coefficient is `-3an²`, a contradiction. If
`a=0`, the norm is

\[
 4n^4d^{10}\{Q^2-2QRd^2+R^2(1-n^2)d^4\},
\]

which is nonzero because `Q=+25` or `-25`.

Finally include the four switch equations `C+/-25+/-Td=0`. At most two have
positive roots: each of `C-25` and `C+25` has at most one positive quotient
by `+T` or `-T`. Consequently there are at most

\[
 2\cdot4+2\cdot7+2=24
\]

positive candidate boundaries, counting any at 50 or 200 as well.
Extraneous roots from the radical
norms are harmless because the subsequent sign tests retain the original
positive radical. Every component has a distinct left endpoint. Except
possibly for the endpoint 50, that left endpoint must be one of these 24
candidates; this includes a singleton at 200. There are therefore at most
**25 connected components**, including isolated points.

## 3. Exact classification and termination

The implementation forms the square-free product of these rational boundary
polynomials, isolates all its roots in `[50,200]` by rational real-root
isolation, and includes the two distance endpoints. One rational point in
each open cell decides whether that entire cell is feasible. Every boundary
point is classified separately, so a singleton or a tangential contact is
never discarded. Adjacent feasible cells are merged into their exact closed
components.

All signs are exact. A nonrational target is the unique root in an open
rational isolating interval. The root-isolation library may leave an
unrelated rational root at an interval endpoint. Before any sign test, the
implementation removes all such endpoint factors from this target's
defining polynomial and verifies that exactly one root remains. A rational
target is represented by a singleton interval and is not deflated.

For an algebraic endpoint `d_*`, the sign of a rational
polynomial `h(d_*)` is determined as follows. Compute the exact gcd of `h`
and the endpoint's defining polynomial; a root count in its isolating
interval decides whether `h(d_*)=0`. Otherwise refine that rational interval
until rational Horner evaluation excludes zero. This terminates because
the zero case was already settled. The sign of `A sqrt(D)+B` is determined
from the signs of `A,B` and, when they oppose, `B²-A²D`. No floating root,
tolerance-based zero test, or unverified radical branch is used.

This is a finite algebraic algorithm at exact rational input. It has no
claimed uniform runtime or bit-complexity bound. Algebraic root endpoint
enclosures are returned with their defining polynomial, so they do not
lose their exact meaning when their rational display intervals have width.

## 4. Completing the nested distance reduction

On any returned component, the previous distance theorem gives

\[
 \frac{dS}{dd}\bigg|_R<-\frac2{d^3},\qquad S=M/L^3.
\]

The beam root is continuous there and differentiable in its interior.
Therefore, for `d1<d2` in the same component,

\[
 S(d_1)-S(d_2)>\frac1{d_1^2}-\frac1{d_2^2}>0.
\]

The one-sided endpoint statement follows by continuity. A supplied cubic
ratio has at most one root on that component; endpoint comparisons provide
the bracket for a nested monotone distance/beam solve. Its distance
sensitivity on one component is at most `200³/2=4,000,000` times a change
in cubic ratio at fixed `n,C,R`. This bound does not compare distinct
components and does not include uncertainty in the other observables.

For each candidate `(n1,n2,n3,g)`, enumerate these at most 25 distance
branches using one axis. Recover that axis's beam, the other axis's unique
beam at the same distance, and the existing source/wedge readouts. Retain
all shared-wedge and remaining coefficient constraints. Thus the
five-continuous-variable coefficient problem reduces to four continuous
variables plus a complete finite branch choice. Global uniqueness of the
distance and connectedness of the original domain remain unclaimed.

## 5. Controls and limits

The controls include exact nonzero oblique beams of both signs, source-free
and nonzero constant cases, the complete distance interval, an algebraic
component endpoint, the degenerate boundary parameter `a=0`, and a genuine
singleton at `d=200`. Three impossible domains are excluded. Separate exact
algebraic sign controls check zero detection and the positive radical.

These are coefficient/domain controls. They do not supply native-record
Taylor observables, a feasible four-coordinate tuple, an interval-observable
extension, or an optical compatibility/noise guarantee. The actual nested
cubic-ratio root solver is specified by its brackets and monotonicity here;
the point-ratio executable routine returns the complete quadratic-ratio
domain. The limited uncertainty extension is given in Sections 6 and 7.

An independent read-through by the root agent passed the cleared ratio
normalization, degree/parity and nonzero-norm arguments, boundary
completeness, positive-radical and exact-zero tests, singleton handling,
distance derivative integration, and the 25-component count. The audit
used no optical observations. That audit concerned the point-ratio result;
the later uncertainty extension is specified below.

## 6. Exact quadratic-ratio bands: at most 47 components

The new function `last_distance_ratio_band_components` retains exact `n,C`
and accepts a rational interval `[Rlo,Rhi]` for the physical quadratic
ratio. At a distance with a nonempty physical beam strip, its exact
feasibility condition is

\[
 R(t_-(d),d)\le R_{\rm hi},\qquad
 R(t_+(d),d)\ge R_{\rm lo}.
\]

These two inequalities can use different ends of the ratio interval. No
midpoint or other nominal ratio is chosen. Each inequality is an exact
algebraic sign condition of the form already proved above. Take the union
of both endpoint-ratio boundary polynomial sets and the four strip switch
lines; then perform the same exact root isolation and cell classification.
The two sets contribute at most 44 positive candidate boundaries and the
switches at most two. Distinct left endpoints give at most **47 complete
closed distance components**. When `Rlo=Rhi`, the routine calls the same
core with one polynomial set and returns the original 25-component result.

The implementation refactors the already-audited point-ratio classifier
into a shared core. For a proper interval, output explicitly disables the
unique-beam and unique-distance assertions: each distance can have a beam
interval, and `S` need not decrease while moving between different `R`
values. The component decomposition is exact for the quadratic-ratio band,
not for an additional cubic-ratio condition.

`last_ratio_intervals` forms rational outer bands for `B/L²` and `M/L³`
from supplied coefficient intervals. The linear interval must exclude zero;
positive and negative linear signs are supported. Extremizing the endpoint
quotients gives valid outer bands. Their common-linear correlation is
conservatively discarded. No independence is assumed, and this conversion
does not provide the physical coefficient intervals from observations.

## 7. A necessary cubic-ratio fiber check

`enclose_last_ratio_band_fiber` takes exact `n,C`, the quadratic-ratio band,
a rational distance box, and an optional cubic-ratio interval. A distance
box may be the rational outer isolating hull of a component or any smaller
candidate interval. Bounded subdivision in `(d,t)` and outward integer
dyadic arithmetic retain every feasible reduced-ratio point.

Each box intersects the beam and position strip, evaluates both ratios,
and rejects the box only when an interval constraint has empty
intersection. To retain useful dependencies, it intersects

\[
 Q=C-dt\quad\hbox{with }[-25,25],\qquad
 w=C/d-t\quad\hbox{with }Q/d\hbox{ and }[-1/2,1/2].
\]

It also uses the valid global denominator bound

\[
 1+t^2-wt/k\ge1-\frac{(1/2)(7/15)}{13/10}
 =\frac{32}{39}>0.
\]

The square and square-root interval operations include zero correctly. All
intersections are necessary constraints on the reduced physical fiber, not
new identities for independently varying interval coordinates. The two
ratio formulas are evaluated with their original positive denominators.
Subdividing a retained box cannot lose a point: the two children cover the
parent, and all later decisions use outer interval enclosures.

If no boxes remain, the candidate distance box is rigorously excluded.
Otherwise the returned boxes enclose all feasible points, but do not prove
existence or uniqueness. In particular, this check never applies the
fixed-`R` distance monotonicity across a ratio interval, where the sign of
`S_R` has not been fixed. It does not compute connected components after
adding the cubic constraint, nor solve the remaining hardware equations.

The new control `experiments/observable_distance_band_control.py` records
its result in `distance_bands.json`. It checks positive/negative wedges,
both beam signs, original distance endpoints, equality with the point-ratio
algorithm when the band collapses, coefficient-to-ratio inclusion, and
retention of known exact reduced-ratio points by the interval check. Three
inconsistent cubic bands are excluded. A broad band with `n=3/2,C=110`
correctly retains `[1275/7,200]`, although its midpoint ratio `R=0` has no
beam branch at any allowed distance. This is a direct control against
silently replacing interval feasibility with a nominal branch.

No optical record is used. The extension keeps `n,C` exact, requires
already-justified coefficient or ratio intervals, and supplies necessary
cubic fiber enclosures rather than a solved physical inverse. The separate
root-agent audit above applies to the point-ratio proof. A subsequent
independent root-agent audit of the interval extension also passed and
reran its control. It checked the opposite-endpoint overlap tests, doubled
boundary count, exact-ratio specialization, both signs in coefficient
quotients, strip/Q/w intersections, interval squares, the `32/39` lower
bound, and preservation/exclusion under bounded subdivision. No existence
claim or fixed-`R` monotonicity was applied to a proper ratio band.

### Endpoint-isolation correction

A later independent audit by the harmonic agent found a real execution
bug in the original sign routine. For `(x-1)(x²-2)` and the interval `(1,2)`
isolating `sqrt(2)`, the closed-interval gcd count also counted the unrelated
root 1, incorrectly returning `sign(sqrt(2)-1)=0`. The root-isolation library
can produce such touching intervals, especially at coarse requested width;
small default width was not a valid safeguard.

The defining-polynomial endpoint deflation above fixes this before both
sign queries and root refinement. Six explicit regressions cover positive
and negative irrational targets with a rational root at the left endpoint,
right endpoint, and both endpoints. Rational singleton semantics are
checked separately. Both exact-ratio and ratio-band controls also rerun
actual component classifications with the deliberately coarse
`root_width=100`. The corrected controls pass and their source hashes are
refreshed. The mathematical 25/47 boundary counts are unchanged; earlier
read-through audits did not catch this library endpoint convention.
