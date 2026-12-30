# A single chord for maps analytic on each segment

23 December 2026 · [Lean proof](LineAnalytic.lean) · [Underlying branch argument](SingularCompression.lean) · [Replay](compression_verification.txt) · [Priority assessment](Priority.md)

**Lean verifies the factorization on arbitrary convex domains, and the covering chord under the weaker open-segment hypothesis on compact domains.** The two results differ at the endpoints. The stronger regularity is used only for the full branch description.

## Statement

Let \(K\) be a nonempty convex subset of a real normed space. Suppose
\(F=(X,Y):K\to\mathbb R^2\) is continuous and, for every \(p,q\in K\), the map
\[
 t\longmapsto F((1-t)p+tq)
\]
extends to a real analytic function of one variable on a neighborhood of
\([0,1]\). The neighborhood may depend on the segment. Assume \(F(K)\)
has empty planar interior.

**Factorization.** There is a continuous \(g:K\to\mathbb R\) and a
continuous curve \(\Gamma:g(K)\to\mathbb R^2\) with \(F=\Gamma\circ g\).
For a nonconstant map the curve is locally one-to-one, even at its
singular points, and extends locally past any included endpoint of
\(g(K)\). There is no requirement of global injectivity. If necessary
interchange \(X\) and \(Y\) so \(X\) is nonconstant. Then one can take
\(g\) so that for every \(x\in K\),
\[
 |g(y)-g(x)|=|X(y)-X(x)|\qquad\text{for all }y\text{ sufficiently close to }x.
\]
Here neighborhoods are relative to \(K\). The radius can depend on \(x\).
In particular this is a comparison with a fixed center, with no claim
about arbitrary pairs of nearby points.

**Compression.** If \(K\) is compact, there are \(a,b\in K\) with
\[
                         F([a,b])=F(K).
\]
In fact every continuous path in \(K\) from \(a\) to \(b\) has this image.
Every pointwise constraint valid on the original set still holds on the
chord.

No ambient interior, finite dimension, completeness or joint
differentiability is assumed. Endpoint analyticity on each segment is
part of the hypothesis. The proof below uses continuity on \(K\), not
just continuity along lines. The constant case is immediate. In the
proof take \(X\) nonconstant.

## 1. How a regular piece of one line controls neighboring segments

Here is the step that replaces the rank theorem.

**Rectangle observation.** On a closed rectangle let \(A,B\) be continuous
real functions, with \(A<0\) on the left, \(A>0\) on the right, \(B<0\)
on the bottom and \(B>0\) on the top. They have a common zero.

For a short proof, triangulate by a fine rectangular grid with diagonals.
Color the vertices according as \(A<0\) or \(A\ge0\). Each triangle has
zero or two edges with unlike endpoints. Within each triangle with two
such edges, connect their midpoints. The resulting finite graph is a
union of cycles and paths. Its endpoints lie on the top and bottom.
There are an odd number on the bottom, since the color changes between
the two corners, so some path joins bottom to top. On that path \(B\)
vanishes somewhere. Every triangle used has both colors, so \(|A|\)
there is bounded by the oscillation of \(A\) over one mesh diameter.
Take finer meshes and a convergent subsequence to obtain a common zero.
This is the planar Poincaré–Miranda argument.

Let \(L(t)\) be an affine segment in \(K\). On an open subinterval assume
that \(X(L(t))\) is strictly monotone, with nonzero derivative, and
\(Y(L(t))=b(X(L(t)))\) for a real analytic function \(b\) on an open
interval containing these abscissas. Fix an interior parameter \(t_*\)
and **any** \(z\in K\). We claim that the segment starting at \(L(t_*)\)
and going toward \(z\) initially follows this very graph.

Take a small closed interval \(J\) about \(t_*\) inside the regular
subinterval. On \(J\times[0,\eta]\) write
\[
 (A(t,s),B(t,s))=F((1-s)L(t)+sz),\qquad
 D(t,s)=B(t,s)-b(A(t,s)).
\]
Choose \(\eta>0\) small enough that all the abscissas stay in the
domain of \(b\). This follows from continuity and compactness of the
bottom edge. We have \(D(t,0)=0\). For each fixed \(t\), \(D(t,\cdot)\)
is real analytic along this interval including at zero.

Suppose \(D\) is nonzero somewhere. By continuity there is a nondegenerate
closed subinterval \(J_0\subset J\) and a common \(s_0>0\) with
\(D(t,s_0)\ne0\) for every \(t\in J_0\). Each of the corresponding
germs at \(s=0\) has a first nonzero Taylor term, by the one-variable
identity theorem. Thus the closed sets
\[
 E_{n,\epsilon}=\{t\in J_0:\ \epsilon D(t,s)\ge s^n
                  \ \text{for all }0<s\le 1/n\},
 \qquad \epsilon\in\{-1,1\},\quad 1/n\le\eta,
\]
cover \(J_0\). Indeed take \(n\) sufficiently large and strictly larger
than the vanishing order. Closedness follows by intersecting closed
conditions, one for each \(s\). Some \(E_{n,\epsilon}\) contains a
nondegenerate closed interval \([l,r]\). Otherwise one could nest
nondegenerate closed intervals avoiding the listed sets successively,
contradicting compactness.

Reverse the horizontal orientation if needed so \(A(l,0)<A(r,0)\).
For small \(0<\delta\le1/n\), the left and right edge values of \(A\)
on \([l,r]\times[0,\delta]\) strictly bracket one fixed open interval
\(I\). For each \(\alpha\in I\) and \(0<\beta<\delta^n\), apply the
rectangle observation to \(A-\alpha\) and \(\epsilon D-\beta\).
Consequently \(F(K)\) contains the open set
\[
 \{(\alpha,b(\alpha)+\epsilon\beta):\alpha\in I,\ 0<\beta<\delta^n\},
\]
a contradiction. This proves the claim. All source points used here are
convex combinations of points of \(K\).

## 2. Local parametrization at an arbitrary center

Fix \(p\in K\), possibly a boundary point at which all available first
derivatives vanish. Choose \(q\in K\) with \(X(q)\ne X(p)\) and set
\(L(t)=(1-t)p+tq\). Its abscissa cannot be constant on any interval by
one-variable analyticity. At zero it has a first nonconstant term of
finite order \(k\ge1\). Writing
\(X(L(t))-X(p)=t^k u(t)\), with \(u(0)\ne0\), the change of coordinate
\(s=t|u(t)|^{1/k}\) has nonzero derivative and real analytic inverse
near zero. The local trace thus lies on
\[
         C(s)=(X(p)+\sigma s^m,b(s)),\qquad \sigma=\pm1,
\]
initially with \(m=k\) and \(b\) real analytic. For \(t\ge0\) small we
only need the nonnegative half. Its continuation as an analytic germ
does not require negative \(t\) to represent points of \(K\).

When \(m\) is even and \(b\) is even as a germ, write \(b(s)=B(s^2)\)
by taking the even terms of its convergent series, replace \(s\) by
\(s^2\) and halve \(m\). This terminates. In the resulting
parametrization either \(m\) is odd, or \(m\) is even and
\(b(s)-b(-s)\) is a nonzero germ. In the former case the abscissa is
one-to-one. In the latter, the only possible double points have opposite
parameters, and the nonzero germ has an isolated zero at the origin.
Hence \(C\) embeds a sufficiently small compact interval \([-\rho,\rho]\).

Choose a relatively open convex neighborhood \(U_p\) of \(p\) with
\(|X-X(p)|<\rho^m\), for instance by intersecting \(K\) with a small
open ball. Pick \(a=L(t_*)\in U_p\) at a sufficiently small positive
\(t_*\). The abscissa has nonzero derivative there by the leading term,
and the positive half of \(C\) is a graph over the abscissa near \(a\).
For any \(z\in U_p\), Section 1 starts the trace of \([a,z]\) on that graph.

**Passage through a zero.** Write \(x(t),y(t)\) for this last trace.
The function \(x(t)-X(p)\) is nonzero at its start, so has only finitely
many zeros on \([0,1]\). Between zeros the chosen signed real root is
analytic and stays in \((-\rho,\rho)\), so the graph identity persists.
At an interior zero put
\[
          x-X(p)=\sigma' u^k,\qquad y=c(u)
\]
in an analytic coordinate \(u\) positive on the incoming side, by the
same leading-term argument as above. Here \(k\) is the new vanishing order.
For \(d=\gcd(k,m)\), \(M=m/d,\ N=k/d\), the incoming identity gives
\[
             c(t^M)=b(\epsilon t^N),\qquad
             \sigma'=\sigma\epsilon^m
\]
for small positive \(t\) and a fixed sign \(\epsilon\). The first equality
extends to both signs by real analyticity. If \(M\) were even, \(N\) would
be odd and \(b\) would be even, contrary to the reduction of \(C\).
Thus \(M\) is odd. Now \(u=t^M\) runs through both sides of zero, and
\(s=\epsilon t^N\) supplies the required parameter there. An endpoint zero
is handled by continuity. This proves \(F(U_p)\subset C((-\rho,\rho))\).

The inverse parameter is continuous on this embedded arc. Put
\[
 d_p(z)=\operatorname{sgn}(s)|s|^m
                  \quad\text{where } C(s)=F(z),\qquad d_p(p)=0 .
\]
It is continuous, and \(d_p(z)=d_p(w)\) exactly when \(F(z)=F(w)\)
on the chart. At a point with \(s\ne0\) this coordinate equals
\(\pm(X-X(p))\) with locally fixed sign. At \(s=0\) its absolute value
is \(|X-X(p)|\). This proves the centered distance formula locally.
No \(d_p\) is constant on a nonempty relatively open part of its chart.
Otherwise \(X\) is constant there, and the segment from any point of that
part to any other point in \(K\) propagates constancy by analyticity.

## 3. A single continuous coordinate

On an overlap \(U_p\cap U_q\), take \(x\) and a small convex relative
neighborhood on which
\[
 f=d_p-d_p(x),\qquad h=d_q-d_q(x),\qquad |f|=|h|.
\]
Here \(f,h\) have the same fibers. Either \(f=h\) throughout that
neighborhood or \(f=-h\) throughout. Indeed, if both signs occurred
away from zero, each of \(|f+h|\) and \(|f-h|\) would take both zero
and a positive value. By connectedness they attain a common positive
value at two points. At the first, \(f=h\), at the second \(f=-h\),
and the magnitudes of \(f\) are equal and nonzero. Exactly one coordinate
agrees at the two points, contradicting equality of fibers.

We have obtained a local relation \(d_p=T_{pq}\circ d_q\), with
\(T_{pq}(t)=\pm t+c\). It is unique on every nonempty open piece since
\(d_q\) varies there. Hence the choice is locally constant and therefore
constant on the convex overlap. On a nonempty triple intersection
uniqueness gives \(T_{pq}\circ T_{qr}=T_{pr}\).

For clarity, fix a base point \(o\in K\) and use \(d_o\) as initial
coordinate. To evaluate \(g(z)\), subdivide \([o,z]\) into finitely many
closed pieces each lying in a chart. Such a subdivision exists by
compactness of the parameter interval and the open cover. Start in chart
\(o\), pass through the chosen charts in order and end in chart \(z\).
Apply the resulting product
\(T_{o i_1}\circ T_{i_1 i_2}\circ\cdots\circ T_{i_n z}\)
to \(d_z(z)\). Repetition of a chart does nothing. After taking a common
refinement, changing one piece's chart inserts inverse transitions at
its endpoints by the triple identity, so the value does not change.
The last chart may likewise be any chart containing \(z\).

For nearby endpoints the same finite list of pieces and charts works,
with a fixed final chart, since every closed piece of the original path
is compact in its relative open chart and the radial paths vary uniformly.
Thus \(g\) is continuous and equals a rigid change of the local coordinate
near each point. Uniqueness and connectedness make that change fixed on
all of each \(U_p\), say \(g=a_p d_p+c_p\), \(a_p=\pm1\).

## 4. Why the plane value depends only on that coordinate

This step is needed even though each chart separately has that property.
For each \(p\), undo \(t=a_p\operatorname{sgn}(s)|s|^m+c_p\) in its
parametrization \(C\). The resulting curve \(\Gamma_p(t)\) is defined
on an open interval \(J_p\supset g(U_p)\) and locally injective there.
It satisfies \(F|_{U_p}=\Gamma_p\circ g\).

At every \(t_0\in J_p\) such a curve has the following form for small
positive \(r\) and its negative,
\[
 \Gamma_p(t_0+\operatorname{sgn}(r)|r|^m)
       =(x_0+\sigma r^m,b(r)).
\]
At the chart center this follows by absorbing \(a_p\) into the parameter
sign. Elsewhere use \(m=1\), since the abscissa has slope \(1\) or \(-1\)
in this coordinate and the signed root is analytic away from zero.
When \(m\) is even, \(b\) is not an even germ.

If two such curves agree along a sequence of distinct parameters tending
to \(t_0\) in their common interval, pass to one side, reversing the
parameter on both curves if necessary. Their limiting values and the
two signs \(\sigma\) agree. With exponents \(m,n\) and
\(d=\gcd(m,n)\), write the positive parameter difference as \(t^{mn/d}\).
The identity theorem gives
\[
                       b_1(t^{n/d})=b_2(t^{m/d})
\]
for both signs of small \(t\). The reduced exponents are coprime.
If \(m/d\) were even, \(n/d\) would be odd and \(b_1\) would be even
at an even exponent \(m\), a contradiction. The other case is symmetric.
Thus both reduced exponents are odd. For negative \(t\) the two expressions
parametrize the negative side of the same parameter difference
\(-|t|^{mn/d}\), and their abscissas agree since \(m,n\) have the same
parity. Hence the two curves agree as two-sided germs.

It follows that agreement on a nonempty open subinterval propagates
through the intersection of the two intervals. Indeed the set of points
of germ agreement is both open and relatively closed by the preceding
sequence test. For overlapping source charts, \(g(U_p\cap U_q)\)
is a nondegenerate interval by connectedness and nonconstancy, so it
contains just such an open subinterval. Any two source charts can be
joined by a finite chain of overlapping charts along a segment.
Inductively glue the parametrized curves along the chain. At each step
the union of the existing intervals is an interval, and the glued curve
still has the same local form, so the agreement propagates over its
whole intersection with the next interval. In particular any two of the
original curves agree wherever both are defined, even for disjoint
source charts. This gives one curve on the union of the \(J_p\), proving
the factorization.

For compact \(K\), take points minimizing and maximizing \(g\). The
intermediate value theorem shows that every path joining them covers
\(g(K)\), hence its screen image equals \(F(K)\).

## 5. A second reduction for compact sets

The compact chord conclusion alone also follows from its
finite-dimensional version. For a finite nonempty \(S\subset K\), the
polytope \(P=\operatorname{conv}S\) is compact and finite dimensional.
Use its own affine hull. There \(P\) has nonempty relative interior,
including the one-point convention, and \(F(P)\subset F(K)\) is thin.
A chord of \(P\) covering \(F(P)\) hits every value on \(S\).

For each \(x\in K\), the pairs \((a,b)\in K^2\) whose chord hits \(F(x)\)
form a closed set. It is the projection of the compact solution set of
\(F((1-t)a+tb)=F(x)\) in \(K^2\times[0,1]\). These closed sets have the
finite intersection property by the polytope argument, hence have a
common pair. This reasoning removes any requirement that \(K\) itself
have interior, even relative to its affine hull. It proves chord
existence without constructing a shared scalar on the whole space.

If a finite-dimensional theorem is available only for relatively open
domains, one can first shrink \(P\) toward a relative interior point
by factors tending to one. Each shrunken copy lies in the relative
interior. A continuous scalar there yields a covering chord for each
copy. A subsequence of endpoint pairs converges in \(P^2\), and for
each \(x\in P\) the images of its shrunken copies converge to \(F(x)\).
A further subsequence of the corresponding chord parameters gives a hit
on the limiting chord. The endpoint pair was fixed before choosing \(x\).

**Corollary for compact sets.** For the covering chord alone, it suffices
that the restriction to every segment be real analytic on the open
parameter interval \((0,1)\). Retain continuity on \(K\) and empty
interior of the image. Indeed any nonconstant segment in the relative
interior of \(P\) can be prolonged slightly at both ends within \(P\).
The open-interval assumption on the longer segment supplies the closed-
segment hypothesis on the original one. Apply the preceding argument
to the shrunken polytopes. This corollary makes no claim of a global
scalar coordinate under the weaker endpoint condition.

## 6. Strictly wider hypotheses

Put \(h(0,0)=0\), and elsewhere take
\[
 h(x,y)=x\sin\!\left(\frac{xy}{x^4+y^2}\right),\qquad
 F(x,y)=(h(x,y),h(x,y)^2).
\]
The bound \(|h|\le |x|\) proves continuity at the only possible singularity.
On a line \((x,y)=(at,bt)\) through the origin with \(b\ne0\), the
argument of the sine reduces to \(ab/(a^4t^2+b^2)\), analytic at zero.
For \(b=0\) the restriction is zero. Every other line avoids the
singularity. The image is contained in a parabola. Yet on the analytic
arc \((t,t^2)\) the first component is \(t\sin(1/(2t))\) for \(t\ne0\),
which has no derivative at zero. Thus the theorem includes maps that
fail even analyticity along general analytic arcs.

The example distinguishes hypotheses. It already has a scalar factor
by inspection and supplies no evidence of uniqueness or a numerical
algorithm for finding the endpoints.

**Continuity on the domain matters.** On \([-1,1]^2\) set \(f(0,0)=0\) and
\[
 f(x,y)=\frac{x^2y}{(x^4+y^2)(1+x^2)}
\]
elsewhere. Every line restriction is analytic, including through the
origin. On \(y=cx\) with \(c\ne0\) the formula reduces to
\(cx/((x^2+c^2)(1+x^2))\), and on the axes it vanishes.
But \(|f|<1/2\) everywhere by \(2|x^2y|\le x^4+y^2\), and along
\(y=x^2\) the values tend to \(1/2\). Hence the thin image of \((f,0)\)
is noncompact while every individual segment has compact image.

## 7. Relation to existing results

- [A. Glutsyuk, Proposition 2.3 and Corollary 2.4](https://arxiv.org/pdf/1405.5990#page=11)
  supply the maximal normalization and lifting for the complex analytic
  rank-one setting. For a jointly real analytic map in finite dimension
  one can complexify, take the real locus of the normalized curve and
  lift its circle coordinate on a convex source. This is powerful prior
  work for the ordinary analytic case. The example above prevents that
  direct complexification under the weaker hypothesis here.
- [W. Banks, V. Castillo-Garate, L. Fontana and C. Morpurgo,
  Proposition 4 and Lemma 5](https://arxiv.org/pdf/1211.0044#page=5)
  establish common germs of two analytic plane paths with accumulating
  coincidences when neither retraces. Their proof uses coprime powers
  and parity. [A. Z. Mohon’ko’s 1974 Russian journal abstract](https://kms.univer.kharkov.ua/pdf/TF/Title_21_1.pdf#page=1)
  records earlier retracing and common-arc results and a finite-chain
  parametrization theorem. The latter comparison is based on the abstract.
  The one-variable nonbranching argument has clear precedent.
- [J. Saint Raymond, *Fonctions séparément analytiques* (1990)](https://numdam.org/articles/10.5802/aif.1204/)
  shows that the exceptional set for joint analyticity of a separately
  real analytic function of two variables is closed with polar coordinate
  projections. In an open rectangle around \(s=0\), each component of
  the map in Section 1 is separately analytic. Saint Raymond's theorem
  then gives a joint analytic regular patch on that edge, since a polar
  subset of the real line contains no interval. On that patch use
  the abscissa as one coordinate. Thinness forces the ordinate to be
  independent of the transverse coordinate, by the inverse function
  theorem at any point of nonzero transverse derivative. For each small
  fixed \(s\), one-variable analyticity in \(t\) propagates the graph
  identity across \(J\). The elementary rectangle proof also handles
  an edge where only \(s\ge0\) belongs to the source.

The candidate extension is the continuous factorization and chord result
under analyticity on individual segments of a convex set, including the
one-sided argument at its boundary. The mathematical argument and the
formal proof address validity. A targeted search did not establish historical
priority. No bound on the number of motor turns follows from this
statement alone.

## 8. Exact formal scope

The [Lean file](LineAnalytic.lean) takes an ambient function and uses its values only in the specified convex set. Empty interior is required of the plane image. The domain may even have empty relative interior.

| Statement | What the checker establishes |
|---|---|
| `rectangle_hit`, `regular_ray` | The rectangle obstruction and transfer to a ray. Lean uses a continuous square root obtained via a logarithm on the rectangle for the first step. The grid proof in §1 gives an alternative. |
| `segment_factor` | With analytic extensions along individual **closed** segments, the relative scalar is continuous. Equal scalar values give equal observations. The outer curve is continuous on the scalar range and agrees near each attained value with a locally injective two-sided branch, as expressed by `Traces` in [SingularCompression.lean](SingularCompression.lean). When the first coordinate varies, the centered distance equality holds. One can swap components when necessary. |
| `segment_compression` | The closed-segment factorization and compactness give one image-preserving chord. |
| `open_segment_compression` | The final statement takes continuity on the compact convex set, analyticity on every **open** segment, empty planar interior of the image and nonemptiness of the domain. It invokes the closed-segment result internally. No preassigned coordinate, branch data or transfer lemma is required of the caller. |

**Why distinguish the endpoints?** On \([0,1]\), put \(F(0)=0\) and \(F(t)=(t\sin(1/t),t\cos(1/t))\) for positive \(t\). This is continuous and analytic on each open segment. Each centered circle of positive radius meets its image in at most one point, so the image has empty interior. Both coordinates vanish individually along sequences approaching zero, while the spot never returns to zero. The centered identity with either coordinate would force the same scalar value and hence the same spot at those points. Thus the full centered identity can fail at an endpoint under the weaker hypothesis. The example is a written scope check.

[OpenEndpoints.md](OpenEndpoints.md) gives a further written proof of ordinary continuous scalar factorization under open-segment analyticity, together with an example where local injectivity of the outer curve is impossible. This refinement is outside the Lean statements above.
