# A real-variable proof through crossings and tangencies

23 December 2026 · [General Lean result](SingularCompression.md) · [Sharp length theorem](sharp_compression.md) · [Earlier proof by complex normalization](compression_review.md)

This proof explains why a singularity cannot allow the scan to switch arbitrarily between different branches. It uses the first component of the observation to measure distance along each branch. [Lean verifies the construction](SingularCompression.lean) through the real coordinate and equality of observations at equal coordinate values under the thin-image hypotheses. The new theorem `singular_factor` verifies continuity of the outer curve on the attained range and local two-sided branch extensions. The period classification in §5 remains a written argument.

## Statement

Let \(E\) be a finite-dimensional real Euclidean space and \(G=(X,Y):E\to\mathbb R^2\) real analytic. Suppose the derivative has rank at most one everywhere. There is a continuous \(g:E\to\mathbb R\) and a continuous \(Q:g(E)\to\mathbb R^2\) with \(G=Q\circ g\). For a nonconstant \(G\) the construction below makes \(Q\) locally injective. Each period of \(G\) acts on \(g\) by a constant translation. Either all these translations vanish or they belong to one discrete cyclic subgroup of the real line.

For a compact convex box \(B\) with nonempty interior, it suffices that \(G(B)\) have empty planar interior. A nonzero derivative minor in the interior would produce an open image, and analytic continuation then gives the required rank bound on \(E\). Once \(g\) is available, the chord between any two extremizers of \(g|_B\) covers the entire image. This statement concerns equality of sets and places no requirement on multiplicities or order.

## 1. Local arcs and their real coordinates

The constant case is immediate. Otherwise choose a nonconstant component \(X\), interchanging the two components if needed. The identity theorem makes \(X\) nonconstant on every nonempty open set.

At a source point \(p\), put \(x_0=X(p)\). Choose a line through \(p\) on which \(X\) varies, using the first nonzero homogeneous Taylor term of \(X-X(p)\). Write its first component as \(x_0+\sigma u^k\) in a real analytic parameter \(u\) with nonzero derivative at zero. Here \(k\ge1\), and \(\sigma=\pm1\). This is obtained by extracting a positive analytic \(k\)-th root of the absolute value of the nonvanishing Taylor factor. The other coordinate is an analytic function of \(u\).

Whenever \(k\) is even and that other coordinate is an even germ, divide the exponent by two and substitute \(u^2\) as the new parameter. The second coordinate is analytic in the new parameter by the convergent even series. Retain its extension to both signs of the new parameter even when the original line visits only one sign. After finitely many divisions the resulting arc is

\[
 A(s)=(x_0+\sigma s^q,b(s)).
\]

Either \(q\) is odd or \(b\) is not an even germ. Shrink the interval until \(A\) is injective. For even \(q\) the only possible ambiguity is \(s,-s\), and \(b(s)-b(-s)\) has an isolated zero. Restricting first to a compact subinterval makes the inverse on the arc continuous.

Use the signed parameter
\[
                 d(s)=\operatorname{sgn}(s)|s|^q.
\]
This is a homeomorphism to an interval. On each side its absolute increments measure ordinary variation in \(X\). Keeping the sign distinguishes opposite sides when \(X\) turns around.

## 2. Why one line controls a neighborhood

Choose a convex ball around \(p\) so small that \(|X-x_0|\) stays strictly inside the range of \(|s|^q\) on the retained arc. A nearby point \(a\) on the original line has \(X(a)\ne x_0\) and nonzero derivative of \(X\) along the line. In a neighborhood of \(a\), \(Y\) is an analytic function of \(X\). Indeed use \(X\) as one of the local coordinates there. The rank bound forces the other partial derivatives of \(Y\) in these coordinates to vanish. The chosen line covers an interval of first coordinates, so the neighborhood lies on the selected side of \(A\).

Join \(a\) to an arbitrary point in the ball by a segment. The restriction of \(X-x_0\) has finitely many zeros on this closed segment since its starting value is nonzero and it extends analytically across both endpoints. Between zeros the same branch formula continues by the one-variable identity theorem. It remains to transport that formula across an interior zero.

Use an analytic parameter \(u\) positive on the incoming side. Write the observation there and across zero as \((x_0+\sigma' u^k,c(u))\). On the incoming side \(s=\delta u^{k/q}\) with \(\delta=\pm1\) and \(\sigma'=\sigma\delta^q\). Divide \(q,k\) by their greatest common divisor to get \(Q_0,K_0\). For small \(t>0\),

\[
                    c(t^{Q_0})=b(\delta t^{K_0}).
\]

The identity holds for both signs of \(t\). If \(Q_0\) were even, \(K_0\) would be odd, forcing \(b\) to be even as a germ. This contradicts the reduction because \(q\) would be even. Hence \(Q_0\) is odd. The substitution \(u=t^{Q_0}\) reaches both sides and \(s=\delta t^{K_0}\) gives the continuation, with the first coordinate correct since \(kQ_0=qK_0\). The parity of \(K_0\) allows either a reversal or a passage through the center. An endpoint zero follows by continuity. This proves containment of the **whole ball** in one reduced arc. The local scalar \(d\circ A^{-1}\circ G\) is continuous.

## 3. Agreement on one side determines both sides

Consider two reduced arcs at any common point. At a point away from an original center, recenter the parameter by using \(X-X_*\) itself, since its derivative along the arc is nonzero there. This gives exponent one and changes the signed coordinate only by a sign and a constant.

If the arcs have distinct common points accumulating at the center, pass to fixed sides of both arcs and a fixed sign of \(X-X_*\). Let \(q_1,q_2\) be their exponents and \(Q_i=q_i/\gcd(q_1,q_2)\). The parameter substitution \(s_1=\delta_1t^{Q_2}\), \(s_2=\delta_2t^{Q_1}\) makes the first coordinates equal. The second coordinates agree along a sequence approaching zero, hence identically. If \(Q_1\) were even then \(Q_2\) would be odd and the first arc would have even exponent and an even second coordinate. Exchanging the arcs excludes even \(Q_2\). Both exponents are odd. Thus the same substitution continues through both sides, and the two signed coordinates agree up to an isometry of the real line. This also justifies the extension through any unused half of an arc in §1.

On a source overlap each value is approached by distinct nearby observations because \(X\) is nowhere locally constant. Thus the local coordinates differ near each source point by a sign and a constant. This isometry is unique since a nonempty open patch has more than one coordinate value. It is locally constant as a transformation and hence constant on the intersection of two balls, which is convex. The transformations compose on triple intersections by the same uniqueness.

## 4. One coordinate on the whole source

Fix a base point and one ball at that point. Transport its coordinate to \(p\) along the radial segment from the base point to \(p\). Subdivide the segment into finitely many closed pieces each contained in a chart ball, including the chosen charts at the two ends. Carry the coordinate by the isometries on successive overlaps. A common refinement compares any two such subdivisions. On each refined piece the two selected balls overlap, and the transformations at the breakpoints cancel by the triple-overlap rule. Thus the transported value at \(p\) is independent of the subdivision and chart choices.

Each closed piece lies compactly in its chosen open ball. The same subdivision therefore works for all sufficiently nearby endpoints, since the radial segments vary uniformly with the endpoint. As a result the transported value \(g\) locally agrees with a chart coordinate up to a fixed isometry. On each ball that isometry is fixed by connectedness and uniqueness. In particular \(g\) is continuous.

Each adjusted chart now has a plane-valued arc function on an open interval containing the chart's scalar values. Adjacent charts agree on a nondegenerate interval of values because the source overlap is connected and \(X\) varies there. They agree on the entire intersection of their parameter intervals. To see this, at any limit point of an interval of agreement use §3, which gives the same oriented continuation since the coordinates already agree on one side. This makes the set of points having germs of agreement both open and closed in the interval intersection.

For distant charts choose a finite chain of overlapping source balls between them. Glue their adjusted arc functions successively. The union of the parameter intervals at each step is an interval, so its intersection with the next interval is connected. The same continuation argument applies to the glued function and the next arc. This proves agreement even for disjoint source balls with overlapping scalar ranges. Therefore \(G=Q\circ g\), with \(Q\) continuous and locally injective on its range of parameters.

## 5. Periods and the phase torus

If \(v\) is a period, the coordinates \(g(\cdot+v)\) and \(g\) differ by a single real isometry by the overlap argument. A reflection \(g\mapsto c-g\) would preserve the nondegenerate interval \(g(E)\), putting \(c/2\) in its interior. The identity \(Q(t)=Q(c-t)\) would violate local injectivity there. Thus every period acts by translation.

The translation increments form an additive subgroup of \(\mathbb R\). A nonzero increment implies \(g(E)=\mathbb R\) since this interval is invariant under both signs of the increment. Nonzero increments cannot approach zero by local injectivity of \(Q\). The subgroup is therefore discrete. If nontrivial, divide \(g\) by its positive generator, so integer differences determine equal observations. This gives the winding coordinate used in the [length proof](sharp_compression.md). For the qualitative chord result, §4 alone suffices.

## Related work and proof status

The nonbranching principle has earlier sources. [Banks, Castillo-Garate, Fontana and Morpurgo, §3, Proposition 4 and Lemma 5](https://arxiv.org/pdf/1211.0044#page=5) establish coincidence of two analytic plane germs with accumulating common points under a no-retracing hypothesis. Their argument uses parity and coprime exponents. They credit earlier work by A. Z. Mohon’ko. His [1974 journal abstract, issue 21, pp. 3–13](https://kms.univer.kharkov.ua/pdf/TF/Title_21_1.pdf#page=1) also reports a common-arc result and a parametrization theorem for finite chains of analytic curves. We checked the abstract only. The [complex normalization argument](sharp_compression.md) remains an independent route. The real construction here is intended to expose individual proof obligations for formal verification. It carries no claim of priority.
