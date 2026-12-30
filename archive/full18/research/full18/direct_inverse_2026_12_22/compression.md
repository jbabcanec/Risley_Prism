# From an unbounded winding limit to one finite scan

Research proof for the geometry-only inverse. [Consequences for the inverse](inverse_theorem.md) · [Earlier phase compactification](../window_inverse_2026_12_22/closure.md) · [Optical transfer lemma](../window_inverse_2026_12_22/theory.md)

## The question

Could an image have no exact two-wedge realization and still be approximated arbitrarily closely by better and better two-wedge settings, with the motors making more and more turns? If that were possible even away from physical boundaries, an exact distinction would be of limited use on pixelated data.

For a nonconstant compact drawing with empty planar interior, **arbitrarily many turns cause no additional obstruction to exact realization in the limit**. Every such limiting image is the image of one finite straight phase segment, on the same limiting static optics, possibly with zero axial travel at a face. The proof also preserves any uniform positive bound on travel. It treats all motor counts in one argument. No genericity, endpoints, smoothness assumption on the target, winding bound, commensurability assumption or lower bound on a nonzero speed is needed.

The geometric theorem below applies to any finite number of independent phase coordinates with a phase map satisfying its analytic hypotheses. The optical bounds invoked to apply it here are those of the December three-slot problem. The assertions about counts refer to one through three active wedges in that prior.

## 1. Geometric compression theorem

Write \(\mathbb T^d=\mathbb R^d/\mathbb Z^d\) in turns. Let

\[
 U=\phi+[0,1]w+H
\]

where \(H\) is a connected rational subtorus, including the trivial one. Fix a real analytic map \(F:\mathbb T^d\to\mathbb R^2\). Assume the image of each individual integer-direction circle lies in the zero set of some nonzero polynomial, which may depend on the circle. In particular this holds for analytic maps algebraic in the sine and cosine coordinates. If \(F(U)\) has empty planar interior, there exist a starting phase \(\alpha\) and a finite advance vector \(u\) with

\[
 A=\alpha+[0,1]u\pmod{\mathbb Z^d}\subset U,\qquad F(A)=F(U).
\]

The segment may be stationary. Every pointwise constraint on \(U\) survives on \(A\). In particular all lower bounds on axial travel hold on \(A\), simultaneously. There is no claim that the original starting phase, direction or number of revolutions survives.

### Reduce a whole phase set to a plane curve

Choose integral generators \(b_1,\ldots,b_s\) of the lattice of \(H\) and use the compact convex box \(B=[0,1]^{1+s}\). Set

\[
 L(t,a)=\phi+t w+\sum_{j=1}^s a_j b_j,\qquad G=F\circ L .
\]

Phases in this expression are reduced modulo the lattice. We have \(L(B)=U\). The map \(G\) is analytic on all of \(\mathbb R^{1+s}\). It has derivative rank at most one in the interior of \(B\), since a nonzero two-row minor there would produce an open patch in \(F(U)\).

If every derivative in the \(a\) coordinates is identically zero on the box, the segment with \(a=0\) already covers the image. Otherwise choose an interior point with \(\partial_{a_j}G\ne0\). On a small open neighborhood the rank is identically one. By the constant rank theorem its local image is an analytic arc. The restriction varying \(a_j\) alone has nonzero derivative and therefore covers a neighborhood in that same arc. This restriction runs along an integer-direction circle. By hypothesis a nonzero polynomial \(P\) vanishes on it. After shrinking the neighborhood, \(P(G)\) vanishes on an open set. Analytic continuation gives

\[
                         P(G)=0
\]

on the entire parameter space. Crucially this conclusion also holds for irrational \(w\), for a translated subtorus, and when the residual segment does not cover a full period. It does not require a global phase rank argument.

### Lift through crossings without choosing an order of observations

We need the following fact. If a nonconstant real analytic map on a connected open neighborhood of a compact box has image on a real algebraic plane curve, its restriction to the box lifts continuously to a real interval coordinate, with the original map factoring through that coordinate. In the circle situation the coordinate may make several turns. Here is a proof which spells out the treatment of singularities.

Factor the polynomial. A finite product of analytic functions that vanishes on a connected open set has one factor vanishing identically. Work with an irreducible factor containing the image. One may factor over the complex numbers. Complex conjugation gives the same factor up to a scalar, since distinct irreducible plane curves intersect only in finitely many points and the real image is infinite. Rescale to real coefficients. Rotate the plane so the leading coefficient in the second coordinate is a nonzero constant and make the polynomial monic in \(y\). Its discriminant in \(y\) is a nonzero polynomial in \(x\). Away from the finitely many real exceptional abscissas the roots are locally disjoint analytic graphs.

At an exceptional abscissa translate \(x\) to zero and take a small punctured complex disk free of other exceptional values. The simple roots continue along paths, and a loop around zero permutes them. Roots are bounded there by the monic equation. For a cycle of length \(m\), substitution \(x=s^m\) removes the permutation. A chosen root becomes a single-valued holomorphic \(y=f(s)\) on the punctured disk and extends across zero by removability. The other roots in that cycle are \(f(\zeta s)\) for \(\zeta^m=1\), distinct off zero. Their product polynomial

\[
          P_{\rm branch}(x,y)=\prod_{\zeta^m=1}(y-f(\zeta s))
\]

has analytic coefficients in \(x\) by invariance under the rotations of \(s\). Separate these branches over each exceptional point. A branch with nearby real points is fixed by conjugation. In the parameter \(s\), conjugation on that branch is \(s\mapsto\zeta\bar s\) for a fixed \(m\)th root of unity. Indeed its image must be one of those lifts of \(\bar x\), uniquely off zero, and the choice is locally constant on the punctured disk. The fixed set is a real line through zero. Thus each real branch has two incident halves after separation. Isolated real points cannot occur as the whole nonconstant local image.

At a box point mapping to an exceptional point, compose the finite product of branch equations with \(G\) on a small connected ball in its open domain. One factor vanishes identically. Two cannot do so, since the cycles are disjoint away from the exceptional abscissa, whose vertical fiber is finite. Local constancy of \(G\) would imply global constancy. Thus the branch is uniquely determined, including at a stall or tangency. The local lifts are continuous since \(|s|=|x|^{1/m}\) near zero. Their uniqueness on the regular part and continuity give a single continuous lift on the box.

Keep only conjugation-fixed branches in the separated real curve. Isolated real points are unreachable by the nonconstant analytic map, since their preimage would contain an open ball of constancy. After separation, each connected real component is a one-dimensional manifold, a line or a circle. This also follows by gluing the finitely many graph edges at their paired ends. The box is connected and simply connected. Its lift into a line has a real coordinate, and its lift into a circle admits a further lift to the real line. Denote that continuous real coordinate by \(g:B\to\mathbb R\). Thus \(G|_B=\pi\circ g\) for a continuous projection \(\pi\) on the range of \(g\). A singular point may have several distinct coordinate values. No assumption of an injective observed curve has been made.

### Compress

Choose \(p,q\in B\) where \(g\) is minimum and maximum. The straight segment \([p,q]\) stays in \(B\). The intermediate value theorem gives

\[
 g([p,q])=[\min_B g,\max_B g]=g(B).
\]

Therefore \(G([p,q])=G(B)\). The affine map \(L\) sends that segment to a single finite straight phase scan contained in \(U\), as required. The point of lifting the curve first is that extrema of one arbitrary screen projection need not force coverage of the other branches at a crossing.

## 2. Why the hypotheses hold for the coupled optics

The [uniform angular bounds](../window_inverse_2026_12_22/extent.md) keep the positive axial roots and incidence denominators separated from zero on the full phase torus in the December prior. The transverse direction update and the intersection with each tilted plane are algebraic in the current position, momentum and rotating slopes. Dropping only the travel-sign requirements defines an analytic continuation for all angles. Along an integer-direction phase circle use \(z=\tan(\theta/2)\). All face components are rational functions of \(z\) with fixed real coefficients. The transmitted positions are algebraic over \(\mathbb R(z)\), since the remaining operations are rational operations and square roots. Any two such coordinates are algebraically dependent. The resulting nonzero polynomial relation extends to the entire circle by analyticity. A camera translation does not change this property.

The analytic continuation is used only in the proof. The final segment lies in the original phase set. No physically invalid extrapolation is substituted for an observed part of the scan.

## 3. Why arbitrary winding limits have exactly the needed form

For completeness, take phase images \(A_j=\phi_j+[0,1]u_j\) modulo one. Extract a subsequence with convergent \(\phi_j\) and with each \(k\cdot u_j\), \(k\in\mathbb Z^d\), converging in the extended real line. The rows with finite limit form a saturated lattice \(D\). Let \(V=(\operatorname{span}D)^\perp\). Then \(D=\mathbb Z^d\cap V^\perp\). Projection of \(u_j\) onto \(V^\perp\) converges to a vector \(w\). The remaining part lies in \(V\). Thus every point of \(A_j\) is uniformly close to \(U=\phi+[0,1]w+H_V\) with \(H_V\) the image of \(V\) in the torus.

For the other inclusion, push uniform measure on the parameter interval through each phase segment. The Fourier coefficients are

\[
 e^{2\pi i k\cdot\phi_j}\int_0^1 e^{2\pi i t k\cdot u_j}\,dt .
\]

For \(k\notin D\) these tend to zero, and otherwise to the coefficients of the residual arc. This is the distribution obtained by adding a uniform point of \(H_V\) to the residual arc. Trigonometric polynomial approximation gives weak convergence of the measures. Every relatively open neighborhood of every point in \(U\) has positive limiting mass. A finite cover gives the reverse Hausdorff inclusion. This argument concerns phase-set limits and makes no assumption about the distribution of an observed trace. The [marked version](inverse_theorem.md) also tracks start, finish and limiting direction.

## 4. Uniform conclusion

The compactification may be required to describe noisy best approximations or limits of the motor settings. For **exact empty-interior image equality**, every compactified realization can be compressed to a finite one at the same static settings, with at least the same minimum clearance. The original phase and duration can change. This is an attainment theorem. It gives neither an a priori polynomial bound on the new turns nor an efficient way to locate its extremal phases.
