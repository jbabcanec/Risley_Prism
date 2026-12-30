# How short can an image-preserving phase scan be?

Research draft · 23 December 2026 · [Referee notes and literature](compression_review.md) · [Original proof](compression.md) · [Inverse implications](inverse_theorem.md)

The [fixed-map result and stability proof](rigidity.md) give an exact endpoint formula, classify the maps attaining the bound and control the effect of other phases near equality. The [refinement](SharpRate.md) gives sharp leading coefficients. Lean verifies [the covering chord for general thin analytic images](SingularCompression.md) and [the optimal asymptotic stability coefficients](SharpConstants.lean) under their respective hypotheses. The lattice reduction, attainment criterion and examples for the length supremum here are written proofs.

**Result.** If the limiting phase set is known and its analytic screen image contains no open patch, one straight scan inside that phase set reproduces the entire image. Its length in joint phase space is at most twice the intrinsic diameter of the set. Below we compute the best possible bound for each phase set, including when the worst map exists.

The statement concerns equality of compact sets. It places no order, time, density or multiplicity on the screen data. It preserves the limiting static settings and every pointwise clearance constraint because the replacement stays inside the limiting phase set. Length means the Euclidean norm of the vector of signed total turns. It is neither screen length nor elapsed time.

## 1. Statement

Let \(\mathbb T^d=\mathbb R^d/\mathbb Z^d\) with its standard flat metric. Consider a nonempty set
\[
 U=\phi+[0,1]w+H,\qquad H=V/\Lambda,\quad
 \Lambda=V\cap\mathbb Z^d,\quad w\perp V,
\]
where \(V\) is rational, meaning spanned by integral vectors. These are precisely the [Hausdorff limits of straight phase scans](compression.md). First put this presentation in the reduced form below. Use the intrinsic length metric on \(U\). Define
\[
 \begin{aligned}
 R&=\max_{y\in V}\min_{\lambda\in\Lambda}\|y-\lambda\|, &
 D&=\sqrt{\|w\|^2+R^2},\\
 \Lambda^*&=\{\xi\in V:\langle\xi,\lambda\rangle\in\mathbb Z
                          \text{ for every }\lambda\in\Lambda\},&
 W&=\frac{1}{\min_{0\ne\xi\in\Lambda^*}\|\xi\|}.
 \end{aligned}
\]
Set \(R=W=0\) for \(V=0\). Here \(D\) is the intrinsic diameter, and \(W\) is the largest spacing of parallel lattice hyperplanes associated with a primitive dual vector. The lattice constants are classical. In [Kannan and Lovász's covering-minimum notation](https://www.cs.princeton.edu/techreports/1987/114.pdf), \(R=\mu_{\dim V}\) and \(W=2\mu_1\) for the Euclidean unit ball when \(V\ne0\).

For a real analytic \(F:\mathbb T^d\to\mathbb R^2\) with \(\operatorname{int}F(U)=\varnothing\), set
\[
 L(F,U)=\min\{\|u\|:\ A=\alpha+[0,1]u\bmod\mathbb Z^d
                       \subseteq U,\ F(A)=F(U)\}.
\]

**Theorem.** For every such \(F\) the minimum exists, and
\[
 \boxed{\displaystyle
       \sup_{F:\ \operatorname{int}F(U)=\varnothing} L(F,U)
                =\max\{D,W\}\ \le\ 2D .}
\]
The supremum here ranges over the real analytic maps just specified. It has the same value if the coordinates must be rational functions of the phase sines and cosines with no poles at real phases. [The exact physical maximum](PhysicalLength.md) uses the smaller Snell family and can be strictly less.

If \(D\ge W\), some map attains the supremum. If \(W>D\), it is attained exactly when some shortest nonzero \(\chi\in\Lambda^*\) extends to an integer vector \(k\in\mathbb Z^d\) with
\[
                  \operatorname{proj}_V k=\chi,\qquad k\cdot w=0 .
\]
This concerns maximizing over different maps. The inner minimum always exists for a fixed map.

## 2. Geometry of the reduced phase set

Consider the residual segment in the quotient \(\mathbb T^d/H\). If \(w\ne0\) and \(P w\in V+\mathbb Z^d\) for some \(0<P\le1\), the residual segment covers its entire quotient circle. Replace \(V\) by \(V+\mathbb Rw\), which is rational by the return equation, recompute \(\Lambda\), and set \(w=0\). The phase set is unchanged.

Otherwise either \(U\) is already a translated subtorus or the residual parameter \(t\in[0,1]\) is unique. In the latter situation
\[
              (t,[y])\longmapsto\phi+t w+y
\]
is an embedding of \([0,1]\times V/\Lambda\) with the induced flat product length metric, the interval having length \(\|w\|\). Indeed this is a continuous injection from a compact space and preserves tangent lengths by orthogonality. Omit the interval when \(w=0\). In particular \(D\) has the claimed meaning. The stabilizer of \(U\) under translation is exactly \(H\). A translation preserving the residual interval induces an interval self-map with a fixed point, so the translation is zero in the quotient. Thus \(H\) and the residual length are intrinsic to the reduced set.

Any straight scan contained in \(U\) has an affine lift to these product coordinates. Lift its continuous \(H\) coordinate to \(V\) along the parameter interval. Its affine ambient lift and \(\phi+t(s)w+y(s)\) differ by a continuous integer vector, hence a constant. Orthogonal projection gives the claim. Conversely straight segments in this product cover project to allowed scans. Shortest paths are obtained by choosing nearest lattice representatives and using a straight segment in the product cover. Paths that leave \(U\) cannot be used to shorten this distance.

## 3. The analytic input and its provenance

See the [real-variable proof](RealBranches.md) for an alternative construction and the [formal verification note](RealCompression.md) for the exact covering-segment hypotheses. The [segmentwise extension](LineAnalytic.md) also permits singularities and weakening of joint analyticity.

We need a normalized target curve on which any choice of lifts over the same phase agrees. Local inverses of the screen trace do not supply this property at a crossing.

Let \(G(t,y)=F(\phi+tw+y)\) on \(\mathbb R\times V\), omitting the redundant \(t\) as above. If \(G\) is constant on the strip, use a stationary segment. Otherwise the two-row minors of its derivative vanish on the open strip by the submersion theorem, since an open patch in the image is excluded. By real analyticity they vanish on the whole parameter space. Some real interior point has rank one.

The following step is a consequence of [Glutsyuk, Proposition 2.3 and Corollary 2.4, §2.2, pp. 11–12](https://arxiv.org/pdf/1405.5990#page=11). Complexify \(G\) on a uniform tube \(\{x+i\eta:\|\eta\|<\rho\}\) about the entire real parameter space. This domain is connected and invariant under conjugation and **every real translation**, including the nonlattice shifts used in §6. Such a tube exists by local holomorphic extension, uniqueness, and compactness of the original real phase torus. All two-row minors remain zero. Regard the target as the affine chart of \(\mathbb{CP}^2\). At a real point of rank one the local complex image is a smooth curve germ invariant under conjugation. The tube is a connected complex manifold, hence already normal and irreducible. The cited result gives a holomorphic lift \(h\) of \(G\) to the maximal normalization \(S\) of this germ, with projection \(\pi\).

Conjugating the pointed normalized mapping gives a second maximal continuation of the same pointed germ. Uniqueness gives an antiholomorphic isomorphism \(\tau:S\to S\) over conjugation. Both \(h(z)\) and \(\tau h(\bar z)\) lift \(G\), so agree. In particular \(\tau^2\) is the identity on the open image of the nonconstant holomorphic map \(h\), and hence on \(S\). Similarly \(h(t,y+\lambda)=h(t,y)\) for every \(\lambda\in\Lambda\) by uniqueness of the lift of the same holomorphic map. In the germ construction both lifts assign the same image germ at regular points, with equality elsewhere by continuation. This uses no global inverse or properness of \(\pi\).

At a fixed point of \(\tau\) with centered holomorphic coordinate \(z\), one of \(z+\overline{z\circ\tau}\) and \(i(z-\overline{z\circ\tau})\) has nonzero derivative. In that coordinate \(\tau\) acts by complex conjugation. Thus the real image of \(h\) belongs to a single smooth real one-manifold component, a line or a circle. See also [Donaldson, Proposition 19](https://www.ma.imperial.ac.uk/~skdona/RSPREF.PDF#page=91).

Choose a smooth real coordinate on the line or a smooth coordinate modulo one on the circle. The real parameter space is simply connected, so the circle coordinate lifts to a real function \(g\). In both situations \(G\) factors through \(g\) on its range. The line coordinate is periodic under all lattice translations. In the circle situation
\[
            g(t,y+\lambda)-g(t,y)=\chi\cdot\lambda
\]
for a single \(\chi\in\Lambda^*\). Indeed each difference is a continuous integer, constant on the connected domain, and the constants add. Use \(\chi=0\) on a line. Only the realized part of the normalized curve must lie in the affine chart.

This argument removes the integer-circle algebraicity hypothesis of the [earlier proof](compression.md). It also proves a general fact about real analytic maps of compact convex boxes into the plane with empty-interior image. The lift to a real coordinate on the box has a minimum and a maximum. **Every continuous path joining those extremizers covers the full image**, by the intermediate value theorem. A chord is one such path. This last statement applies on the box before identifications.

## 4. Upper bound

If \(\chi=0\), \(g\) descends to a continuous real function on the compact product. Join a minimum and a maximum by a shortest product geodesic. It projects to a straight scan of length at most \(D\). Its lifted coordinate covers every realized value, so its image is \(F(U)\).

For \(\chi\ne0\), fix a transverse parameter if present. The function
\[
        b(t,y)=g(t,y)-\chi\cdot y
\]
is \(\Lambda\)-periodic. Choose a point \(y_0\) minimizing it on that fiber. Set \(z=\chi/\|\chi\|^2\). Then
\[
             g(t,y_0+z)-g(t,y_0)\ge1.
\]
The straight segment in direction \(z\) traverses the entire normalized circle. Since it lies in \(U\), its projected screen image equals \(F(U)\). Its length is \(1/\|\chi\|\le W\). The argument does not require \(z\in\Lambda\).

Feasibility has now been proved in a bounded closed ball of advances. Uniform convergence of segments as their starts and advances converge preserves containment in closed \(U\) and equality of compact images. Compactness gives the minimum for each \(F\).

For a shortest dual vector \(\chi\), the point \(\chi/(2\|\chi\|^2)\) has scalar product \(1/2\) with \(\chi\), whereas every lattice point has integer scalar product. Its distance to \(\Lambda\) is at least \(W/2\). Thus \(W\le2R\le2D\).

## 5. Matching lower bounds

**Diameter.** For distinct diametral points \(p,q\) in \(U\), set
\[
 a_p(x)=\sum_{j=1}^d(1-\cos(2\pi(x_j-p_j))),\qquad
 F(x)=\left(\frac{a_p(x)}{a_p(x)+a_q(x)},0\right).
\]
The denominator never vanishes. The two extreme values have unique preimages \(p,q\). Every covering scan visits both and therefore has length at least \(D\). The shortest path between them suffices. The singleton statement is immediate.

**Winding.** Take a shortest nonzero \(\chi\in\Lambda^*\). Because \(\Lambda=V\cap\mathbb Z^d\) is primitive, an integer basis of it extends to a basis of \(\mathbb Z^d\). The integer functional defined by \(\chi\) extends to a row \(k\in\mathbb Z^d\). Its restriction to \(V\) is \(\chi\). A bare ambient character can rotate in the transverse direction as well. We must cancel that contribution.

For arbitrary \(\epsilon>0\), approximate the continuous real function \(-t k\cdot w\) on \(U\) within \(\epsilon\) by the restriction of a real trigonometric polynomial \(P\), using Stone–Weierstrass. Use zero correction if \(w=0\). Identify the plane with \(\mathbb C\) and set
\[
            F(x)=\exp(2\pi i(k\cdot(x-\phi)+P(x))).
\]
Every torus fiber maps onto the unit circle, because the angle has nonzero integral increment along some lattice loop. On any competing segment in \(U\) the real angle in turns differs from \(\chi\cdot y(s)\) by at most \(\epsilon\) up to an additive integer. Its oscillation is at most \(\|\chi\|\|u\|+2\epsilon\) by the affine product lift. Full circle coverage needs oscillation at least one. Therefore \(L(F,U)\ge(1-2\epsilon)W\).

For the rational trigonometric subclass, replace the correction factor \(\exp(2\pi iP)\) by
\[
          \left(\frac{1+i\pi P/N}{1-i\pi P/N}\right)^N.
\]
Its lifted correction in turns is \(N\arctan(\pi P/N)/\pi\), converging uniformly to \(P\) on the torus. It has no real poles and introduces no winding. The same limiting lower bound follows. This proves sharpness of the supremum.

## 6. When the worst map exists

Only \(W>D\) needs further analysis. If a shortest \(\chi\) admits an integer extension \(k\) annihilating \(w\), the uncorrected character attains \(W\).

Conversely, let \(L(F,U)=W>D\). The upper bound forces a circle coordinate with nonzero shortest \(\chi\). If \(w=0\), primitivity already gives the claim. Otherwise set \(z=\chi/\|\chi\|^2\), so \(\|z\|=W\). No length-\(W\) chord can have \(g\)-increment greater than one, since it could then be shortened while still covering the normalized circle. In particular
\[
                b(t,y+z)-b(t,y)\le0 .
\]
At fixed \(t\) this continuous difference has integral zero on the torus by translation invariance, so it vanishes everywhere.

For \(0<t<1\), fix the initial point \((t,y)\) and move the terminal point to
\[
          \big(t+s,\ y+z\sqrt{1-s^2\|w\|^2/W^2}\big)
\]
for sufficiently small signed \(s\). Length remains \(W\). The increment is at most one with equality at zero. Differentiation gives \(\partial_t g(t,y+z)=0\). Thus \(G\) is independent of \(t\) on the open strip and by analyticity on the full real parameter space.

Let \(K\) be the closure in the phase torus of \(\mathbb Rw\). Continuity gives invariance along \(K\) over each point of \(\phi+H\). For \(a\in H\cap K\) choose its representative \(A\in V\). Translation by \(A\) leaves \(G\) unchanged on the real parameter space and hence on the complex tube. Uniqueness of the normalized lift implies \(g(t,y+A)-g(t,y)\) is a constant integer. Iterating and using boundedness of \(b\) at fixed \(t\) gives \(\chi\cdot A\) equal to that integer. The character associated with \(\chi\) is therefore trivial on \(H\cap K\). It extends to \(H+K\) by taking the trivial character on \(K\), continuously by compactness and the quotient topology. This connected closed subgroup is a subtorus. Its lattice is primitive, so the character extends to an integer row \(k\) of the ambient torus. Triviality on \(\mathbb Rw\) gives \(k\cdot w=0\).

## 7. What the bound buys in the inverse problem

The quantity \(\max(D,W)\) is determined by a **given limiting phase set**. Neither the optical image alone nor the number of motors specifies its lattice. The bound therefore supplies no universal cutoff for blind inversion. It also gives no bound on how long a sequence of approximations may be before passing to the limit.

The factor two in the simpler \(2D\) bound cannot be decreased uniformly, even for the coupled optical family. With an axial centered beam and one rotating active wedge last, flat earlier slots, the exit point at the last wedge is on the axis. Refraction has constant nonzero deviation magnitude as the wedge turns, with strictly positive travel. On its phase circle the spot is a rotated fixed nonzero vector, requiring one full turn for coverage. The intrinsic phase diameter is half a turn. This is a sharpness proof for the class, independent of any measured pattern.

The [literature review](compression_review.md) discusses Han's related theorem about lifted level sets alongside the established rank-one lifting and lattice results. Priority for the combined formula, the ambient extension condition and the quantitative stability estimate remains open. The full analytic proof has had internal review only.
