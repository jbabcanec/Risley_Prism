# Two co-rotating wedges followed by one independent wedge

23 December 2026 · [Nonzero angular columns](Nonvanishing.md) · [One-stage geometry](../passive_uniqueness_2026_12_13/optical_rigidity.md) · [Angular bounds](../window_inverse_2026_12_22/extent.md)

**Theorem.** In the [December prior](../proof_search_2026_12_03/TARGET.md), suppose all three slots are active. On every plane \(\phi_2-\phi_1=\delta\bmod 2\pi\), with the third angle free, the analytically extended screen map has rank two somewhere. The image of any relatively open subset of that plane has interior. This holds for every phase offset, including opposite first and second faces, for arbitrary permitted source tilt and offset, and with either travel convention.

## 1. A finite set of directions at infinity

Write \(\alpha=\phi_1\) and \(\theta=\phi_3\). Suppose that the area determinant in these coordinates vanishes on an open patch. By analyticity it vanishes on the whole torus. Every \(\theta\)-circle has nonzero velocity by the [angular-column theorem](Nonvanishing.md). Fix one such circle. Its coordinates are algebraic functions of the rotor variable \(x=\exp(i\theta)\), so some nonzero polynomial \(P(X,Y)\) vanishes on its image. By the constant rank theorem its local arcs contain relative neighborhoods in the local image of the two-parameter map. It follows that \(P\) vanishes on the image of an open patch and hence on the entire angular image. Absorb any camera translation into \(P\).

The highest homogeneous part of this **same** polynomial has only finitely many zeros on the complex projective line. If on any algebraic continuation of a \(\theta\)-circle the spot is \(c+\lambda v\), with \(c\) bounded, \(|\lambda|\to\infty\) and \(v\) tending to a nonzero vector, then the limiting direction \([v]\) must be one such zero. To see this, divide the polynomial identity by \(\lambda^{\deg P}\) and pass to the limit. We next show that these finitely many directions suffice to determine the incoming momentum up to finitely many choices.

## 2. The last slot reveals its incident momentum

Fix \(\alpha\). Write \(p,q\) for the entrance position and transverse air momentum at slot 3, \(n>1\) for its index, \(r>0\) for its tangent, and \(d\) for the screen distance. All complexified dot products in this proof are bilinear. Put \(s=|q|\) for the real incident norm, \(h=\sqrt{n^2-s^2}\), \(W=q/h\), \(u=r(\cos\theta,\sin\theta)\), and

\[
 I=h-u\cdot q,\quad S^2=I^2-(1+r^2)(n^2-1),\quad
 k=\frac{I-S}{1+r^2},\qquad z=h-k .
\]

The [one-stage formula](../passive_uniqueness_2026_12_13/optical_rigidity.md) is

\[
 c=p+(3+d)W,\qquad
 Y=c+\frac{d-u\cdot c}{1-u\cdot W}
           \left(\frac h z-1\right)(W+u).
 \tag{1}
\]

For \(s=0\) the incoming momentum is already known. Assume \(s>0\) and use the orthonormal axes \(e=q/s\), \(t=e^\perp\). On the complex rotor \(I\) is a constant plus nonzero opposite first powers of \(x\). Both levels \(\pm\sqrt{(1+r^2)(n^2-1)}\) are outside its real angular range \([h-rs,h+rs]\), by strict positivity of \(I,S\) on the physical branch. Each level therefore gives two simple nonzero roots, and the two pairs are disjoint. Thus \(S^2\) is not a square in \(\mathbb C(x)\). The identity \(P(Y)=0\) on the physical germ is an identity in this quadratic function field, valid on both sheets wherever defined. In particular we may use complex rotor values and either root sign. The pole tests below make no assertion about travel at those values.

### Case 1. The entrance misses \(-3W\)

If \(p\ne-3W\), take \(I=0\), so

\[
 u=(h/s)e\ \pm\ i\sqrt{h^2/s^2-r^2}\ t .
\]

Both rotors are finite and nonzero since \(u\cdot u=r^2>0\). Here \(S\) and \(k\) are nonzero purely imaginary numbers and \(z\ne0\). The numerator \(d-u\cdot c\) cannot vanish at either rotor. Indeed \(c\) is real, so vanishing would first imply \(t\cdot c=0\) and then \(c=dW\), contrary to the case hypothesis. Hence (1) has a pole of direction

\[
 [q+h u]=[e\pm i\mu t],\qquad
 \mu=\frac{h\sqrt{h^2-r^2s^2}}{n^2}\in(0,1).
\]

The projective direction determines \(\mu\) and the real axis \(e\) up to sign. In detail, for a representative \(v=e\pm i\mu t\) the ratio of the larger to the smaller of \(|v_x+i v_y|,|v_x-i v_y|\) is \((1+\mu)/(1-\mu)\), independent of complex rescaling. The real symmetric matrix \(\operatorname{Re}(v\bar v^\top)=ee^\top+\mu^2 tt^\top\) is determined up to positive scale, with principal axis \(e\). As \(s\) increases both positive factors of \(\mu\) decrease strictly. Thus the finite direction set allows only finitely many \(q\) in this case.

### Case 2. The entrance equals \(-3W\)

Now the first scalar quotient in (1) cancels to \(d\). Instead select a rotor for which \(k=h\), or \(z=0\). Substitution into \((1+r^2)k^2-2Ik+n^2-1=0\) is equivalent to

\[
 u\cdot q=\frac{1-s^2-r^2h^2}{2h}.
\]

Since \(s+rh\le .445+.325\cdot1.55<1\), this is strictly larger than \(rs\). There are two finite nonzero complex rotors, and \(k=h\) is a root on the algebraic curve at each. Near this value \(z\) tends to zero on the selected branch and is not identically zero, since \(I\) varies. The second scalar factor of (1) gives a pole. Its direction is \([Q]\), where

\[
 Q=q+h u,\quad Q\cdot Q=1,\quad
 Q=a e\ \pm\ i\sqrt{a^2-1}\ t,\qquad
 a=\frac{1+s^2-r^2h^2}{2s}>1.
\]

There are at most two representatives with bilinear square one in any projective direction. Their real parts give \(a e\), hence determine \(a,e\) up to the sign of the axis. Finally \(s\) satisfies the nontrivial quadratic
\((1+r^2)s^2-2as+1-r^2 n^2=0\).
Again only finitely many \(q\) are possible.

The continuous function \(\alpha\mapsto q(\alpha)\) therefore has finite range on a connected circle and is constant. This argument covers transitions between the two pole tests and through zero momentum.

## 3. The entrance position must also be constant

With \(q\) fixed, differentiation in \(\alpha\) gives \(\partial_\alpha Y=A^{-\top}\partial_\alpha p\), where
\(A=\mathrm{Id}+(rk/S)(u/r)(W+u)^\top\).
This follows from the same [transport identity](Nonvanishing.md) used in the angular-column theorem. Its symmetric part is positive definite throughout the real angular torus by equation (2) there. Hence \(v\cdot A^{-\top}v>0\) for \(v\ne0\), by writing \(v=A^\top w\). If \(\partial_\alpha p\ne0\) at some fixed \(\alpha\), the corresponding \(\theta\)-loop of \(\partial_\alpha Y\) is nowhere zero and its direction is homotopic to a constant. But \(\partial_\theta Y\) is nowhere zero and its direction has degree one. Collinear nowhere-zero loops have equal degree, since the sign between their unit directions is constant. This contradicts the vanishing area determinant. Thus \(p\) too is constant.

## 4. Two active co-rotating wedges cannot leave both quantities constant

Write \(p_0,q_0\) for the initial entrance state and \(p_1,q_1\) for the second entrance. The two strictly positive kicks \(b_i\) obey
\(q-q_0=b_1 e_1+b_2 e_2\), where \(e_1,e_2\) co-rotate. If the vector on the left is constant, turning the two directions by \(\pi\) and adding the two equations gives a positive combination of \(e_1,e_2\) equal to zero after moving terms to one side. Hence \(e_2=-e_1\). A fixed vector parallel to every rotating \(e_1\) must vanish, so \(q=q_0\) and \(b_1=b_2\).

The exact flights then give

\[
 p-p_0=
 \left(\frac{L_1}{h_1}+\frac{3+G-L_2}{z_2}\right)q_0
 +\left(\frac{3+G-L_1}{z_1}+\frac{L_2}{h_2}\right)q_1,
 \qquad q_1=q_0+b_1 e_1 ,
\]

with \(G\) the common gap. For \(q_0\ne0\), evaluating first at \(e_1\) parallel to \(q_0\) shows a constant \(p-p_0\) must be parallel to \(q_0\). For \(q_0=0\) it would have to vanish, since it would lie on every rotating line.

Choose \(e_1\perp q_0\) with \(e_1\cdot p_0\le0\), also possible for \(q_0=0\). Now \(e_1\cdot E_1=e_1\cdot p_0\le0\), so \(3+G-L_1=G-u_1\cdot E_1>0\). Moreover

\[
 e_1\cdot p_1
 \le (15+.325\cdot7.4)\,\frac{.238}{.971}<\frac{3}{.325}.
\]

It follows that \(3+u_2\cdot p_1=3-r_2 e_1\cdot p_1>0\) and \(L_2>0\). The coefficient of \(q_1\) in the flight formula is strictly positive. Hence \(e_1\cdot(p-p_0)>0\), contradicting both possibilities. This completes the rank proof.
