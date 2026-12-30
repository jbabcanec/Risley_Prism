# Three independent optical angles and algebraic curves

[Uniform determinant check](rank_three.py) · [Two-angle companion](rank_two.py) · [Exact and numerical checks](test_rank_three.py)

**Research result.** For every three-active scanner in the December coupled model, the map from three independent wedge angles to the screen has rank two somewhere in its analytic continuation. The same conclusion holds on the full angular torus for two active wedges by the corresponding [two-angle computation](rank_two.py).

Consequently a line of three rationally independent rates **cannot draw even one positive-duration piece of an algebraic curve**. The conclusion holds for arbitrary initial phase, tilted and displaced source, free translation and a partial observed window. Only the observed portion needs strict travel. This is an exact statement about a curve. A finite pixel set lies on many algebraic curves, and no positive numerical error floor follows from testing a polynomial at a finite sample.

The last section treats triples with one rational relation and states precisely which generic conclusions carry over.

## The interval minor

Use angles in radians, transverse momentum \(q\), entrance position \(p\), transverse unit direction \(e\) of the face and \(t=e^\perp\). Denote wedge tangent by \(r\), index by \(n\), following air gap or final screen distance by \(G\), and the screen distance by \(d\). Write

\[
 h=\sqrt{n^2-\|q\|^2},\quad W=q/h,\quad I=h-r e\cdot q,
 \quad S=\sqrt{I^2-(1+r^2)(n^2-1)},\quad
 k=\frac{n^2-1}{I+S},\quad b=rk.
\]

The transmitted momentum has transverse part \(Q=q+b e\) and axial part \(z=h-k\). Define

\[
 D=1-r e\cdot W,\quad L=\frac{3+r e\cdot p}{D},\quad E=p+LW,\quad
 A=(G+3-L)/d,\quad B=W+r e .
\]

The next position is \(E+(G+3-L)Q/z\). The identities \(S=z-r e\cdot Q\) and \(W-Q/z=-k B/z\) follow by substitution. The [uniform physical bounds](../window_inverse_2026_12_22/extent.md) provide strict positive angular margins for every phase. In particular the spot formula extends analytically to all angles, even if a ray would leave the physical travel domain. The activation hypothesis \(r>0,n>1\) ensures \(b>0\).

Denote the derivative of momentum divided by the positive kick of the differentiated wedge by \(T\). The corresponding position derivative \(P\) is divided by that same kick and by \(d\). These are pointwise normalizations after differentiation. For a slope \(u/H\), where \(H=\sqrt{n^2-\|u\|^2}\), use

\[
 R(u,H,w)=\frac{w+(u\cdot w)u/H^2}{H}.
\]

For the local face angle the new derivatives are
\[
 T'=t+\frac{r(t\cdot q)}{S}e,\qquad
 P'=-\frac{t\cdot E}{zDd}B+A R(Q,z,T').
\]
Indeed \(dk=-k\,dI/S\), and \(D\,dL=r\,t\cdot E\) for a unit change in this angle.

For a derivative arriving from an earlier wedge set
\[
 V=P+(L/d)R(q,h,T),\qquad
 T'=T+\frac{b(B\cdot T)}{S}e,\qquad
 P'=V-\frac{b(e\cdot V)}{zD} B + A R(Q,z,T').
\]
This follows by differentiating \(D L=3+r e\cdot p\) and the outgoing position. Both recurrences cancel the possibly vanishing scales symbolically before any interval calculation.

Use one fixed phase tuple

\[
                 (e_1,e_2,e_3)=((-1,0),(1,0),(0,1)).
\]

Propagate the first face, then retain columns for faces two and three. Their determinant is enclosed by the [directed dyadic calculation](rank_three.py). At 96 bits the resulting interval, rounded outward, gives
\[
  0.21960039 <
  \frac{\det(\partial_{\phi_2}F,\partial_{\phi_3}F)}
       {b_2 b_3 d^2}
         <4.19550585 .
\]
One interval box suffices. It includes the full allowed slopes, all three indices, all geometric lengths and the full launch box. The initial position has components enclosed by \([-5,5]+6[-0.035,0.035]\), and the initial transverse momentum is enclosed componentwise by \([-0.035,0.035]\). The rational kick estimates are checked by **extent.radius(3)**. The test is an enclosure of the normalized minor. At a zero slope or zero contrast, the unnormalized column itself vanishes.

## What an exact geometric arc reveals

For constant angular rates \(v\), every map \(s\mapsto P(F(\phi+sv)+c)\), for polynomial \(P\) and translation \(c\), is real analytic on the full line by the preceding continuation. Vanishing on a positive-length interval forces vanishing on the full line. With rationally independent rates the phases are dense in the whole torus. One direct proof averages each nonconstant Fourier character over \([0,T]\). The average tends to zero since its angular frequency is a nonzero integer combination of the rates. Approximation by trigonometric polynomials gives convergence to Haar measure and hence density.

By continuity the polynomial would vanish on the full translated angular image. The nonzero minor gives a planar open set by the inverse function theorem. A polynomial vanishing on that set is identically zero. In contrast a single active wedge or commensurate rates trace a subset of an algebraic curve. The full cycle is a semialgebraic image of one circle by integer powers and the guarded algebraic Snell graph. It has dimension at most one, so a nonzero polynomial vanishes on it. The same polynomial contains every subarc. Stationary motion is included.

These statements distinguish certain ideal rate classes. They do not distinguish two from three noncommensurate active wedges by themselves.

## Three rates with one rational relation

Suppose the rational rank of \(v\) is two. Its orbit closure is a torus coset \(m\cdot\phi=c_0\bmod 2\pi\) for primitive \(m\in\mathbb Z^3\), by the same Fourier argument. Put \(J_i=\partial_{\phi_i}F\) and
\[
 U=(\det(J_2,J_3),\det(J_3,J_1),\det(J_1,J_2)).
\]
The restriction has rank two wherever \(m\cdot U\ne0\), since the area determinant on any basis of \(\ker m\) is proportional to this number.

**Every fixed relation and coset, generic hardware.** Choose \(k\) with \(m_k\ne0\). The projection of this coset onto the other two angles is surjective. Put those two angles at the quadrature configuration in the two-angle theorem and select an admissible phase for \(k\). At an auxiliary setting where only face \(k\) is flattened, \(J_k=0\), and the two remaining columns have nonzero determinant. Continuity allows small positive slope at \(k\) without losing the minor. Thus the analytic function \(m\cdot U\) at that fixed phase is nonzero for an open dense, full-measure set of static hardware in the connected interior of the prior. The exceptional set is contained in a proper analytic zero set. This argument holds for each fixed relation **and** coset. It supplies no unconditional conclusion about a special coset chosen after seeing the hardware.

**Generic fixed hardware, all sufficiently large relations and every coset.** For generic static hardware, the vectors \(U\) at the three phase tuples
\[
 (0,0,\pi/2),\quad (0,\pi/2,0),\quad (0,\pi/2,\pi)
\]
span \(\mathbb R^3\). To show this, take a centered axial source and three equal nonzero tangents \(\epsilon\) tending to zero, retaining fixed interior indices and distances. First-order propagation gives
\[
 F(\phi)=\epsilon\sum_j a_j e(\phi_j)+O(\epsilon^2),
 \qquad
 a_j=(n_j-1)\left(\sum_{\ell=j}^3 G_\ell+
                      \sum_{\ell=j+1}^3 3/n_\ell\right)>0 .
\]
This expansion also holds after phase differentiation, by analyticity. In the flat limit the linear momentum kicks are \(\epsilon(n_j-1)e_j\), while the unperturbed axial lengths supply the stated lever arms. Factoring out \(\epsilon^2\) and the nonzero column factors \(a_2 a_3,a_3 a_1,a_1 a_2\) from the three cofactor rows leaves respectively
\[
                  (1,-1,0),\quad(-1,0,1),\quad(1,0,1).
\]
Their determinant is nonzero. The exact three-row determinant therefore stays nonzero at some interior optical setting and hence generically by analyticity.

For any fixed hardware satisfying this determinant test, compactness of the unit sphere gives a uniform \(\gamma>0\) so that every unit vector has absolute scalar product at least \(\gamma\) with one of the three cofactor vectors. Every coset of a primitive relation \(m\) passes within distance \(\pi/\|m\|\) of **each** of these three phase points, by adjustment parallel to \(m\) using the nearest residue. Uniform continuity of \(U\) now supplies a finite norm beyond which every such coset has rank two somewhere. For an explicit bound, a Lipschitz majorant \(L_U\) in angle radians suffices for \(\|m\|>\pi L_U/\gamma\).

**At most finitely many exceptional cosets for generic hardware.** For each fixed primitive \(m\), the first argument with \(c_0=0\) gives a nonzero restriction somewhere on this coset for almost every hardware. Remove the countable union of these null exceptions and the preceding determinant exception. For such hardware, only finitely many \(m\) need consideration. For each, fix one phase \(\phi_0\) of its zero coset where \(m\cdot U\ne0\) and take \(w\in\mathbb Z^3\) with \(m\cdot w=1\). The periodic analytic function \(s\mapsto m\cdot U(\phi_0+s w)\) is not identically zero, so it has only finitely many zeros in one period. Every rank-deficient coset must be among those zeros. Thus for almost every static hardware there are at most finitely many exceptional relation-coset pairs among all rank-two triples. The argument does not establish that any exception exists.

Together these proofs yield a generic obstruction to exact algebraic arcs for rank-two triples, in addition to the universal obstruction for rank three. No windings were assumed or fitted to a particular drawing.
