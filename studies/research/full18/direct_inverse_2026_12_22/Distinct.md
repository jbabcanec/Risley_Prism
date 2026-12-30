# Rank on a phase plane with common rotation and three distinct rates

23 December 2026 · [December optics](inverse_theorem.md) · [Full-torus rank](../geometric_inverse_2026_12_22/rank_three.md) · [Angular bounds](../window_inverse_2026_12_22/extent.md)

**Theorem.** In the December three-slot model, suppose all three wedges are active. On every translated rational phase plane containing the common rotation direction and a direction with three distinct coordinates, the analytically continued screen map has differential rank two somewhere. Thus no two-dimensional open patch of such a plane has thin image. This includes arbitrary launch tilt and displacement in the prior.

The statement uses analytic continuation of the screen, including across signs of axial travel. Any rank bound on an open patch with physical travel would propagate to the whole real plane by analyticity. No ray on a complex continuation is treated as a physical ray.

We use angles in radians. Fix the optical order as given. Subtracting common rotation from the second generator, rescaling it and changing its sign if needed gives the phase variables
\[
 \theta_1=u,\qquad \theta_2=u+\beta+mv,\qquad
 \theta_3=u+\gamma+lv,\qquad
 m,l\in\mathbb Z,\quad m>0,\quad l\ne0,m.
\]
The constants \(\beta,\gamma\) are arbitrary. Let \(G\) be the common air gap after the first and second wedges, \(d\) the final screen distance, and \(T=3+d\). Omit the constant camera translation.

## 1. Algebraic continuation of a single kick

For a vector \(x\) use coordinates \(x^\pm=x_1\pm i x_2\), so that
\(x\cdot y=(x^+ y^-+x^- y^+)/2\). On complex continuation these two coordinates need not be conjugate. Write \(a_j^\pm=r_j e^{\pm i\theta_j}\), with \(r_j>0\) the tangent of wedge \(j\), \(n_j>1\) its glass index. Write \(p_{j-1},q_{j-1}\) for the entrance position and incoming transverse momentum. In particular \(p_0\) includes the initial flight from the source to slot one. The formulas [for the coupled ray](../window_inverse_2026_12_22/theory.md) are
\[
\begin{aligned}
 h_j^2 &= n_j^2-q_{j-1}\cdot q_{j-1},&
 W_j &=q_{j-1}/h_j,& I_j&=h_j-a_j\cdot q_{j-1},\\
 (1+r_j^2)\kappa_j^2-2I_j\kappa_j+n_j^2-1&=0,&
 z_j&=h_j-\kappa_j,& q_j&=q_{j-1}+\kappa_j a_j,\\
 L_j &=\frac{3+a_j\cdot p_{j-1}}{1-a_j\cdot W_j},&
 E_j&=p_{j-1}+L_jW_j,&
 p_j&=E_j+(3+G_j-L_j)q_j/z_j .
\end{aligned}
\]
Here \(G_1=G_2=G,\ G_3=d\) and the screen is \(F=p_3\). In particular \(a_j\cdot E_j=L_j-3\) and \(q_j\cdot q_j+z_j^2=1\). The physical branch takes the positive glass roots and the smaller kick roots. All operations extend algebraically in the phase exponentials.

We will use a simple fact about consecutive radicals. Fix an incoming **real nonzero** transverse momentum \(q\) in the allowed range at wedge \(j\), and vary just its angle with \(e^{i\theta_j}=C Z^k\), \(C\ne0\), \(k\) a nonzero integer. Here \(h_j=h\) is fixed. Both kick roots belong to the continuation of the physical germ. Indeed the discriminant
\[
 I_j^2-(1+r_j^2)(n_j^2-1)
\]
has simple zeros on \(\mathbb C^\times\). The two finite critical values of the Laurent expression for \(I_j\) are \(h\pm r_j\|q\|\), both strictly greater than \(\sqrt{(1+r_j^2)(n_j^2-1)}\) by the uniform angular margins. Each of the two opposite discriminant levels therefore has only simple preimages, so the discriminant is not a rational square. Equivalently continuation around a simple zero exchanges the roots.

For a following active wedge \(j+1\), the next glass radical
\[
 h_{j+1}^2=n_{j+1}^2-1+z_j^2
\]
also has two sheets over this connected kick curve. To verify it, prescribe \(z_j=i\sqrt{n_{j+1}^2-1}\) and put \(\kappa=h-z_j\). The required incidence is
\[
 I_j=\frac12\left((1+r_j^2)\kappa+\frac{n_j^2-1}{\kappa}\right).
\]
It is nonreal because \(\operatorname{Im}\kappa\ne0\) and \(|\kappa|^2>h^2>n_j^2-1\). Its derivative with respect to \(\kappa\) is nonzero. This value has a preimage where \(I_j\) is a local coordinate in \(Z\), so \(z_j\) is a local coordinate on the kick curve there. The next glass radicand has a simple zero and cannot be a square in the kick function field.

In particular, when using these facts at wedge two we may approach \(Z=\infty\) on its large kick branch with either sign of \(h_3/z_2\). Further adjoining \(\kappa_3\) does not lose either choice. In function-field terms any extension obtained by adjoining a root has a place over each place of the base curve. Equivalently remove the finitely many branch values and poles on the connected algebraic curve and continue along paths, lifting each path from the initial third root. At least one third root is accessible at each chosen end. The proof below never requires freedom to prescribe that last root.

## 2. Two possible limits for the product of screen coordinates

Fix real \(u\) for which \(q_1\ne0\), and take \(Z=e^{iv}\). In this section \(p_1,q_1,h_2\) are fixed, while the last two angles vary. Define
\[
 K=\frac{h_2 p_1^-}{q_1^-},\qquad M=3+G+K,\qquad N=G-3-K.
\]
We compute all limits needed along the large second kick from §1. Put \(A=a_2^+=r_2 e^{i(u+\beta)} Z^m\), so \(a_2^-=r_2^2/A\). As \(Z\to\infty\) the incidence is asymptotic to \(-q_1^- A/2\). Therefore
\[
 \kappa_2\sim-\frac{q_1^- A}{1+r_2^2},\quad
 z_2\sim\frac{q_1^- A}{1+r_2^2},\quad
 \frac{q_2^+}{z_2}\sim-A,\quad
 \frac{q_2^-}{z_2}\sim\frac1A.
\]
For the last identity use \(q_2^-=q_1^-+\kappa_2 r_2^2/A\to q_1^-/(1+r_2^2)\). Also \(L_2\to-K\), \(E_2^+=O(1)\), and the tilted-plane equation gives \(E_2^-=(-2K-6+o(1))/A\). Hence
\[
 p_2^+=(-M+o(1))A,\qquad
 p_2^-=(N+o(1))/A .
\]
Choose a continuation with \(h_3/z_2\to\sigma\in\{1,-1\}\). For compact notation define a sign \(s\), a scale \(J\), and constants \(b,c_0\) by

| Condition | \(s\) | \(J\) | \(b\) | \(c_0\) |
|---|---|---|---|---|
| \(l>m\) | \(+\) | \(-\sigma A\) | \(\sigma N\) | \(\sigma M\) |
| \(l<m\) | \(-\) | \(\sigma/A\) | \(\sigma M\) | \(\sigma N\) |

Write \(B=a_3^s\), so that \(a_3^{-s}=r_3^2/B\). The decisive separation is \(|B/J|\to\infty\), including when \(0<l<m\) and both scales tend to zero. We have
\[
 W_3^s=(1+o(1))J,\quad W_3^{-s}=(-1+o(1))/J,\quad
 p_2^s=(c_0+o(1))J,\quad p_2^{-s}=(-b+o(1))/J .
\]
Consequently \(I_3/h_3\sim B/(2J)\), \(|I_3|\to\infty\), and \(L_3\to-b\). Also \(E_3^s=O(J)\), and again the tilted-plane equation gives \(E_3^{-s}=(-2b-6+o(1))/B\).

**Small third kick.** If \(\kappa_3\sim(n_3^2-1)/(2I_3)\), use
\[
       q_3/z_3-W_3=(\kappa_3/z_3)(a_3+W_3).
\]
The two errors in components \(s,-s\) are \(o(J)\) and \(o(1/J)\), respectively, since \(\kappa_3/z_3=O(J/(B h_3^2))\). Adding the glass and air flights yields
\[
 F^s=(c_0+T+o(1))J,\qquad
 F^{-s}=(-b-T+o(1))/J,\qquad
 F^+F^-\longrightarrow -(M+\sigma T)(N+\sigma T).
 \tag{1}
\]

**Large third kick.** Otherwise \(\kappa_3\sim 2I_3/(1+r_3^2)\) and \(\kappa_3/h_3\sim B/((1+r_3^2)J)\). Thus \(q_3^s/z_3\sim-B\) and \(q_3^{-s}/z_3\sim1/B\). In the latter component the terms from the incoming momentum and the kick have coefficients \(1+r_3^2\) and \(-r_3^2\), respectively. It follows that
\[
 F^s=(-T-b+o(1))B,\qquad
 F^{-s}=(T-b-6+o(1))/B,\qquad
 F^+F^-\longrightarrow (3+b)^2-d^2 .
 \tag{2}
\]
These product limits remain valid when a displayed leading coefficient vanishes. For a nonzero product limit, one screen coordinate diverges in modulus and the other tends to zero, because \(J\) tends to zero or infinity in modulus and so does \(B\) by \(l\ne0\).

## 3. Nonzero launch tilt

Suppose \(q_0\ne0\). We show that \(K\) above varies nontrivially with \(u\). Apply §1 at wedge one with \(e^{iu}\) the variable. The first kick generates a connected algebraic curve over that variable. Both \(p_1\) and \(q_1\) are rational on that curve, whereas \(h_2\) is not. The vector \(q_1=q_0+\kappa_1a_1\) is nonzero except possibly at isolated real angles. Also \(p_1\) cannot vanish identically. In fact
\[
 p_1=c_1+(3+G-L_1)\frac{\kappa_1}{z_1}(a_1+W_1),
 \qquad c_1=p_0+(3+G)W_1.
\]
If \(p_1\) vanished identically on real angles, the varying directions of \(a_1+W_1\) would force \(c_1=0\). Then \(3+G-L_1=G/(1-a_1\cdot W_1)>0\), a contradiction. Thus \(p_1^-\) is not identically zero either. A constant nonzero \(K\) would express \(h_2=K q_1^-/p_1^-\) on the first kick curve, contradicting the simple zero from §1. A zero constant is also impossible. Therefore \(K(u)\) assumes infinitely many values on every real open interval avoiding its poles.

Now suppose the differential rank is at most one everywhere. The analytically continued real torus image then lies on an algebraic curve. For a direct proof, if the image is nonconstant choose a point with a nonzero derivative in one of the two generators. Its one-generator image satisfies a nonzero polynomial equation because both coordinates are algebraic over one phase exponential. The rank theorem and the nonzero derivative put a whole neighborhood of the two-parameter image on that same arc. Analytic continuation propagates the equation to the whole torus. A constant image also has a polynomial equation. After the invertible complex linear coordinate change this gives
\[
               H(F^+,F^-)=0,\qquad
               H(X,Y)=\sum_{i,j}h_{ij}X^iY^j\ne0 .
\]
This identity continues on every branch reached from the physical germ with fixed \(u\).

For a fixed polynomial \(H\), the finite limits of \(XY\) at ends where \(|X|\to\infty\) belong to a finite set. Put \(k=\max_{h_{ij}\ne0}(i-j)\), divide the equation by \(X^k\) and take the limit. The resulting polynomial \(\sum_{i-j=k} h_{ij}(XY)^j\) is nonzero. The same holds with the coordinates exchanged. Include zero among the allowed product limits to cover all leading cancellations.

By (1)–(2), for each admissible \(u\) at least one of finitely many **nonconstant quadratic polynomials in \(K(u)\)** must take a value in that finite set. This is impossible for infinitely many distinct values of \(K\). It proves the theorem for nonzero launch tilt.

## 4. Axial launch, including offset

First set \(q_0=p_0=0\). By rotation equivariance the real screen in complex notation is \(e^{iu} f(v)\). We show that \(|f|^2\) cannot be constant. A constant value would be nonnegative and the identity \(F^+F^-=|f|^2\) would persist on all branches in §2.

Here \(q_1=\kappa_1 a_1\ne0\) and \(p_1=G q_1/z_1\). Define
\[
 U_0=G(1+h_2/z_1),\qquad V_0=G(h_2/z_1-1).
\]
Then \(M=3+U_0,\ N=-3-V_0\), and \(0<V_0<U_0\). The [uniform first-kick bound](../window_inverse_2026_12_22/extent.md) gives \(z_1\ge0.971\). Since \(h_2^2=z_1^2+n_2^2-1\), the prior \(n_2\le1.55,\ G\le15,\ d\ge20\) gives \(h_2/z_1<1.58\) and \(V_0<9<d\).

Take \(\sigma=+1\). The limit (1) is \(-(6+U_0+d)(d-V_0)<0\), impossible. For \(l>m\), (2) is \(V_0^2-d^2<0\), also impossible. For \(l<m\), the only remaining possibility on this sheet is the value \((6+U_0)^2-d^2\) from (2). Now take \(\sigma=-1\), accessible by §1. The two possible limits are
\[
       (U_0-d)(6+V_0+d),\qquad U_0^2-d^2 .
\]
The second is strictly less than \((6+U_0)^2-d^2\). If \(U_0<d\), the first is negative. If \(U_0\ge d\), the first is strictly less than \((6+U_0-d)(6+U_0+d)\) since \(V_0<U_0\). Thus no nonnegative constant is compatible with both sheets.

Finally allow arbitrary \(p_0\) with \(q_0=0\). At fixed angles the screen depends affinely over the reals on the incoming position, as seen directly from the flight equations. In the co-rotating frame the incoming position is \(e^{-iu}p_0\). A real-linear complex-plane map is the sum of a complex multiple of its argument and one of its conjugate. Rotating the result back gives
\[
 F^+(u,v)=A_0(v)+f(v)e^{iu}+B_0(v)e^{2iu},
\]
with the **same** centered term \(f\) as before and real-analytic coefficient functions. On real angles \(F^-\) is its conjugate. Rank at most one forces
\(F_u^+F_v^--F_u^-F_v^+=0\).
The coefficients of powers \(2,1,0\) of \(e^{iu}\), respectively, give
\[
 B_0\overline{A_0}'=0,\qquad
 f\overline{A_0}'+2B_0\bar f'+\bar f B_0'=0,\qquad
 (|f|^2+2|B_0|^2)'=0.
\]
If \(B_0\equiv0\), the last identity already makes \(|f|^2\) constant. Otherwise analyticity forces \(A_0\) constant, and the middle identity gives \((B_0\bar f^2)'=0\). Thus \(x=|f|^2\) and \(y=|B_0|^2\) satisfy \(x+2y=C_1,\ yx^2=C_2\) for constants \(C_1,C_2\). The cubic \((C_1-x)x^2=2C_2\) has finitely many roots, forcing \(x\) constant by continuity. Both cases contradict the centered result.

This proves the stated rank obstruction for all three distinct rates. The proof is written mathematics. The hypothesis on the rates is essential to the separation of scales used here, and no assertion about the repeated-rate cases follows from these asymptotics alone.
