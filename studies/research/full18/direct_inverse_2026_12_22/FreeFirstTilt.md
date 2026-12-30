# A free first wedge and a co-rotating downstream pair

23 December 2026 · [Three distinct rates and continuation lemmas](Distinct.md) · [Physical parameter ranges](../proof_search_2026_12_03/TARGET.md)

**Theorem.** Assume three active slots in the December model and a nonzero launch tilt. On every phase plane with the last two angles differing by a fixed offset and with the first angle independent of them, the screen has rank two somewhere. No relatively open portion of this plane can have thin image.

Use the notation and kick continuation in [Distinct.md, §§1–3](Distinct.md). Here \(l=m=1\), so at fixed first angle \(u\) with \(q_1\ne0\) we vary the two downstream angles together. Write \(A=a_2^+\), and \(s=a_3^+/A\), a nonzero complex constant independent of both variables. We use the large second kick as \(A\) tends to infinity. The §1 continuation provides either sign \(\sigma\) for \(h_3/z_2\), with at least one third kick available on each of these two sheets.

For each vector use rescaled coordinates \((v^+/A,Av^-)\). These preserve the complex bilinear Euclidean product. Put
\[
 e=(1,1),\quad w=(-1,1),\quad
 e^2=1,\quad w^2=-1,\quad e\cdot w=0 .
\]
By the large second-kick expansions, in these coordinates
\[
 p_2\to P=G w+x e,\qquad x=-3-K,\quad K=h_2p_1^-/q_1^-,
 \qquad W_3\to W=\sigma w .
\]
The third wedge vector is now constant,
\[
 b=(s,t)=\mu e-\nu w,\qquad
 t=r_3^2/s,\quad \mu=(s+t)/2,\quad \nu=(s-t)/2 .
\]
Choose \(\sigma\) with \(\sigma\operatorname{Re}\nu\le0\). The two denominators
\[
 D=1-\sigma\nu,\qquad J=r_3^2-1+2\sigma\nu=(W+b)^2
\]
are nonzero, since \(\operatorname{Re}D\ge1\) and \(\operatorname{Re}J\le r_3^2-1<0\). Consequently \(I_3/h_3\to D\) and \(L_3\to(3+b\cdot P)/D\).

Dividing the kick quadratic by \(h_3^2\) shows that \(\kappa_3/h_3\) tends to one of the distinct roots \(0\) and \(\lambda=2D/(1+r_3^2)\). For the zero root the last air slope tends to \(W\). The limiting screen vector is \(P+TW\), where \(T=3+d\), with squared norm
\[
                        x^2-(G+\sigma T)^2 .
\]
For the other root, \(1-\lambda=J/(1+r_3^2)\ne0\), and the limiting slope is \(V=(W+\lambda b)/(1-\lambda)\). The limiting screen vector is
\[
 P+TV+\frac{3+b\cdot P}{D}(W-V)
 = P+TW+\frac{2}{J}\big(DT-3-b\cdot P\big)(W+b).
\]
Its coefficient of \(x\) is
\[
 e-2\frac{e\cdot(W+b)}{(W+b)^2}(W+b).
\]
This is a reflection of \(e\) for the bilinear product, so its square is exactly one. Hence **both candidate limits of \(F^+F^-\) are monic quadratics in \(x\)**. Their coefficients depend only on the apparatus, offset and chosen sign. They are independent of \(u\).

If the real screen had rank at most one on an open piece of the plane, analyticity would give that rank bound everywhere. The algebraic-curve argument of [Distinct.md, §3](Distinct.md) gives a fixed nonzero polynomial relation in \(F^+,F^-\). Any nonzero limiting product above forces \(|F^+|\to\infty\) since both limiting rescaled coordinates are then nonzero. Thus that same section's highest-exponent argument puts all possible product limits in a finite set after adjoining zero. A pair of monic quadratics has only finitely many preimages of a finite set. This contradicts the infinitely many values of \(K\) proved there for nonzero launch tilt.

The argument is written mathematics. Complex phases are used only to test an identity on the real plane.
