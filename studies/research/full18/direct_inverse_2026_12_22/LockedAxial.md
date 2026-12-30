# Co-rotating second and third wedges under axial illumination

23 December 2026 · [Distinct-rate calculation and optical notation](Distinct.md) · [Angular bounds](../window_inverse_2026_12_22/extent.md)

**Theorem.** With three active wedges and axial launch in the December prior, the restriction to \(\theta_3-\theta_2=\text{constant}\) has rank two somewhere, for every phase offset and every launch displacement. Thus no relatively open part of that phase plane has thin image.

Use the variables of [the distinct-rate calculation](Distinct.md), now with \(l=m=1\). In particular \(u\) is common rotation and \(v\) is the second angle relative to the first, up to a fixed offset. It suffices to exclude a constant squared screen radius when the launch is centered. The last paragraph of [§4 there](Distinct.md#4-axial-launch-including-offset) uses only common rotation and the affine dependence on launch position. It therefore transfers this exclusion to arbitrary launch displacement. As before all complex continuations are tools for testing identities of analytic functions.

## 1. The two scales now coincide

Fix real \(u\). Put
\[
 \alpha=r_2^2,\quad \delta=r_3^2,\qquad
 s=\frac{a_3^+}{a_2^+}\ne0,\quad
 \tau=\frac{\delta}{s}=\alpha\bar s,\quad
 H=\frac{s-\tau}{2},\quad J=\frac{s+\tau}{2}.
\]
These are constants along the complexified second angle. Here \(a_3^-=\tau/a_2^+\). For centered axial launch \(q_1\ne0\), \(p_1=G q_1/z_1\), and
\[
 K=h_2G/z_1,\quad M=3+G+K,\quad N=G-3-K,\quad
 B=K-G,\quad C=6+G+K,\quad L=C-B=6+2G .
\]
The [first-kick bound](../window_inverse_2026_12_22/extent.md) gives \(z_1\ge0.971\) and \(h_2/z_1<1.58\). Hence \(0<B<9<d\), \(L\le36\), and \(0<\alpha,\delta<0.106\).

Continue as in [§§1–2 of the distinct-rate proof](Distinct.md) to \(A=a_2^+\to\infty\), the large second kick and \(h_3/z_2\to+1\). The calculation there through the second wedge did not use the third rate. In coordinates scaled by \((A^{-1},A)\) we get
\[
 \left(\frac{p_2^+}{A},Ap_2^-\right)\to(-M,N),\qquad
 \left(\frac{W_3^+}{A},AW_3^-\right)\to(-1,1),\qquad
 \left(\frac{a_3^+}{A},Aa_3^-\right)=(s,\tau).
\]
In particular \(D_3=I_3/h_3\to1-H\) and
\[
 3+a_3\cdot p_2\ \longrightarrow\ B_0=3+GH-(3+K)J .
\]
An exact form of the last flight, obtained by subtracting the incoming glass slope from the outgoing air slope, is
\[
 F=p_2+T W_3+
       (T D_3-3-a_3\cdot p_2)
       \frac{\kappa_3}{z_3 D_3}(a_3+W_3),\qquad T=3+d .
 \tag{1}
\]
We will contradict the assumption that \(F^+F^-\) is a nonnegative constant, an identity that must persist on every accessible branch.

## 2. Real ratios for which both final roots are accessible

Suppose \(s\) is real and either \(s<0\) or \(0<s\le1\). Then \(a_3=s a_2\) in both components. We claim that the third kick discriminant
\[
 \mathcal D=I_3^2-(1+\delta)(n_3^2-1)
\]
has a zero of odd order on the connected curve of the second kick and the third glass root from [§1 of the distinct-rate proof](Distinct.md). Thus adjoining the final kick is a connected quadratic cover, so both choices at the chosen end are accessible.

Use \(\kappa=\kappa_2\) as a varying real parameter and take \(h_3=\sqrt{n_3^2-1+(h_2-\kappa)^2}>0\). The second kick equation gives
\[
 I_2=\frac{(1+\alpha)\kappa+(n_2^2-1)/\kappa}{2},\qquad
 I_3=h_3-s\left(h_2-\frac{1-\alpha}{2}\kappa-
                       \frac{n_2^2-1}{2\kappa}\right).
\]
The parentheses equal \(a_2\cdot q_2\). For real \(s\) these functions no longer depend on which angular preimage is chosen.

* If \(s<0\), then \(I_3\to-\infty\) as \(\kappa\downarrow0\). At the minimum positive physical second kick, \(I_3>\sqrt{(1+\delta)(n_3^2-1)}\) by the angular margins. Between zero and that minimum, \(I_2\) exceeds its entire physical angular range. Indeed the smaller positive kick is a decreasing function of \(I_2\) and the inversion formula for \(I_2\) decreases up to that minimum.
* If \(0<s\le1\), then \(I_3\to-\infty\) as \(\kappa\uparrow0\) from below and \(I_3\to+\infty\) as \(\kappa\to-\infty\), since \(1-s(1-\alpha)/2>0\). On this interval \(I_2<0\).

In either case \(\mathcal D\) passes from a positive value to a negative one before or at a point where \(I_3=0\). A sign-changing zero has odd order. The only critical incidence values for the second angle are the two endpoints of the physical angular incidence range. They are avoided on the open intervals just used. Thus the angular exponential is locally analytic in \(\kappa\) there by the incidence equation, and \(h_3\) is unramified. The odd order persists on the stated curve, proving the claim.

## 3. The case \(H\ne1\)

Now \(I_3\) diverges in modulus. On a small final kick branch the last term in (1) vanishes in the scaled coordinates, so
\[
                F^+F^-\longrightarrow -(C+d)(d-B)<0 .
\]
By §2 this already excludes every real \(s\le1\) in this case, since \(s\ne0\).

For a nonreal \(s\) or a real \(s>1\), we also test the large third kick. Here \(s\ne1,\ \tau\ne-1\), and
\[
     \frac{\kappa_3}{z_3D_3}\longrightarrow
      \frac{2}{1+\delta-2(1-H)}
      =\frac{2}{(s-1)(1+\tau)} .
\]
Insert this in (1) and use \(2(T(1-H)-B_0)=2d-(d-B)s+(d+C)\tau\). The limits of the two scaled screen coordinates are
\[
 \frac{d-C-(d-B)s}{1+\tau},\qquad
 \frac{d+B+(d+C)\tau}{s-1}.
\]
Their product is
\[
 -\left(d-B-\frac{L}{1-s}\right)
  \left(d+B+\frac{L\tau}{1+\tau}\right).
 \tag{2}
\]
For real \(s>1\), both parentheses are positive, excluding that case.

For nonreal \(s=x+iy\), the imaginary part of (2) equals
\[
 \frac{L y}{|1-s|^2|1+\tau|^2}
 \left((d+B)(1+\alpha\delta)+(d-B)(\alpha+\delta)
         +L\alpha(\delta-1)+(4B+2L)\alpha x\right).
\]
This follows by multiplying each parenthesis by the conjugate of its denominator and using \(\tau=\alpha\bar s\), \(\alpha|s|^2=\delta\). The bracket is strictly positive. In fact \(|\alpha x|\le\sqrt{\alpha\delta}<0.106\), so the bracket exceeds \(20-(36+108)\cdot0.106>0\). Thus the product is nonreal. Neither possible final kick can preserve a nonnegative constant squared radius.

## 4. The exceptional incidence \(H=1\)

The relation \(s-\tau=2\) forces \(s\) real since \(\tau=\alpha\bar s\). We have
\[
 s=\frac{2}{1-\alpha}>2,\quad
 J=s-1,\quad 1+\delta=(1-s)^2 .
\]
To obtain the first identity, use \(\tau=\alpha s\) for real \(s\). The expression for \(I_3\) in §2 and the choice \(h_3/z_2\to1\) give
\[
 I_3\longrightarrow h_2(1-s)
\]
because \(h_3=z_2+o(1)=h_2-\kappa_2+o(1)\) and the diverging terms cancel. Each final kick has a finite limiting value \(k\) satisfying
\[
 (1-s)^2 k^2-2h_2(1-s)k+n_3^2-1=0.
\]
Use \(z_3 D_3=(z_3/h_3)I_3\to h_2(1-s)\) in (1). The limiting scaled coordinates are
\[
    X=-(C+d)+\lambda,\qquad Y=d-B+\lambda,\qquad
    \lambda=B_0 k/h_2
          =\mu\left(1\pm\sqrt{1-(n_3^2-1)/h_2^2}\right),
 \quad
    \mu=\frac{B_0}{1-s}=3+K-\frac{3+G}{s-1}.
\]
Here \(0<B<\mu<3+K=(C+B)/2\). If \(\lambda\) is real, then \(0<\lambda<2\mu<C+B<C+d\), making \(XY<0\). If it is nonreal, then \(\operatorname{Im}(XY)=(2\mu-C-B)\operatorname{Im}\lambda\ne0\). Both alternatives are impossible. This completes the centered proof and hence the theorem by the displacement argument above.

This is a written proof using the analytic continuation of the coupled Snell equations.
