# A free middle prism with the outer two rotating together

23 December 2026 · [Notation and continuation](Distinct.md) · [Physical model](inverse_theorem.md)

**Claim.** For three active slots, the screen has rank two somewhere on every phase plane with fixed relative angle between slots one and three and a free second angle. This is a written proof.

Use §§1–2 of [Distinct.md](Distinct.md) with \(m=1,l=0\). Thus \(u\) rotates both outer slots and \(v\) independently changes the middle angle. Let \(U=e^{iu}\), \(B=a_3^-=r_3e^{-i\gamma}/U\), \(T=3+d\). The computations of the two product limits there use only \(|B/J|\to\infty\) with \(J=\sigma/A\). They still apply. Here the large third kick leaves **finite** coordinates, so that limit needs a different argument. Axial launch, with or without offset, is already excluded by §4 of that proof. It uses only the product limits and both signs of \(h_3/z_2\), all available when \(l=0\).

Take nonaxial input. Rotate the transverse axes so \(q_0^+=q_0^-=q\in(0,.05)\). Write \(H=h_1\), \(r=r_1\). The symbol \(K=h_2p_1^-/q_1^-\) refers to the first-slot output and is a nonconstant algebraic function of \(U\) by §3 of the same proof. If the screen had rank at most one, its coordinates would satisfy one irreducible complex polynomial equation \(P(F^+,F^-)=0\). Choose an irreducible factor by the analytic identity principle. The small third kick would give the product limit \(-(M+\sigma T)(N+\sigma T)\), with one coordinate diverging for a nonzero limit. The finite-list argument of §3 excludes this for generic real \(u\) for either sign, since the quadratic in \(K\) is nonconstant. Thus **both signs** must give the large third kick. Its limits give the identities
\[
 P((X_\sigma+d)/B,(X_\sigma-d)B)=0,\qquad
 X_\sigma=-3-\sigma(3+G+K),\qquad \sigma=\pm1 .
 \tag{1}
\]
Indeed \(L_3\to-\sigma M\), \(E_3^-\to0\), \(E_3^+\to2(-\sigma M-3)/B\), and the final slopes tend to \((1/B,-B)\). These identities hold as algebraic identities by continuation from an interval of regular \(u\).

## Two preimages of a general screen point

Over the field \(\mathbb C(U)\), the complete set of conjugates of \(K\) is invariant under negation because \(h_2\) has both signs over the connected first-kick curve. Hence the sum of the distinct conjugates is zero. In particular the two functions \(X_+,X_-\) have **different** irreducible equations over \(\mathbb C(B)=\mathbb C(U)\). The means of their conjugates are \(-3\mp(3+G)\). They describe two different irreducible curves in the \((B,X)\) plane.

Each maps nonconstantly into the same irreducible screen curve in (1), since the product of the screen coordinates is \(X^2-d^2\). A general screen point \((x,y)\) with \(xy(xy+d^2)\ne0\) has exactly two preimages under this rational map. Solve \(X^2=xy+d^2\) and \(B=(X+d)/x\). Each of our two irreducible curves supplies a preimage outside finitely many exceptional points. For example, a nonconstant rational map of algebraic curves extends to a surjective map of their compact normalizations, and only finitely many points are omitted on the affine charts. The two curves intersect only finitely often. Consequently the involution switching the two preimages
\[
        (B,X)\longmapsto
        \left(-B\,\frac{X-d}{X+d},-X\right)
\]
must exchange these curves generically. At a pole of \(X\) over finite \(U_*\ne0\), approach along ordinary points. The other curve then has a pole over \(-U_*\). Indeed its \(X\) diverges and its \(B\) tends to \(-B_*\). Both curves have precisely the same set of projected poles as \(K\). We now disprove that symmetry.

## An unmatched pole

The first incidence reads \(I_1=H-rq(U+U^{-1})/2\). At its larger positive real zero \(U_*\), the two slopes \(a_1^\pm\) differ, and in Cartesian components the first slope is real along the beam and purely imaginary nonzero across it. The two kicks there are nonzero purely imaginary values. Thus \(z_1\), \(q_1^-\) and \(h_2\) are finite and nonzero, and \(a_1^-+q/H>0\). Unless \(p_0=-3q_0/H\), the numerator \(3+a_1\cdot p_0\) is nonzero by reality of \(p_0\). Therefore \(L_1\) has a pole and so does \(K\), using
\[
 p_1=p_0+(3+G)q_0/H+
       (3+G-L_1)\frac{\kappa_1}{z_1}(a_1+q_0/H).
\]

In the exceptional case \(p_0=-3q_0/H\), we have \(L_1=3\) identically. Use instead the larger positive real solution \(U_*\) of
\[
 U+U^{-1}=\frac{1-q^2-r^2 H^2}{H r q}.
\]
It gives \(z_1=0\) on the sheet \(\kappa_1=H\). There \(q_1^->0\), \(h_2^2=n_2^2-1>0\), and the same formula gives a pole since \(G>0\).

In both choices \(U_*>(H+1)r/q\). For the incidence zero use \(H/(rq)>(H+1)r/q\). For the second choice write \(t=(1-q^2-r^2H^2)/(Hr q)\). It exceeds two since \(q+rH<1\). Also \(1-q^2>r^2(2H^2+H)+Hr q\) from \(q<.05,r\le.325,H\le1.55\), so \(t>1+(H+1)r/q\). Thus \(U_*=t-1/U_*>t-1>(H+1)r/q\).

At \(-U_*\) neither \(I_1\) nor \(z_1\) can vanish, by the two displayed positive-level conditions. All radicals and kicks are finite. A zero of \(q_1^-\) would imply \(z_1^2=1\), hence \(\kappa_1=H\pm1\) and \(|U_*|\le(H+1)r/q\) from \(q_1^-=q+\kappa_1r/U\). This is excluded. Thus no branch of \(K\) has a pole over \(-U_*\), contradicting (1). This completes the middle-slot case.
