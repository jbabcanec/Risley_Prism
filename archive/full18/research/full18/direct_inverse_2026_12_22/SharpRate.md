# Sharp constants for transverse variation near the winding bound

23 December 2026 · [Length theorem](sharp_compression.md) · [Optimal constants in Lean](SharpConstants.lean) · [Global Lipschitz examples](AmbientSharp.lean) · [Review](Review.md)

The leading constant for the transverse spot estimate is **\(\sqrt{3}/2\)** when the winding bound \(W\) exceeds the intrinsic diameter \(D\) and the shortest scan length approaches \(W\) through maps of nonzero winding. At a fixed ratio \(c=D/P>1/2\), where \(P\) is the reciprocal length of the actual winding vector, the sharp leading constant is **\(\sqrt{1-1/(4c^2)}\)**. With no restriction on \(c\), the optimal uniform constant is **one**.

These statements concern the transverse separation of two spots. For the distinct [physical constants and angle conventions](SnellSharp.md), see the coupled Snell extension. The best approximation by a one-variable function is a separate question. Lean verifies the upper estimates, the three optimal coefficients and matching examples under intrinsic and global ambient Lipschitz bounds. The particular rational trigonometric formula in §4 is a written strengthening. Section 5 maps each claim to the exact formal result.

## 1. Geometric setting

Use the standard flat torus \(\mathbb R^d/\mathbb Z^d\) in turns. Let \(V\) be a rational vector subspace, \(\Lambda=V\cap\mathbb Z^d\), \(w\perp V\) and \(B=[0,1]w+V\). Assume \(p(x)=\phi+x\bmod\mathbb Z^d\) identifies \(B/\Lambda\) with the allowed phase set \(U\), as in the reduced presentation of the length theorem. All norms on the cover are Euclidean. In particular
\[
 d_U(p(x),p(y))=\min_{\lambda\in\Lambda}\|y+\lambda-x\|,\qquad
 D=\operatorname{diam}_{d_U}U
   =\sqrt{\|w\|^2+R^2},
 \qquad R=\max_{v\in V}\operatorname{dist}(v,\Lambda).
\]
Distances in \(U\) use lengths of paths staying in \(U\). These distances can exceed ambient torus distances.

Let \(F:U\to Y\) be a screen map into a metric space, \(G=F\circ p\). Let \(L\) be the infimum of the Euclidean lengths of straight segments in \(B\) with full image \(F(U)\). Assume a continuous real lift \(g:B\to\mathbb R\) in turns and a nonzero \(\chi\in\Lambda^*\subset V\) such that
\[
    g(x+\lambda)=g(x)+\chi\cdot\lambda,\qquad
    g(x)-g(y)\in\mathbb Z\ \Longrightarrow\ G(x)=G(y).
\]
Here \(\Lambda^*=\{\xi\in V:\xi\cdot\lambda\in\mathbb Z\ \forall\lambda\in\Lambda\}\). In the analytic thin-image theorem these hypotheses come from a circle component of the normalization with nonzero winding. The estimate only needs the displayed properties.

Set
\[
 z=\frac{\chi}{\|\chi\|^2},\quad P=\|z\|,\quad
 W=\max_{0\ne\xi\in\Lambda^*}\frac1{\|\xi\|},\quad c=\frac{D}{P}.
\]
Then \(P\le W\le 2R\le 2D\), since the point halfway along a reciprocal shortest-dual direction has distance at least \(W/2\) from every lattice point. Hence \(c\ge1/2\). If \(\chi\) is shortest, \(P=W\).

Assume \(F\) is nonconstant and \(A>0\) is an intrinsic Lipschitz bound. Then \(0<L\le P\). Indeed \(L\ge\operatorname{diam}F(U)/A\). On any torus fiber minimize the periodic correction \(g(x)-\chi\cdot x\), then advance by \(z\) from a minimizer. The lift gains at least a turn, hence all screen values occur. A gain strictly above one allows stopping strictly earlier.

Write \(r=L/P\) and define the transverse variation
\[
 \Delta_\perp=\sup_{\substack{x,y\in B\\ (y-x)\cdot z=0}}
                    d_Y(G(x),G(y)).
\]
For \(0<r<1\) measure the coefficient by
\[
       C(F,U,\chi,A)=
        \frac{\Delta_\perp}{AD\,\sqrt{1-r^2}/r}.
\]
The proof uses the Lipschitz bound only along \(z\)-parallel lines once \(L>0\) is known. In particular a Lipschitz bound on the whole ambient torus also suffices, since its distance is no larger than \(d_U\). Sharpness will hold even with this stronger choice.

## 2. A bound using the integrality of the lift increments

For \(0<r<1\) put \(\eta=1-r^2\). For any positive half-integer \(t\in\{1/2,3/2,5/2,\ldots\}\), define
\[
 b=\frac{\eta t+(c^2/r^2-1/4)/t}{2},
 \qquad s=b+r^2t .
\]
Then for all transverse \(x,y\in B\),
\[
       g(x-bz)\le g(y)\le g(x+bz).
       \tag{1}
\]
Consequently \(g(y)=g(x+uz)\) for some \(|u|\le b\) and \(\Delta_\perp\le APb\).

To prove (1), note first that
\[
       2t(s-c)=\frac{(c-r^2t)^2}{r^2}+t^2-\tfrac14>0 .
\]
At \(t=1/2\) strictness follows from \(c\ge1/2>r^2/2\). Choose \(\lambda\in\Lambda\) with \(d=y+\lambda-x\) satisfying \(\|d-sz\|\le D\) by the quotient diameter property. Transversality gives
\[
       \langle d,z\rangle=NP^2,\qquad N=\chi\cdot\lambda\in\mathbb Z.
\]
Thus \(|N-s|\le c<s\), making \(N\) a positive integer. Expanding the squares using \(s-b=r^2t\) and the formula for \(b\) gives
\[
 \|d-bz\|^2-N^2r^2P^2
  =\|d-sz\|^2-D^2+r^2P^2\left(\tfrac14-(N-t)^2\right)\le0 .
 \tag{2}
\]
The last inequality uses the distance of a half-integer from every integer.

The chord from \(x+bz\) to \(y+\lambda\) can be divided into \(N\) segments of length at most \(rP=L\). Each increases \(g\) by at most one. A larger increase would yield a full-image chord shorter than \(L\). Hence
\[
     g(y)+N=g(y+\lambda)\le g(x+bz)+N .
\]
This proves the upper inequality. Apply it to \(y-bz,x-bz\) to get the lower one. The intermediate value theorem and the Lipschitz bound give the conclusions.

For comparison, allowing any real \(t\) and dropping the \(1/4\) in the definition of \(b\) gives (2) with the last term equal to \(-r^2P^2(N-t)^2\). Taking \(t=c/(r\sqrt\eta)\) gives \(s=t>c\), \(b=c\sqrt\eta/r\) and \(C\le1\). This recovers the prior estimate and also gives \(\Delta_\perp=0\) for \(L=P\) by taking all smaller positive ratios in the step argument. At that endpoint the matching intervals shrink to a point, so the lift is constant on transverse slices.

**Formal scope.** In [HalfStep.lean](HalfStep.lean), §2's \(t\) is called `m`. The theorem `half_parameters` proves positivity of the shift in the weak form \(b\ge0\), the strict inequality \(D<sP\) after multiplication by \(P\), and the identity used in (2). The theorem `half_match` proves exact matching on the winding line. The theorem `half_rigidity` combines these to prove the finite screen bound for every positive half-integer. Its hypotheses include the displayed step bound, the representative property, continuity, equality of spots at equal lift values and a Lipschitz bound along the winding lines. The representative property follows from `representatives_of_periods` in [Rigidity.lean](Rigidity.lean). Neither the normalization of the optical model nor the asymptotic examples enter that formal proof.

## 3. Constants near equality

Put \(t_*=\sqrt{(c^2/r^2-1/4)/\eta}>1/2\), and choose a nearest positive half-integer \(t\). Completing the square in the expression for \(b\) yields
\[
 b=\sqrt{\eta(c^2/r^2-1/4)}
          +\frac{\eta(t-t_*)^2}{2t}.
\]
As \(|t-t_*|\le1/2\), we obtain
\[
 \boxed{\displaystyle
 C\ \le\ \min\left\{1,\ 
   \sqrt{1-\frac{r^2}{4c^2}}+\frac{r\sqrt{1-r^2}}{8ct}\right\}.}
 \tag{3}
\]
For fixed \(c>1/2\), the second summand in the improved term is \(O_c(1-r^2)\). For all \(c\ge1/2\) it is at most \(\sqrt{1-r^2}/2\).

* At fixed \(c>1/2\), the limsup as \(L/P\to1^-\) is at most \(\sqrt{1-1/(4c^2)}\). Sharpness at fixed \(c\) means over all admissible sets and maps of that ratio. A given individual phase set may admit a smaller bound.
* If \(P=W>D\), then \(1/2\le c<1\), so the uniform limsup is at most \(\sqrt3/2\).
* More generally, let \(\rho=L/W<1\) with \(D<W\) and nonzero actual winding. Then \(r\ge\rho\) and \(r/c=L/D>\rho\). Since \(\sqrt{1-r^2}/r\) decreases with \(r\), (3) implies
\[
 \frac{\Delta_\perp}{AD\,\sqrt{1-\rho^2}/\rho}
 \le \min\left\{1,\sqrt{1-\rho^2/4}+\tfrac12\sqrt{1-\rho^2}\right\}.
\]
This includes \(r=1\) by the zero-variation conclusion. The uniform limsup is again at most \(\sqrt3/2\) as \(\rho\to1^-\). The transverse direction here is taken from the actual winding. Nonzero winding is automatic in the normalized analytic setting if \(L>D\).
* At \(c=1/2\) the interval is absent and \(V\) is one-dimensional. Indeed \(R=P/2\), and if \(V\) had dimension at least two one could choose \(v\in V\cap z^\perp\) different from every transverse projection of a lattice point. Then \(z/2+v\) has distance strictly larger than \(P/2\) from its nearest lattice point, since the axial separation alone is at least \(P/2\). This is impossible. Thus transverse variation is identically zero.
* Zero winding, constant images and \(L=0\) are outside the normalized coefficient. The formulas at \(L=P\) describe variation directly, without division by zero.

## 4. Sharpness even for a global ambient Lipschitz bound

Fix \(c>1/2\) and set \(h=\sqrt{c^2-1/4}\). On the three-torus take \(V=\mathbb R e_1\), \(\Lambda=\mathbb Z e_1\), \(\phi=0\) and
\[
     w=(0,\sqrt{h^2-\delta^2},\delta),\qquad 0<\delta<\min(h,1/4).
\]
The third coordinate prevents any quotient return for a parameter difference in \((0,1]\). Thus \(U\) is a circle times an interval of length \(h\), with \(D=c\) and \(P=W=1\) for \(\chi=e_1\). In arclength coordinates the covering point is \(u e_1+(v/h)w\) with \(0\le v\le h\).

Identify the Euclidean screen with \(\mathbb C\), and use the analytic map
\[
 F_\delta(X)=e^{2\pi i X_1}\,
    \frac{1+i\delta\sin(2\pi X_3)}{1-i\delta\sin(2\pi X_3)} .
\]
Its coordinates are rational trigonometric functions without real poles. The image is the unit circle, covered on each \(u\)-fiber. The identity parametrization of that circle has a lift in turns given on the strip by
\[
      g(u,v)=u+f(v),\qquad
      f(v)=\frac1\pi\arctan\!\left(\delta\sin(2\pi\delta v/h)\right).
\]
On the entire ambient torus the angle in turns has gradient norm at most \(\sqrt{1+4\delta^2}\), achieved when \(X_3=0\). The optimum global Lipschitz constant of the screen map is therefore
\(A=2\pi\sqrt{1+4\delta^2}\), by differentiation and integration along shortest ambient geodesics.

On the strip \(|f'|\le\beta=2\delta^2/h\), with \(f'(0)=\beta>0\). A segment covering the unit circle must have a lifted oscillation of at least one, so \(r=L\ge1/\sqrt{1+\beta^2}\). The chord from \((0,0)\) to \((1-f(v),v)\) gains exactly one turn. Its length has right derivative \(-\beta\) at \(v=0\), proving \(r<1\). Thus \(r\to1^-\) and \(\sqrt{1-r^2}/r\le\beta\).

At the transverse pair \((0,0),(0,h)\), the spot separation is
\[
     \frac{2\delta\sin(2\pi\delta)}
          {\sqrt{1+\delta^2\sin^2(2\pi\delta)}} .
\]
Dividing by \(AD\beta\) gives
\[
 C\ \ge\
 \frac{h}{c}\,
 \frac{\sin(2\pi\delta)}{2\pi\delta}\,
 \frac{1}{\sqrt{(1+4\delta^2)(1+\delta^2\sin^2(2\pi\delta))}}
 \ \longrightarrow\ \frac{h}{c}
 =\sqrt{1-\frac{1}{4c^2}} .
\]
Together with (3) this proves the sharp leading constant for each fixed ratio. Taking \(c\uparrow1\) through ratios below one proves the sharp uniform constant \(\sqrt3/2\) for \(P=W>D\), hence also for the broader nonzero-winding formulation using \(\rho\). Taking \(c\to\infty\) instead shows the constant one in the unrestricted estimate cannot be decreased, even asymptotically. These last limits can be taken successively or by diagonal sequences.

The examples vary the allowed phase set and the analytic map. The separate [physical analysis](SnellSharp.md) treats optical restrictions. Neither result optimizes the finite-ratio bound at a fixed \(r<1\) when \(D<W\).

## 5. What the exact constants mean in Lean

The formal estimates apply to a continuous real lift on a convex strip with a complete winding line through every point. They take the representative and one-step properties proved geometrically in §§1–2 as inputs. Put \(\rho=L/W\) in the winding case, or \(r=L/P\) for fixed or unrestricted diameter ratio.

An admissible leading coefficient \(C\) means that **for every** \(\epsilon>0\), once the relevant ratio is sufficiently close to one from below, every eligible pair satisfies the transverse inequality with coefficient \(C+\epsilon\). The threshold is uniform over the remaining admissible data. The exact minima use complex coordinates for Euclidean source and screen planes. The upper-bound theorems allow arbitrary real inner-product source spaces and pseudometric outputs.

| Class | Least leading coefficient | Checked declaration in [SharpConstants.lean](SharpConstants.lean) |
|---|---|---|
| \(D<W\), nonzero winding, \(L/W\to1^-\) | \(\sqrt3/2\) | `sharp_winding_coefficient` |
| \(D/P=c>1/2\) fixed, \(L/P\to1^-\) | \(\sqrt{1-1/(4c^2)}\) | `sharp_ratio_coefficient` |
| All diameter ratios, \(L/P\to1^-\) | \(1\) | `sharp_unrestricted_coefficient` |

[SharpUpper.lean](SharpUpper.lean) chooses a nearest half-integer and controls the rounding term uniformly. It proves the limits with explicit quantifiers. [SharpExamples.lean](SharpExamples.lean) supplies literal covering chords for the matching cylinder examples. The proof of each minimum combines the upper statement with failure at every smaller coefficient, arbitrarily near equality.

**Intrinsic example.** On \((u,v)\in\mathbb R\times[0,h]\) use the lifted angle \(u+\beta v\), with \(0<\beta<1\), \(\beta\le h\) and \(\beta h<1\). The full circle requires length at least \(1/\sqrt{1+\beta^2}\), attained by a displacement parallel to \((1,\beta)\). On the strip one can take \(A=2\pi\sqrt{1+\beta^2}\). As \(\beta\downarrow0\), the endpoint coefficient tends to \(h/\sqrt{h^2+1/4}\). The embedding \((u,\sqrt{1-\beta^2}\,v,\beta v)\) realizes the strip using the ambient character \((1,0,1)\). Its global Lipschitz constant would be larger.

**Ambient example.** [AmbientSharp.lean](AmbientSharp.lean) uses the different periodic analytic map
\[
 X\longmapsto \exp\left(2\pi i\left[X_1+\frac{\beta}{2\pi}\sin(2\pi X_3)\right]\right).
\]
Now \(2\pi\sqrt{1+\beta^2}\) bounds the Lipschitz constant on the entire covering space. On the embedded strip the additional slope has size at most \(\beta^2\). The proof bounds the infimum over actual full-image chord lengths by \(1/\sqrt{1+\beta^4}\le L<1\). For every proposed smaller coefficient and every threshold below one, the formal examples exceed that coefficient at some length between the threshold and one. These analytic examples prove the ambient sharpness assertion. The passage to the quotient torus uses periodicity and minimization over lattice translates. The rational expression in §4 and the application to the physical model are separate written arguments.
